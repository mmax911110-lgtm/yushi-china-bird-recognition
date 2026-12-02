"""Offline catalogue and transactional, per-bird observation archive."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Catalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        doc = json.loads((self.root/'assets/guide/catalog.json').read_text(encoding='utf-8'))
        self.rows = doc['species']
        self.by_name = {r['scientific_name']: r for r in self.rows}
        self.by_id = {r['species_id']: r for r in self.rows}

    def search(self, query=''):
        query = query.strip().casefold()
        return [r for r in self.rows if not query or query in ' '.join(
            [r['common_name'], r['scientific_name'], r.get('english_name') or '', *r.get('aliases', [])]).casefold()]

    def resolve(self, reference):
        path = (self.root/reference).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('资料路径越界')
        return path


class Archive:
    """One connection per thread; predictions never replace editable metadata."""
    def __init__(self, root, db_path=None):
        self.root = Path(root).resolve()
        self.path = Path(db_path or self.root/'data/bird_library.sqlite3')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA journal_mode=WAL')
        version = self.db.execute('PRAGMA user_version').fetchone()[0]
        if version not in (0, 1):
            raise ValueError('档案数据库版本高于当前程序，请使用相应新版')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY, kind TEXT NOT NULL, source_hash TEXT NOT NULL,
            source_path TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '', captured_at TEXT NOT NULL DEFAULT '',
            location TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
            deleted INTEGER NOT NULL DEFAULT 0, UNIQUE(kind,source_hash));
          CREATE TABLE IF NOT EXISTS observations (
            event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
            bird_id TEXT NOT NULL, scientific_name TEXT NOT NULL, species_id TEXT,
            confidence REAL NOT NULL, detection_confidence REAL, xyxy TEXT, crop_path TEXT,
            PRIMARY KEY(event_id,bird_id));
          CREATE TABLE IF NOT EXISTS audio_candidates (
            event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
            rank INTEGER NOT NULL, scientific_name TEXT NOT NULL, species_id TEXT,
            confidence REAL NOT NULL, start REAL NOT NULL, end REAL NOT NULL, status TEXT NOT NULL,
            PRIMARY KEY(event_id,rank));
          CREATE TABLE IF NOT EXISTS deletion_history (
            token TEXT PRIMARY KEY, event_ids TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0);
          CREATE INDEX IF NOT EXISTS observations_species ON observations(scientific_name,event_id);
          CREATE INDEX IF NOT EXISTS observations_id ON observations(species_id);
          CREATE INDEX IF NOT EXISTS audio_species ON audio_candidates(scientific_name,event_id);
          CREATE INDEX IF NOT EXISTS events_date ON events(deleted,created_at);
          PRAGMA user_version=1;
        ''')

    def _reference(self, path, digest=None):
        path = Path(path).resolve()
        if path.is_relative_to(self.root):
            return path.relative_to(self.root).as_posix()
        digest = digest or sha256(path)
        dest = self.root/'data/media'/(digest+path.suffix.lower())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)
        if sha256(dest) != digest:
            raise ValueError('归档媒体内容校验失败，原始文件可能已改变')
        return dest.relative_to(self.root).as_posix()

    def ingest(self, result):
        # Validate all child identities before writing any database rows.
        payload = json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
        kind = 'audio' if result.get('media_type') == 'audio' else 'photo'
        boxes = payload.get('boxes', []) if kind == 'photo' else []
        identities = [b['bird_id'] for b in boxes]
        if len(identities) != len(set(identities)):
            raise ValueError('同一张照片包含重复 bird_id，拒绝合并不同鸟框')
        for box in boxes:
            x1,y1,x2,y2 = box['xyxy']
            if x2 <= x1 or y2 <= y1:
                raise ValueError('鸟框坐标无效')
        source = Path(result.get('snapshot') or result['source'])
        digest = result.get('source_sha256') or sha256(source)
        if kind == 'audio' and sha256(source) != digest:
            raise ValueError('录音已在识别后改变，拒绝把新文件绑定到旧结果')
        reference = self._reference(source)
        payload['archive_media'] = reference
        for box in boxes:
            for field in ('crop_path','tight_crop_path'):
                if box.get(field) and Path(box[field]).is_file():
                    box[field] = self._reference(box[field])
        for field in ('snapshot','annotated_path','result_json'):
            if payload.get(field) and Path(payload[field]).is_file():
                payload[field] = self._reference(payload[field])
        catalog = Catalog(self.root)
        with self.db:
            old = self.db.execute('SELECT event_id FROM events WHERE kind=? AND source_hash=?', (kind,digest)).fetchone()
            eid = old[0] if old else uuid.uuid4().hex
            if old:
                self.db.execute('UPDATE events SET payload=?,source_path=?,deleted=0 WHERE event_id=?',
                                (json.dumps(payload,ensure_ascii=False),reference,eid))
            else:
                self.db.execute('INSERT INTO events(event_id,kind,source_hash,source_path,created_at,payload,title) VALUES(?,?,?,?,?,?,?)',
                    (eid,kind,digest,reference,result.get('created_utc') or datetime.now(timezone.utc).isoformat(),
                     json.dumps(payload,ensure_ascii=False),Path(result['source']).name))
            self.db.execute('DELETE FROM observations WHERE event_id=?',(eid,))
            self.db.execute('DELETE FROM audio_candidates WHERE event_id=?',(eid,))
            for b in boxes:
                info = b['species_info']; sci=info.get('scientific_name') or info.get('name') or ''
                sid = catalog.by_name.get(sci,{}).get('species_id')
                self.db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?,?,?)',
                    (eid,b['bird_id'],sci,sid,float(info.get('confidence',0)),b.get('confidence'),json.dumps(b['xyxy']),b.get('crop_path')))
            for rank,c in enumerate(payload.get('candidates',[]) if kind=='audio' else [],1):
                sci=c['scientific_name'];sid=catalog.by_name.get(sci,{}).get('species_id')
                self.db.execute('INSERT INTO audio_candidates VALUES(?,?,?,?,?,?,?,?)',
                    (eid,rank,sci,sid,c['confidence'],c['evidence_seconds'],c['evidence_end_seconds'],c['status']))
        return eid

    def events(self, query=''):
        q='%'+query.strip()+'%'
        species_ids=[r['species_id'] for r in Catalog(self.root).search(query)] if query.strip() else []
        placeholders=','.join('?' for _ in species_ids) or 'NULL'
        return [dict(r) for r in self.db.execute('''SELECT e.event_id,e.kind,e.title,e.created_at,e.location,
          (SELECT COUNT(*) FROM observations o WHERE o.event_id=e.event_id) bird_count,
          (SELECT COUNT(*) FROM audio_candidates a WHERE a.event_id=e.event_id) candidate_count
          FROM events e WHERE deleted=0 AND (title LIKE ? OR location LIKE ? OR notes LIKE ? OR
            EXISTS(SELECT 1 FROM observations o WHERE o.event_id=e.event_id AND (scientific_name LIKE ? OR species_id IN ('''+placeholders+'''))) OR
            EXISTS(SELECT 1 FROM audio_candidates a WHERE a.event_id=e.event_id AND (scientific_name LIKE ? OR species_id IN ('''+placeholders+'''))))
          ORDER BY created_at DESC''',(q,q,q,q,*species_ids,q,*species_ids))]

    def detail(self,eid):
        row=self.db.execute('SELECT * FROM events WHERE event_id=? AND deleted=0',(eid,)).fetchone()
        if row is None:raise KeyError('档案已删除或不存在')
        data=dict(row);data['result']=json.loads(data.pop('payload'));return data

    def update(self,eid,*,title,location,captured_at,notes):
        if captured_at.strip():datetime.fromisoformat(captured_at.strip())
        with self.db:
            self.db.execute('UPDATE events SET title=?,location=?,captured_at=?,notes=? WHERE event_id=? AND deleted=0',
                            (title.strip(),location.strip(),captured_at.strip(),notes.strip(),eid))

    def delete(self,ids):
        token=uuid.uuid4().hex
        with self.db:
            actual=[eid for eid in dict.fromkeys(ids) if self.db.execute('SELECT 1 FROM events WHERE event_id=? AND deleted=0',(eid,)).fetchone()]
            if not actual:return None
            self.db.executemany('UPDATE events SET deleted=1 WHERE event_id=?',[(eid,) for eid in actual])
            self.db.execute('INSERT INTO deletion_history VALUES(?,?,0)',(token,json.dumps(actual)))
        return token

    def undo(self):
        with self.db:
            row=self.db.execute('SELECT token,event_ids FROM deletion_history WHERE undone=0 ORDER BY rowid DESC LIMIT 1').fetchone()
            if row is None:return 0
            ids=json.loads(row['event_ids'])
            self.db.executemany('UPDATE events SET deleted=0 WHERE event_id=?',[(eid,) for eid in ids])
            self.db.execute('UPDATE deletion_history SET undone=1 WHERE token=?',(row['token'],))
        return len(ids)

    def backup(self,path):
        if Path(path).resolve()==self.path.resolve():raise ValueError('备份文件不能覆盖正在使用的档案')
        with sqlite3.connect(path) as destination:self.db.backup(destination)

    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
