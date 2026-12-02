"""Small standard-library installer. Large model/runtime files stay in Release assets."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
import threading
from . import __version__

REPO = 'mmax911110-lgtm/yushi-china-bird-recognition'
TAG = 'v'+__version__
BASE = f'https://github.com/{REPO}/releases/download/{TAG}/'
MANIFEST_NAME = 'yushi-bird-'+__version__+'-windows-nvidia.json'
MANIFEST_SHA256 = 'cc114fd7cc2913ab5190abe19ac0e6abde7796e72928f8a740adfe4b3f2dd9e1'  # Filled with the verified release manifest during release preparation.
TERMS = 'Non-commercial use only for original contributions. Third-party licenses remain applicable. See USAGE.md and THIRDPARTY_NOTICES.md in the installed application.'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def default_home():
    override=os.environ.get('YUSHI_HOME')
    if override:return Path(override).expanduser().resolve()
    return Path(os.environ.get('LOCALAPPDATA',Path.home()/'.local/share'))/'Programs/Yushi/1.2.0'


def download(url,path,expected=None,expected_bytes=None):
    path=Path(path)
    if path.is_file() and expected and digest(path)==expected:return
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.download')
    request=urllib.request.Request(url,headers={'User-Agent':'YushiBird/'+__version__})
    with urllib.request.urlopen(request,timeout=120) as response,temporary.open('wb') as stream:
        shutil.copyfileobj(response,stream,4*1024*1024)
    if expected_bytes is not None and temporary.stat().st_size!=expected_bytes:
        raise ValueError('Downloaded file size mismatch: '+path.name)
    if expected and digest(temporary)!=expected:raise ValueError('Downloaded SHA-256 mismatch: '+path.name)
    temporary.replace(path)


def safe_extract(archive,destination):
    """Reject paths/symlinks outside the new installation root, including Windows ADS."""
    destination=Path(destination).resolve()
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            name=PurePosixPath(entry.filename)
            if (name.is_absolute() or '..' in name.parts or '\\' in entry.filename or ':' in entry.filename or
                    (entry.external_attr>>16)&0o170000==0o120000):raise ValueError('Unsafe archive entry: '+entry.filename)
            target=(destination/Path(*name.parts)).resolve()
            if not target.is_relative_to(destination):raise ValueError('Archive path escaped destination')
        zipped.extractall(destination)


def validate_manifest(doc):
    if doc.get('version')!=__version__ or doc.get('schema')!='yushi-windows-release-v1':raise ValueError('Wrong release manifest')
    names=[]
    for part in doc['parts']:
        name=part['name']
        if Path(name).name!=name or '/' in name or '\\' in name or ':' in name:raise ValueError('Unsafe release part name')
        if len(part['sha256'])!=64 or int(part['bytes'])<1:raise ValueError('Invalid release part integrity metadata')
        names.append(name)
    if len(set(names))!=len(names):raise ValueError('Duplicate release parts')
    if not doc['parts'] or len(doc['archive_sha256'])!=64:raise ValueError('Missing release integrity metadata')
    return doc


def load_manifest(directory):
    target=directory/MANIFEST_NAME
    download(BASE+MANIFEST_NAME,target,MANIFEST_SHA256 or None)
    return validate_manifest(json.loads(target.read_text(encoding='utf-8')))


def install(home,cache,accept_terms=False,local_files=None):
    if platform.system()!='Windows' or platform.machine().lower() not in ('amd64','x86_64'):
        raise RuntimeError('The complete desktop release supports Windows x64. The wheel itself is only the installer/launcher.')
    if not accept_terms:
        print(TERMS)
        if not sys.stdin.isatty() or input('Accept these existing terms? [y/N] ').strip().lower()!='y':
            raise RuntimeError('Installation canceled; use --accept-terms after reading USAGE.md.')
    home=Path(home).resolve();cache=Path(cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    marker=home/'yushi-installation.json'
    if home.exists() and any(home.iterdir()):
        if marker.is_file() and json.loads(marker.read_text(encoding='utf-8-sig')).get('version')==__version__:
            print('Already installed:',home);return home
        raise FileExistsError('Choose a new, empty installation folder. Existing data is not overwritten: '+str(home))
    if local_files:
        source=Path(local_files).resolve();mp=source/MANIFEST_NAME
        if MANIFEST_SHA256 and digest(mp)!=MANIFEST_SHA256:raise ValueError('Local manifest SHA-256 mismatch')
        doc=validate_manifest(json.loads(mp.read_text(encoding='utf-8')))
    else:source=None;doc=load_manifest(cache)
    parent=home.parent;parent.mkdir(parents=True,exist_ok=True)
    required=int(doc['uncompressed_bytes'])+2*int(doc['archive_bytes'])+1024**3
    if shutil.disk_usage(parent).free<required:raise OSError(f'Insufficient disk space; allow at least {required/1024**3:.1f} GiB.')
    joined=cache/(doc['archive_name'])
    if not joined.exists() or digest(joined)!=doc['archive_sha256']:
        with joined.with_suffix('.joining').open('wb') as output:
            for index,part in enumerate(doc['parts'],1):
                print(f"[{index}/{len(doc['parts'])}] {part['name']}",flush=True)
                path=(source or cache)/part['name']
                if source:
                    if path.stat().st_size!=part['bytes'] or digest(path)!=part['sha256']:raise ValueError('Local release part failed verification: '+path.name)
                else:download(BASE+part['name'],path,part['sha256'],part['bytes'])
                with path.open('rb') as stream:shutil.copyfileobj(stream,output,4*1024*1024)
        joined.with_suffix('.joining').replace(joined)
    if digest(joined)!=doc['archive_sha256']:raise ValueError('Combined archive failed SHA-256 verification')
    print('Extracting and verifying the application...',flush=True)
    staging=home.with_name(home.name+'.installing')
    if staging.exists():raise FileExistsError('A previous installation staging directory remains; inspect it or select a new path: '+str(staging))
    staging.mkdir()
    safe_extract(joined,staging)
    verify_installation(staging)
    (staging/'yushi-installation.json').write_text(json.dumps({'version':__version__,'release':TAG,'archive_sha256':doc['archive_sha256']},indent=2),encoding='utf-8')
    if home.exists():home.rmdir()  # Only an explicitly checked empty destination.
    staging.replace(home)
    print('Installed:',home)
    print('Launch with: yushi-bird gui --home "'+str(home)+'"')
    return home


def verify_installation(home):
    home=Path(home).resolve()
    manifest=json.loads((home/'package_manifest.json').read_text(encoding='utf-8'))
    parents={'.':home}
    parent_lock=threading.Lock()
    def verify_row(row):
        rel=PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts or '\\' in row['path'] or ':' in row['path']:raise ValueError('Unsafe manifest path')
        parent_key=str(rel.parent)
        if parent_key not in parents:
            parent=(home/Path(*rel.parent.parts)).resolve()
            if not parent.is_relative_to(home):raise ValueError('Installed directory escaped root: '+row['path'])
            with parent_lock:parents[parent_key]=parent
        path=parents[parent_key]/rel.name
        if path.is_symlink():
            path=path.resolve()
            if not path.is_relative_to(home):raise ValueError('Installed link escaped root: '+row['path'])
        info=path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size!=row['bytes'] or digest(path)!=row['sha256']:
            raise ValueError('Installed file failed verification: '+row['path'])
    with ThreadPoolExecutor(max_workers=4,thread_name_prefix='yushi-verify') as pool:
        for _ in pool.map(verify_row,manifest['files']):pass
    return len(manifest['files'])


def launch(home,images):
    home=Path(home).resolve();python=home/'runtime/pythonw.exe';entry=home/'app/launch.py'
    if not python.is_file() or not entry.is_file():raise FileNotFoundError('Run yushi-bird install first, or specify an existing NVIDIA package with --home.')
    env=os.environ.copy()
    for key in ('PYTHONHOME','PYTHONPATH'):env.pop(key,None)
    subprocess.Popen([str(python),'-I','-S',str(entry),*map(str,images)],cwd=home,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def main(argv=None):
    parser=argparse.ArgumentParser(description='Yushi 1.2: install and launch the unchanged bird-recognition models.')
    parser.add_argument('--version',action='version',version=__version__)
    sub=parser.add_subparsers(dest='command',required=True)
    for cmd in ('install','gui','doctor'):
        p=sub.add_parser(cmd);p.add_argument('--home',type=Path,default=default_home())
        if cmd=='install':
            p.add_argument('--cache',type=Path,default=default_home().parent/'downloads-1.2.0')
            p.add_argument('--accept-terms',action='store_true');p.add_argument('--local-files',type=Path)
        elif cmd=='gui':p.add_argument('images',nargs='*',type=Path)
        else:p.add_argument('--verify-files',action='store_true')
    args=parser.parse_args(argv)
    try:
        if args.command=='install':install(args.home,args.cache,args.accept_terms,args.local_files)
        elif args.command=='gui':launch(args.home,args.images)
        else:
            report={'installer_version':__version__,'python':platform.python_version(),'platform':platform.platform(),'home':str(args.home),'installed':(args.home/'app/launch.py').is_file()}
            if args.verify_files:report['files_verified']=verify_installation(args.home)
            print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0
    except Exception as error:print('Yushi:',error,file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
