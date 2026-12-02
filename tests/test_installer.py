import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from yushi_bird.cli import safe_extract,validate_manifest,verify_installation,digest


class InstallerTests(unittest.TestCase):
    def test_zip_escape_is_rejected(self):
        for name in ('../escape.txt','/absolute.txt','C:/escape.txt','safe\\..\\escape.txt','file:stream'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as t:
                root=Path(t);archive=root/'test.zip'
                with zipfile.ZipFile(archive,'w') as z:z.writestr(name,b'bad')
                with self.assertRaises(ValueError):safe_extract(archive,root/'out')
                self.assertFalse((root/'escape.txt').exists())

    def test_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);archive=root/'test.zip';entry=zipfile.ZipInfo('link')
            entry.external_attr=(0o120777<<16)
            with zipfile.ZipFile(archive,'w') as z:z.writestr(entry,'../outside')
            with self.assertRaises(ValueError):safe_extract(archive,root/'out')

    def test_valid_package_and_modified_file(self):
        import json
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source';source.mkdir();(source/'example.txt').write_text('bird',encoding='utf-8')
            manifest={'files':[{'path':'example.txt','bytes':4,'sha256':digest(source/'example.txt')}]}
            (source/'package_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            self.assertEqual(verify_installation(source),1)
            (source/'example.txt').write_text('fish',encoding='utf-8')
            with self.assertRaises(ValueError):verify_installation(source)

    def test_release_parts_cannot_escape(self):
        doc={'schema':'yushi-windows-release-v1','version':'1.2.0','archive_sha256':'a'*64,
             'parts':[{'name':'../bad','bytes':1,'sha256':'a'*64}]}
        with self.assertRaises(ValueError):validate_manifest(doc)


if __name__=='__main__':unittest.main()
