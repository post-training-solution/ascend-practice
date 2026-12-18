"""Public links and hash verification. Never uses network access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pinned_source', ROOT / 'scripts/source.py')
src = importlib.util.module_from_spec(spec)
spec.loader.exec_module(src)


class PublicSources(unittest.TestCase):
    def test_documented_files_match_pins(self):
        doc = (ROOT / 'references/sources.md').read_text(encoding='utf-8')
        links = re.findall(r'\]\((https://github\.com/[^)#]+/blob/[^)#]+)', doc)
        index = json.loads(src.INDEX.read_text(encoding='utf-8'))
        self.assertTrue(links)
        self.assertEqual(set(links), set(index))
        for link, digest in index.items():
            src.location(link)
            self.assertRegex(digest, '^[0-9a-f]{64}$')

    def test_offline_and_online_fail_closed(self):
        url = next(iter(json.loads(src.INDEX.read_text(encoding='utf-8'))))
        relative, raw = src.location(url)
        index = {url: hashlib.sha256(b'expected').hexdigest()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(src, 'fetch') as fetch:
            fetch.return_value = b'expected'
            data = src.verify(index)
            fetch.assert_called_once_with(raw)
            path = Path(tmp) / relative
            path.parent.mkdir(parents=True)
            path.write_bytes(data[relative])
            self.assertEqual(src.verify(index, Path(tmp)), data)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                src.verify(index, Path(tmp))
            fetch.return_value = b'changed'
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                src.verify(index)

    def test_reject_moving_refs_and_traversal(self):
        for ref in ('main/f.py', 'a'*40 + '/../outside.py'):
            with self.assertRaises(ValueError):
                src.location('https://github.com/org/project/blob/' + ref)
