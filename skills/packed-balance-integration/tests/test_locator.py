"""Functional checks for discovery on unrelated host and feature APIs."""
from pathlib import Path
import importlib.util
import tempfile
import unittest

origin=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('locator',origin/'scripts/locate.py')
loc=importlib.util.module_from_spec(spec)
spec.loader.exec_module(loc)


class TestLocator(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.host=self.root/'host'
        self.host.mkdir()
        self.provider=self.root/'plugin.pyi'

    def test_renamed_config_alias_and_independent_provider(self):
        (self.host/'app.py').write_text("raise SystemExit(42)\nfrom odd.box import Stamp as Add\nclass Settings:\n    blue: bool = False\ndef emit(val):\n    return Add(val, extra=3)\n")
        self.provider.write_text("class Stamp:\n    def render(self, a, /, *, k, color='red'): ...\n")
        d=loc.scan(self.host,hints=['probe=odd.box.Stamp'],provider=self.provider,api=['Stamp.render'])
        self.assertIn('odd.box.Stamp', d['imported_calls'])
        self.assertEqual(d['switches'],[dict(file='app.py',line=4,key='blue',default=False)])
        call=next(v for v in d['roles'][-1]['candidates'] if v['kind']=='call')
        self.assertEqual((call['line'],call['keywords'],call['scope']),(6,['extra'],'emit'))
        self.assertEqual(d['provider']['declarations'][0]['signature'],'(self, a, /, *, k, color=…)')
        self.assertEqual(d['evidence'],'static_candidates_only')

    def test_explicit_overrides_fuzzy_and_missing_not_success(self):
        (self.host/'raw.py').write_text("def clock():\n    return emit()\n")
        self.provider.write_text("def compute(x): ...\n")
        name=loc.read_profile(loc.DEFAULT)['roles'][0]['role']
        d=loc.scan(self.host,hints=[name+'=absent'],provider=self.provider,api=['NotReal'])
        self.assertEqual(d['provider']['missing'],['NotReal'])
        self.assertEqual(d['roles'][0]['status'],'unresolved')
        self.assertEqual(d['switches'],[])

    def test_multiple_matches_with_project_specific_name(self):
        (self.host/'a.py').write_text("def stamp(x): return x\n")
        (self.host/'b.py').write_text("async def stamp(z): return z\n")
        name=loc.read_profile(loc.DEFAULT)['roles'][0]['role']
        d=loc.scan(self.host,hints=[name+'=stamp'],limit=1)
        self.assertEqual(d['roles'][0]['status'],'multiple')
        self.assertEqual(d['roles'][0]['hits'],2)
        self.assertEqual(len(d['roles'][0]['candidates']),1)
        self.assertEqual(d['feature'],'Packed Balance')

    def test_does_not_execute_or_follow_links(self):
        (self.host/'tests').mkdir()
        f=self.host/'tests'/'aux.py'
        f.write_text("touch()\n")
        (self.host/'link.py').symlink_to(f)
        (self.host/'broken.py').write_text("def ???\n")
        (self.host/'unit.py').write_text("raise AssertionError('touch()')\n# touch()\n")
        d=loc.scan(self.host,hints=['side=touch'])
        self.assertEqual(d['parsed'],1)
        self.assertEqual(d['skipped'][0]['file'],'broken.py')
        self.assertEqual(d['roles'][-1]['hits'],0)
        self.assertEqual(loc.scan(self.host,hints=['side=touch'],tests=True)['roles'][-1]['hits'],1)

    def test_callback_and_boolean_call_argument_are_not_configuration(self):
        (self.host/'unit.py').write_text("def arrange(item, *, drop_in):\n    return drop_in(item, strict=True)\n")
        d=loc.scan(self.host)
        self.assertEqual(d['switches'],[])
        self.assertEqual(d['callback_sites'][0]['symbol'],'drop_in')
        self.assertEqual(d['target_declarations'][0]['signature'],'(item, *, drop_in)')

    def test_independent_targets_and_providers_for_same_feature(self):
        for target,method,provider,sig in [
            ('entry_a','purple','Braid','packet, /, *, options'),
            ('entry_b','orange','Fork','*, items, mode=None')]:
            host=self.root/(target+'.py')
            host.write_text('def process(obj): return obj.'+method+'()\n')
            self.provider.write_text('def '+provider+'('+sig+'): ...\n')
            data=loc.scan(host,hints=['负载重排='+method],provider=self.provider,api=[provider])
            entry=next(r for r in data['roles'] if r['role']=='负载重排')
            self.assertEqual(entry['candidates'][0]['symbol'],'obj.'+method)
            self.assertEqual(data['provider']['declarations'][0]['symbol'],provider)
            self.assertEqual(data['feature'],'Packed Balance')

    def test_bad_hints_and_empty_source(self):
        with self.assertRaises(ValueError):
            loc.scan(self.host,hints=['no-separator'])
        self.assertFalse(loc.has_source(loc.scan(self.host)))

if __name__=='__main__':
    unittest.main()
