"""Portable MoonEP callbacks, placement validation and backward safety."""
from pathlib import Path
import importlib.util
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location(
    'moonep_adapter', Path(__file__).resolve().parents[1] / 'assets' / 'adapter.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class Routes(unittest.TestCase):
    def setUp(self):
        self.case = dict(
            owners={"A": "west", "B": "west", "C": "east"},
            slots={41: ("A", "west"), 7: ("A", "east"),
                   10: ("B", "west"), 12: ("C", "east"), 85: ("B", "east")},
            selected={(0,0):"A", (0,1):"B", (1,0):"A", (2,0):"A"},
            placed={(0,0):41, (0,1):10, (1,0):7, (2,0):7})

    def test_noncontiguous_ids_unused_slot_and_hot_expert(self):
        self.assertEqual(a.audit_routes(**self.case),
                         dict(routes=4, moved=2, active_replicas=1))

    def test_balanced_and_empty_participants(self):
        self.case['placed'].update({(1,0):41, (2,0):41})
        self.assertEqual(a.audit_routes(**self.case)['moved'], 0)
        self.case.update(selected={}, placed={})
        self.assertEqual(a.audit_routes(**self.case)['routes'], 0)

    def test_missing_route_wrong_expert_or_unknown_slot(self):
        for slot in (None, 10, 99):
            placed = dict(self.case['placed'])
            if slot is None:
                del placed[1,0]
            else:
                placed[1,0] = slot
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                a.audit_routes(**{**self.case, 'placed':placed})


class Operations(unittest.TestCase):
    def test_explicit_transfer_with_fresh_weights_and_separate_plans(self):
        # A host where the fetch operation returns a dictionary keyed by slot.
        owner = {'x':2, 'y':5}
        def forward(mapping):
            def reduce_to_owner(plan, gradients):
                result = {e:0 for e in owner}
                for slot, g in gradients.items():
                    result[plan[slot]] += g
                return result
            return a.execute_planned(
                plan=mapping, check=lambda p:self.assertTrue(set(p.values()) <= set(owner)),
                prefetch=lambda p:{v:owner[e] for v,e in p.items()},
                execute=lambda p,w:[w[v]*3 for v in p],
                restore=lambda p,rows:rows[::-1],
                return_gradients=reduce_to_owner)

        out, first = forward({1:'x',3:'x',5:'y'})
        self.assertEqual(out,[15,6,6])
        _, second = forward({1:'y',3:'y',5:'x'})
        self.assertEqual(second.consume({1:3,3:8,5:7}),{'y':11,'x':7})
        self.assertEqual(first.consume({1:3,3:8,5:7}),{'x':11,'y':7})
        first.verify_consumed()
        with self.assertRaises(RuntimeError):
            first.consume({})
        owner['x'] = 9
        self.assertEqual(forward({9:'x'})[0],[27])

    def test_reused_mapping_is_retained_until_backward(self):
        original = {1:'first'}
        _, ticket = a.execute_planned(
            plan=original, check=lambda p: True, retain_plan=dict.copy,
            prefetch=None, execute=lambda p,w: 0, restore=lambda p,x: x,
            return_gradients=lambda p,g: {p[1]:g})
        original[1]='next'
        self.assertEqual(ticket.consume(5),{'first':5})

    def test_fused_target_owns_prefetch_and_return(self):
        # A host where planning returns an opaque handle; the complete path
        # including gradient returns belongs to the target implementation.
        handle = object()
        run = Mock(return_value=('already combined',))
        out,ticket = a.execute_planned(
            plan=handle, check=lambda p:self.assertIs(p,handle), prefetch=None,
            execute=lambda p,_:run(schedule=p), restore=lambda _,x:x, return_gradients=None)
        run.assert_called_once_with(schedule=handle)
        self.assertEqual(out,('already combined',))
        self.assertIsNone(ticket)

    def test_missing_or_failed_return_and_no_retry(self):
        failed = Mock(side_effect=ValueError('transfer failure'))
        output,ticket = a.execute_planned(
            plan=(), check=lambda p:None, prefetch=None, execute=lambda p,_:[],
            restore=lambda p,x:x, return_gradients=failed)
        self.assertEqual(output,[])
        with self.assertRaises(RuntimeError):
            ticket.verify_consumed()
        with self.assertRaises(ValueError):
            ticket.consume([])
        with self.assertRaises(RuntimeError):
            ticket.consume([])
        with self.assertRaises(RuntimeError):
            ticket.verify_consumed()
        failed.assert_called_once_with((),[])

    def test_invalid_plan_or_callback_prevents_execution(self):
        work = Mock()
        args = dict(plan={},check=Mock(side_effect=ValueError('invalid plan')),
                    prefetch=work, execute=work, restore=work, return_gradients=work)
        with self.assertRaises(ValueError):
            a.execute_planned(**args)
        with self.assertRaises(TypeError):
            a.execute_planned(**{**args, 'return_gradients':False})
        work.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
