"""Offline tests for opaque units and two unrelated partition conventions."""
from collections import Counter
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location(
    "packed_balance_example", Path(__file__).resolve().parents[1] / "assets" / "adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Queue:
    def __init__(self, lanes, lane=0):
        self.lanes, self.owner, self.round = lanes, lane, 0

    def replay(self, lane):
        row = self.lanes[lane]
        return reversed(row) if self.round % 2 else iter(row)


def wrap(queue, **updates):
    kwargs = dict(enabled=True, batch_size=1, batches_per_update=2,
                  partition=lambda q: (len(q.lanes), q.owner, len(q.lanes[0])),
                  stream=Queue.replay, cost=sum,
                  advance=lambda q, e: setattr(q, 'round', e))
    kwargs.update(updates)
    return adapter.wrap_sampler(queue, **kwargs)


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.q = Queue([[256, 200], [72, 96]])

    def test_peak_guard_preserves_the_better_original_plan(self):
        rows = ((8, 6, 2), (5, 4, 7))
        self.assertEqual(adapter.balance_window(rows, cost=float), ((8, 5, 4), (7, 6, 2)))
        cost = Mock(side_effect=float)
        self.assertEqual(adapter.balance_window(rows, cost=cost, guard_peak=True), rows)
        self.assertEqual(cost.call_count, 6)
        for rank in range(2):
            plan = wrap(Queue(rows, rank), batches_per_update=3, guard_peak=True)
            self.assertEqual(tuple(plan), rows[rank])
        self.assertEqual(list(wrap(self.q, guard_peak=True)), [256, 72])
        with self.assertRaises(ValueError):
            wrap(self.q, guard_peak="false")

    def test_disabled_identity_and_no_metadata(self):
        self.assertIs(adapter.wrap_sampler(self.q), self.q)
        spy = Mock()
        self.assertIs(wrap(self.q, enabled=False, partition=spy), self.q)
        for rows in ([[1, 2]], [[1], [2]]):
            q = Queue(rows)
            self.assertIs(wrap(q, cost=None, read_cost=spy), q)
        spy.assert_not_called()
        self.assertIs(wrap(self.q, cost=None, read_cost=lambda source: None), self.q)
        with self.assertRaises(ValueError):
            wrap(self.q, enabled="false")

    def test_custom_reader_string_keys_and_named_partitions(self):
        # No numeric rank, dataset attributes, or built-in epoch method.
        src = dict(routes={"sun": ["A", "B"], "moon": ["D", "C"]},
                   home="moon", work={"A": 256, "B": 200, "C": 96, "D": 72})
        keys = tuple(src["routes"])
        lookup = Mock(return_value=lambda unit: src["work"][unit[0]])
        result = adapter.wrap_sampler(
            src, enabled=True, batch_size=1, batches_per_update=2,
            partition=lambda s: (len(keys), keys.index(s["home"]), len(s["routes"][s["home"]])),
            stream=lambda s, i: s["routes"][keys[i]], read_cost=lookup)
        self.assertEqual(list(result), ["B", "C"])
        self.assertEqual(list(result), ["B", "C"])
        lookup.assert_called_once_with(src)
        self.assertEqual(src["routes"]["moon"], ["D", "C"])

    def test_reject_inconsistent_decisions_before_yielding(self):
        agreed = []
        list(wrap(self.q, confirm_plan=lambda p: agreed.append(p) is None))
        other = Queue(self.q.lanes, 1)
        altered = wrap(other, cost=lambda unit: 300-sum(unit),
                       confirm_plan=lambda p: p == agreed[0])
        with self.assertRaisesRegex(ValueError, 'partitions disagree'):
            next(iter(altered))

    def test_injected_cost_and_wave_maxima(self):
        before = self.q.lanes
        after = [list(wrap(Queue(before, k))) for k in range(2)]
        self.assertEqual(after, [[256, 72], [200, 96]])
        score = lambda rows: sum(map(max, zip(*rows)))
        self.assertEqual((score(before), score(after)), (456, 352))
        print("Synthetic costs only: sum of wave maxima 456 -> 352")

    def test_whole_opaque_units_with_variable_sizes_and_equal_cost(self):
        rows = [[{"x":[1]}, {"x":[2,3]}], [{"x":[4,5,6]}, {"x":[]}]]
        out = adapter.balance_window(rows, cost=lambda item: len(item["x"]))
        self.assertIs(out[0][0], rows[1][0])
        self.assertIs(out[0][1], rows[1][1])
        tied = adapter.balance_window(rows, cost=lambda item: 0)
        self.assertIs(tied[1][0], rows[0][1])
        self.assertEqual(Counter(id(b) for row in rows for b in row),
                         Counter(id(b) for row in out for b in row))

    def test_complete_windows_sp_copies_duplicates_and_partial_tail(self):
        rows = [[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 0],
                [4, 5, 6, 7, 12, 13, 14, 14, 15, 1, 2]]
        replicas = [list(wrap(Queue(rows, k), batch_size=2)) for k in (1,0,1,0)]
        self.assertEqual(replicas[:2], replicas[2:])
        after = replicas[1::-1]
        self.assertNotEqual(rows, after)
        for start in (0, 4):
            def units(streams):
                return Counter(tuple(row[j:j+2]) for row in streams for j in (start, start+2))
            self.assertEqual(units(rows), units(after))
        self.assertEqual([r[8:] for r in rows], [r[8:] for r in after])

    def test_epoch_hook_and_resume(self):
        q = Queue([[4, 3, 8, 7], [1, 2, 5, 6]])
        result = wrap(q)
        prior = list(result)
        result.set_epoch(1)
        self.assertEqual(q.round, 1)
        resumed = list(result)[2:]
        self.assertNotEqual(prior[2:], resumed)
        result.set_epoch(1)
        self.assertEqual(list(result)[2:], resumed)
        with self.assertRaises(RuntimeError):
            wrap(q, advance=None).set_epoch(1)

    def test_bad_configuration_and_double_wrapping(self):
        for arg in (dict(partition=None), dict(stream=None), dict(batch_size=None),
                    dict(batch_size=0), dict(batches_per_update=False),
                    dict(partition=lambda source: (2, 2, 5)), dict(cost=None),
                    dict(read_cost=lambda s: sum)):
            with self.assertRaises(ValueError):
                wrap(self.q, **arg)
        with self.assertRaises(ValueError):
            wrap(wrap(self.q))

    def test_stream_lengths_shared_iterators_and_topology_changes(self):
        for other in ([0], [0, 1, 2]):
            with self.assertRaises(ValueError):
                list(wrap(Queue([[0, 1], other])))
        result = wrap(self.q)
        self.q.owner = 1
        with self.assertRaises(ValueError):
            list(result)
        common = iter(range(4))
        with self.assertRaises(ValueError):
            list(wrap(self.q, stream=lambda source, slot: common))

    def test_invalid_or_missing_cost_and_ragged_window(self):
        for v in (-1, True, None, '2', float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                list(wrap(self.q, cost=lambda unit: v))
        with self.assertRaises(KeyError):
            list(wrap(self.q, cost=lambda unit: {}[unit[0]]))
        with self.assertRaises(ValueError):
            adapter.balance_window([[1], [2,3]], cost=float)


if __name__ == "__main__":
    unittest.main(verbosity=2)
