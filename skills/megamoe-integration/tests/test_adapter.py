"""仅使用本技能的适配器和标准库。"""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock


spec = importlib.util.spec_from_file_location(
    "megamoe_example", Path(__file__).resolve().parents[1] / "assets" / "adapter.py"
)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class MegaMoEContract(unittest.TestCase):
    def test_disabled_preserves_original_callable_without_setup(self):
        native, create = Mock(), Mock()
        routed = adapter.bind_megamoe(native, create=create)
        self.assertIs(routed, native)
        routed(1, selected=[])
        native.assert_called_once_with(1, selected=[])
        create.assert_not_called()

    def test_configuration_errors_before_setup(self):
        create = Mock()
        with self.assertRaises(TypeError):
            adapter.bind_megamoe(Mock(), enabled="false", create=create)
        for field in ("create", "prepare", "validate", "invoke", "restore"):
            callbacks = dict(create=create, prepare=Mock(), validate=Mock(), invoke=Mock())
            callbacks[field] = 3
            with self.subTest(field=field), self.assertRaises(TypeError):
                adapter.bind_megamoe(Mock(), enabled=True, **callbacks)
        create.assert_not_called()

    def test_keyword_routes_current_parameters_and_output_pair(self):
        weights = {"current": object()}
        calls = []
        native = Mock()
        def evaluate(data, *, picked, params):
            calls.append((data, picked, params))
            return {"values": data}
        create = Mock(return_value=evaluate)
        routed = adapter.bind_megamoe(
            native, enabled=True, create=create,
            prepare=lambda x, *, routes: (x, routes, weights["current"]),
            validate=lambda work: len(work[0]) == len(work[1]),
            invoke=lambda fn, work: fn(work[0], picked=work[1], params=work[2]),
            restore=lambda result, work: (result["values"], None))
        for _ in range(2):
            weights["current"] = object()
            self.assertEqual(routed([7], routes=[5]), ([7], None))
            self.assertIs(calls[-1][2], weights["current"])
        self.assertEqual(len(calls), 2)
        create.assert_called_once_with()
        native.assert_not_called()

    def test_different_positional_signature_and_variable_routes(self):
        # 第二种目标将输入和路由分开传入，专家名非连续，并直接返回字典。
        class Evaluator:
            def apply(self, request, /):
                return {"sum": sum(value*request["values"][name]
                                   for name, value in request["routes"])}
        def native(route_pairs, values, /):
            raise AssertionError("should not call the original path")
        def check(request):
            for name, _ in request["routes"]:
                if name not in request["values"]:
                    raise ValueError("unknown expert")
        routed = adapter.bind_megamoe(
            native, enabled=True, create=Evaluator,
            prepare=lambda routes, values: dict(routes=routes, values=values),
            validate=check, invoke=lambda engine, work: engine.apply(work))
        self.assertEqual(routed([("east", .25), ("west", .75)], {"east": 2, "west": 6}),
                         {"sum": 5.})
        self.assertEqual(routed([], {}), {"sum": 0})
        with self.assertRaisesRegex(ValueError, "unknown"):
            routed([("retired", .5)], {})

    def test_cannot_silently_use_native_after_execution_error(self):
        native = Mock()
        invoke = Mock(side_effect=RuntimeError("execution error"))
        route = adapter.bind_megamoe(native, enabled=True, create=object, prepare=list,
                                    validate=lambda work: None, invoke=invoke)
        with self.assertRaisesRegex(RuntimeError, "execution error"):
            route([])
        invoke.assert_called_once()
        native.assert_not_called()

    def test_failed_validation_prevents_execution(self):
        invoke = Mock()
        native = Mock()
        route = adapter.bind_megamoe(native, enabled=True, create=object, prepare=list,
                                    validate=lambda work: False, invoke=invoke)
        with self.assertRaises(ValueError):
            route([1])
        invoke.assert_not_called()
        native.assert_not_called()

    def test_empty_input_still_reaches_selected_implementation(self):
        invoke = Mock(return_value=[])
        route = adapter.bind_megamoe(Mock(), enabled=True, create=object, prepare=list,
                                    validate=lambda work: None, invoke=invoke)
        self.assertEqual(route([]), [])
        invoke.assert_called_once()

    def test_selected_zero_and_original_objects_preserved(self):
        score = object()
        result = adapter.routes_from_mask([[True, False, True]], [[0, .8, score]], 2)
        self.assertEqual(result, [[(0, 0), (2, score)]])
        self.assertIs(result[0][1][1], score)

    def test_variable_width_and_empty_rows(self):
        self.assertEqual(adapter.routes_from_mask([[False], [True]], [[3], [2]]),
                         [[], [(0, 2)]])
        self.assertEqual(adapter.routes_from_mask([], [], 2), [])

    def test_fixed_width_and_malformed_rows(self):
        for mask, scores, k in (([[True, False]], [[.5, .5]], 2),
                                ([[True, True]], [[.5, .5]], 1),
                                ([[True]], [[]], 1), ([], [[0]], 1),
                                ([[1]], [[0]], 1), ([], [], 0)):
            with self.subTest(mask=mask, scores=scores, k=k), self.assertRaises(ValueError):
                adapter.routes_from_mask(mask, scores, k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
