"""自建示例的列表数据和按 token 计算的参考实现。"""

from dataclasses import dataclass
import math


@dataclass
class Rows:
    rows: list


class Reference:
    """直接按输入行计算，不调用示例原有的逐专家计算。"""

    def __init__(self):
        self.calls = 0
        self.failure = False

    def evaluate(self, assignments, *, inputs, matrices):
        self.calls += 1
        if self.failure:
            raise RuntimeError("simulated execution error")
        self.received = tuple(map(id, matrices))
        self.routes = assignments
        gate_up, down = (w.rows for w in matrices)
        width = len(gate_up[0])
        mid = len(down[0])
        out = [[0.] * width for _ in inputs.rows]
        for t, x in enumerate(inputs.rows):
            for e, scale in assignments[t]:
                for j in range(mid):
                    g = math.fsum(x[d] * gate_up[e][d][j] for d in range(width))
                    u = math.fsum(x[d] * gate_up[e][d][j + mid] for d in range(width))
                    weighted = scale * g / (1.0 + math.exp(-g)) * u
                    for d in range(width):
                        out[t][d] += down[e][j][d] * weighted
        return {"output": out}
