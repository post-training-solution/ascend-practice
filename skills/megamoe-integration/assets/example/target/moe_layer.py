"""The integrated toy framework. Indexed expert-major dispatch, shared branch and residual."""
import math
import random
from collections import Counter
from dataclasses import dataclass
from fake import Rows
from .adapter import bind_megamoe, routes_from_mask

H, I, E, K = 3, 2, 4, 2


@dataclass
class TrainConfig:
    seed: int = 137
    alternate_path: bool = False


def linear(row, weight):
    return [sum(a*b for a,b in zip(row, col)) for col in zip(*weight)]


class Experts:
    def __init__(self, matrix, events):
        self.weight1 = Rows([matrix(H, 2*I) for _ in range(E)])
        self.weight2 = Rows([matrix(I, H) for _ in range(E)])
        self.events = events

    def __call__(self, *args, **kwargs):
        self.events["module_entry"] += 1
        return self.forward(*args, **kwargs)

    def forward(self, groups, *, evaluate=None):
        if evaluate is not None:
            return evaluate(groups)

        self.events["native_ffn"] += 1
        values = []
        for e, group in enumerate(groups):
            for t, p, x in group:
                z = linear(x, self.weight1.rows[e])
                y = [g/(1+math.exp(-g))*u for g,u in zip(z[:I], z[I:])]
                values.append((t, p, linear(y, self.weight2.rows[e])))
        return values


class MoELayer:
    def __init__(self, cfg):
        rng = random.Random(cfg.seed)
        def matrix(m, n):
            return [[rng.uniform(-0.8, 0.8) for _ in range(n)] for _ in range(m)]
        self.events = Counter()
        self.experts = Experts(matrix, self.events)
        self.shared = matrix(H, H)
        self.gate = [[1., 0., 0., -2.], [0., 1., 0., -2.], [0., 0., 1., -2.]]

    def parameters(self):
        return {"w1": self.experts.weight1.rows, "w2": self.experts.weight2.rows,
                "shared": self.shared, "gate": self.gate}

    def router(self, hidden):
        self.events["router"] += 1
        logits = [linear(x, self.gate) for x in hidden.rows]
        masks, probs = [], []
        for t, row in enumerate(logits):
            chosen = sorted(range(E), key=row.__getitem__, reverse=True)[:K]
            mask = [e in chosen for e in range(E)]
            score = [math.exp(v) if mask[e] else 0. for e,v in enumerate(row)]
            if t == 0:
                score[chosen[-1]] = 0.0  # deliberately preserve a selected zero route
            probs.append([v/sum(score) for v in score])
            masks.append(mask)
        aux = 0.001*sum(v*v for row in logits for v in row)
        return Rows(masks), Rows(probs), aux

    def dispatch(self, hidden, mask, probs):
        self.events["dispatch"] += 1
        return [[(t, probs.rows[t][e], x) for t,x in enumerate(hidden.rows)
                 if mask.rows[t][e]] for e in range(E)]

    def combine(self, values, n):
        self.events["combine"] += 1
        merged = [[0.]*H for _ in range(n)]
        for t, p, row in values:
            for j,y in enumerate(row):
                merged[t][j] += p*y
        return merged

    def shared_experts(self, hidden):
        self.events["shared"] += 1
        return [linear(row,self.shared) for row in hidden.rows]

    def routed(self, hidden, *, mask, probabilities):
        groups = self.dispatch(hidden, mask, probabilities)
        return self.combine(self.experts(groups), len(hidden.rows))

    def forward(self, hidden, probs_override=None):
        mask, probs, aux = self.router(hidden)
        if probs_override is not None:
            probs = probs_override
        routed = self.routed(hidden, mask=mask, probabilities=probs)
        shared = self.shared_experts(hidden)
        return [[u+v+w for u,v,w in zip(a,b,c)]
                for a,b,c in zip(hidden.rows,shared,routed)], aux


def check_example(work):
    # 这些维度与布局只属于本例。真实模型应依据其实际数据表示替换。
    hidden, assignments, matrices = work
    if len(hidden.rows) != len(assignments) or any(len(x) != H for x in hidden.rows):
        raise ValueError("input and routing dimensions disagree")
    if any(not 0 <= i < E or not math.isfinite(p) for row in assignments for i,p in row):
        raise ValueError("invalid expert or route probability")
    for matrix, shape in zip(matrices, ((H, 2*I), (I, H))):
        if len(matrix.rows) != E or any(len(m) != shape[0] or any(
                len(r) != shape[1] for r in m) for m in matrix.rows):
            raise ValueError("incorrect example matrix dimensions")


def prepare_model(cfg, factory=None, model=None):
    if model is None:
        model = MoELayer(cfg)

    def prepare(hidden, *, mask, probabilities):
        if any(len(row) != E for row in mask.rows):
            raise ValueError("incorrect example mask width")
        assignments = routes_from_mask(mask.rows, probabilities.rows, K)
        # 本例参数在这里已经可读。延迟加载的工程应在其参数可用的位置取值。
        return hidden, assignments, (model.experts.weight1, model.experts.weight2)

    def invoke(resource, work):
        hidden, assignments, matrices = work
        return model.experts(assignments, evaluate=lambda routes: resource.evaluate(
            routes, inputs=hidden, matrices=matrices))

    model.routed = bind_megamoe(
        model.routed, enabled=cfg.alternate_path, create=factory, prepare=prepare,
        validate=check_example, invoke=invoke, restore=lambda result, work: result["output"])
    return model
