"""Run from any directory with python3 -B /path/to/run.py. No external dependencies."""
from copy import deepcopy
from pathlib import Path
import json
from fake import Reference, Rows
from baseline import moe_layer as native
from target import moe_layer as target
from target.adapter import routes_from_mask

ROOT = Path(__file__).resolve().parent
X = [[1.,.5,.1], [.1,.9,.3], [.45,.25,.85], [.6,.55,.3]]
UP = [[.7,-.3,.5], [-.4,.6,.2], [.2,.25,-.65], [-.4,.7,-.1]]
EPS = 1e-5
LR = 0.05


def slots(rows):
    if rows and isinstance(rows[0], list):
        for row in rows:
            yield from slots(row)
    else:
        for i in range(len(rows)):
            yield rows, i


def flat(rows):
    return [r[i] for r, i in slots(rows)]


def diff(a, b):
    assert len(a) == len(b)
    return max((abs(x-y) for x,y in zip(a,b)), default=0.)


def grads(rows, loss):
    result = []
    for row,i in slots(rows):
        v = row[i]
        row[i] = v + EPS
        up = loss()
        row[i] = v - EPS
        down = loss()
        row[i] = v
        result.append((up-down)/(2 * EPS))
    return result


def loss(model, hidden, probs=None):
    y, aux = model.forward(hidden, probs)
    return sum(v*w for v,w in zip(flat(y),flat(UP))) + aux


def run(model, op=None):
    hidden = Rows(deepcopy(X))
    y, aux = model.forward(hidden)
    first = dict(model.events, fused=op.calls if op else 0)
    mask, probs, _ = model.router(hidden)
    members = [[(i, pr[i]) for i,v in enumerate(m) if v]
               for m, pr in zip(mask.rows, probs.rows)]
    if op:
        assert op.routes == members
        assert op.received == (id(model.experts.weight1), id(model.experts.weight2))
    assert sum(p == 0 for row in members for _,p in row) == 1
    assert set(i for row in members for i,_ in row) == {0, 1, 2}
    params = model.parameters()
    deriv = {name:grads(rows,lambda: loss(model,hidden)) for name,rows in params.items()}
    deriv["input"] = grads(hidden.rows,lambda: loss(model,hidden))
    deriv["route_prob"] = grads(probs.rows,lambda: loss(model,hidden,probs))
    assert abs(deriv["route_prob"][1]) > 1e-5  # selected with weight zero
    assert all(max(map(abs,v)) > 1e-4 for v in deriv.values())
    assert not any(deriv["w1"][-12:]) and not any(deriv["w2"][-6:])  # idle expert
    for name, rows in params.items():
        for (r,i),g in zip(slots(rows),deriv[name]):
            r[i] -= LR*g
    updated = [z for rows in params.values() for z in flat(rows)]
    y2, _ = model.forward(hidden)
    return dict(first=first, y=flat(y), aux=aux, grads=deriv, updated=updated, y2=flat(y2))


def compare(ref, other):
    delta = {k:diff(ref[k],other[k]) for k in ("y","updated","y2")}
    delta['aux'] = abs(ref['aux']-other['aux'])
    delta.update({"grad_"+k:diff(v,other['grads'][k]) for k,v in ref['grads'].items()})
    assert max(delta.values()) < 1e-8, delta
    return delta


def trial():
    original = native.prepare_model(native.TrainConfig())
    disabled = target.prepare_model(target.TrainConfig())
    config = target.TrainConfig(alternate_path=True)
    installed = target.MoELayer(config)
    before = installed.parameters()
    objects = (installed.experts.weight1, installed.experts.weight2)
    op = Reference()
    enabled = target.prepare_model(config, factory=lambda: op, model=installed)
    after = enabled.parameters()
    assert before.keys() == after.keys()
    assert all(before[k] is after[k] for k in before)
    assert objects[0] is enabled.experts.weight1 and objects[1] is enabled.experts.weight2
    assert original.parameters() == disabled.parameters() == enabled.parameters()
    ref, off, on = run(original), run(disabled), run(enabled, op)
    assert ref == off
    assert ref["first"] == dict(router=1,dispatch=1,combine=1,shared=1,module_entry=1,native_ffn=1,fused=0)
    assert on["first"] == dict(router=1,shared=1,module_entry=1,fused=1)
    assert diff(on["y"],on["y2"]) > 1e-5
    # Emulate a fresh post-unshard view, then a rank with zero tokens.
    old = enabled.experts.weight1
    enabled.experts.weight1 = Rows(deepcopy(old.rows))
    assert flat(enabled.forward(Rows(X))[0]) == on["y2"]
    assert op.received[0] == id(enabled.experts.weight1) != id(old)
    calls = op.calls
    assert enabled.forward(Rows([]))[0] == [] and op.calls == calls + 1
    op.failure = True
    try:
        enabled.forward(Rows(X))
    except RuntimeError as exc:
        assert str(exc) == "simulated execution error"
    else:
        raise AssertionError("backend failure swallowed")
    assert not enabled.events["dispatch"] and not enabled.events["combine"]
    # A deliberate integration error: one dropped slot plus unmasked probabilities.
    bad = [[False,True,False,False]]
    dense = [[.35,.5,.08,.07]]
    try:
        routes_from_mask(bad,dense,2)
    except ValueError as exc:
        error = str(exc)
    else:
        raise AssertionError("invalid mask must be rejected in strict mode")
    return dict(
        evidence="Python standard library, single-process reference implementation, numerical derivatives only",
        geometry=dict(T=4,H=3,I=2,E=4,K=2,selected=8,zero_selected=1,empty_experts=1),
        parameters=dict(same_objects=True,groups=list(after),scalar_count=len(on["updated"])),
        calls_first_forward={"off":off["first"], "on":on["first"]},
        native_to_off_exact=ref == off, activation_changed_after_sgd=diff(on["y"],on["y2"]),
        grad_comparison=dict(method="central difference",epsilon=EPS,
                             scalar_count=sum(map(len,ref["grads"].values())),
                             selected_zero_route_derivative=on["grads"]["route_prob"][1]),
        on_vs_off_max_abs=compare(off,on), sgd_lr=LR,
        empty_input_entered=True,fresh_weight_received=True,backend_failure_propagated=True,
        bad_mask_probe=dict(selected=[1],K=2,strict_error=error))


if __name__ == "__main__":
    result=trial()
    body=json.dumps(result,ensure_ascii=False,indent=2)
    (ROOT/"result.json").write_text(body+"\n",encoding="utf-8")
    print(body)
