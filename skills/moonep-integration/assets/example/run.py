"""Run with python3 -B run.py. Reproducible, offline Python scalar simulation."""
import json
from pathlib import Path

from framework.model import E, HOME, R, MoELayer, World

N = 1023
RATE = 0.025


def flatten(x):
    for v in x:
        if isinstance(v, (list, tuple)):
            yield from flatten(v)
        else:
            yield v


def err(a, b):
    x, y = list(flatten(a)), list(flatten(b))
    assert len(x) == len(y)
    return max(abs(i-j) for i,j in zip(x,y))


def data(hot):
    batches, xs, dys = [], [], []
    for r in range(R):
        batch = []
        for i in range(N):
            a,b = (0, 1+i%2) if hot else (i%2,2+i%2)
            p = 0. if i%97 == 0 else .625
            batch.append({a:p,b:1-p})
        batches.append(batch)
        xs.append([.4+((7*i+r)%13)/24 for i in range(N)])
        dys.append([(.9+(i+2*r)%5/10)/N for i in range(N)])
    return batches, xs, dys


def step(layers, xs, batches, home, dys):
    ys = [layer.forward(x,b,home) for layer,x,b in zip(layers,xs,batches)]
    assert [len(y) for y in ys] == [N]*R
    grads = [layer.backward(x,b,home,dy) for layer,x,b,dy in zip(layers,xs,batches,dys)]
    dx,dp,dw = zip(*grads)
    summed = [[sum(row[e][j] for row in dw) for j in range(3)] for e in range(E)]
    updated = [tuple(v - RATE*g for v,g in zip(w,d)) for w,d in zip(home,summed)]
    return dict(output=ys, input_grad=dx, route_grad=dp, home_grad=summed, updated=updated)


def finite_diff(layers, xs, batches, dys, expected):
    # Independent reference via scalar loss. Probe all three weights for the hot expert.
    def loss(w):
        return sum(y*d for layer,x,b,dy in zip(layers,xs,batches,dys)
                   for y,d in zip(layer.forward(x,b,w),dy))
    diff = []
    eps = 1.e-5
    for j in range(3):
        both = []
        for sign in (-1,1):
            weights = [list(w) for w in HOME]
            weights[0][j] += sign*eps
            both.append(loss(weights))
        diff.append((both[1]-both[0])/(2*eps))
    error = err(diff,expected)
    assert error < 1.e-8
    return error


def scenario(hot, multiplier=1):
    batches, xs, dys = data(hot)
    world = World(batches, capacity=N+1, threshold=2688)
    world.multiplier = multiplier
    native = [MoELayer(False,r,world) for r in range(R)]
    enabled = [MoELayer(True,r,world) for r in range(R)]
    before = after = HOME
    steps = []
    for s in range(2):
        world.begin(after)
        a = step(native,xs,batches,before,dys)
        b = step(enabled,xs,batches,after,dys)
        errors = {k:err(a[k],b[k]) for k in a}
        assert world.route['actual_copies'] == int(hot)
        assert world.stats['moved_tokens'] == (1022 if hot else 0)
        assert world.stats['gradient_returns'] == (R if hot else 0)
        assert world.stats['prefetches'] == (2*R if hot else 0)
        info = dict(step=s+1, max_abs_error=errors, counters=world.stats,
                    expert0_grad=b['home_grad'][0], replica_grad=world.replica_grad,
                    expert0_after=b['updated'][0])
        if hot:
            assert not any(b['home_grad'][3]) and all(g>0 for g in world.replica_grad)
            if s == 0 and multiplier == 1:
                info["finite_difference_max_abs_error"] = finite_diff(
                    native,xs,batches,dys,b['home_grad'][0])
        if multiplier == 1:
            assert max(errors.values()) < 1.e-12
        elif s == 0:
            assert errors["output"] < 1.e-12 and errors["home_grad"] > .01
        else:
            assert errors["output"] > 1.e-5
        steps.append(info)
        before,after = a["updated"], b["updated"]
    return dict(plan=world.route, steps=steps)


def main():
    result = dict(
        scope='Offline scalar simulation with an illustrative allocation policy. No distributed training.',
        geometry=dict(ep=2,experts=4,k=2,tokens_per_rank=N,capacity_per_rank=1024,
                      combined_valid_tokens=2*N,probability_zero_selected_routes=22),
        balanced=scenario(False),hot=scenario(True))
    result["faults"] = {}
    for name, mode in (("missing",0),("duplicate",2)):
        steps = scenario(True,mode)["steps"]
        result["faults"][name] = dict(step1_home_grad_error=steps[0]['max_abs_error']['home_grad'],
                                      step1_output_error=steps[0]['max_abs_error']['output'],
                                      step2_output_error=steps[1]['max_abs_error']['output'])
    text = json.dumps(result,ensure_ascii=False,indent=2)
    Path(__file__).with_name('result.json').write_text(text+'\n',encoding='utf-8')
    print(text)
    print('PASS: 2 positive scenarios and 2 fault injections, 2 updates each.')


if __name__ == "__main__":
    main()
