"""Two logical workers, a scalar expert network and an illustrative placement policy."""
from math import exp
from types import SimpleNamespace as NS

from .adapter import audit_routes, execute_planned

R, E, K = 2, 4, 2
L = E // R
HOME = [(0.35 + 0.1 * i, 0.8 - 0.04 * i, 0.55 + 0.08 * i) for i in range(E)]


def router(batch):
    # A selected zero probability is still a route.
    return [tuple(sorted(row)) for row in batch], [tuple(row[i] for i in sorted(row)) for row in batch]


def native_dispatch(x, ids, probs, weights):
    return [sum(p * ffn(z, weights[e])[0] for e, p in zip(ix, ps))
            for z, ix, ps in zip(x, ids, probs)]


def ffn(z, weight):
    """Scalar SwiGLU. Returns output, dy/dx, dy/d(gate,up,down)."""
    g, u, d = weight
    s = 1 / (1 + exp(-g*z))
    a = g*z*s
    da = s + g*z*s*(1-s)
    return a*u*z*d, u*d*(a + da*g*z), (da*z*u*z*d, a*z*d, a*z*u)


def gradients(x, ids, probs, weights, dy):
    dw = [[0.0]*3 for _ in weights]
    dx, dp = [], []
    for z, ix, ps, grad in zip(x, ids, probs, dy):
        total = .125 * grad  # shared branch
        for e, p in zip(ix, ps):
            y, dz, grad_w = ffn(z, weights[e])
            dp.append(grad*y)
            total += grad*p*dz
            for a in range(3):
                dw[e][a] += grad*p*grad_w[a]
        dx.append(total)
    return dx, dp, dw


class MoELayer:
    def __init__(self, enabled, rank, world):
        self.rank = rank
        self.executor = ReplicaExecutor(world, rank) if enabled else None

    def forward(self, x, batch, home):
        ids, probs = router(batch)
        if self.executor is None:
            routed = native_dispatch(x, ids, probs, home)
        else:
            # The host has already restored this step's expert parameters.
            assert home is self.executor.world.home
            routed = self.executor.forward(x, ids, probs)
        return [y + .125*z for y,z in zip(routed,x)]

    def backward(self, x, batch, home, dy):
        if self.executor is None:
            return gradients(x, *router(batch), home, dy)
        return self.executor.backward(dy)


def padded(ids, probs, n):
    assert len(ids) <= n
    pad = [tuple((i*K+j) % E for j in range(K)) for i in range(len(ids), n)]
    return ids + pad, probs + [(0.,0.)]*len(pad)


class World:
    """Deterministic two-rank oracle for a single hot expert. No native allocator."""
    def __init__(self, batches, capacity, threshold):
        self.capacity, self.threshold = capacity, threshold
        self.ids = [padded(*router(b), capacity)[0] for b in batches]
        self.batches = batches

    def begin(self, home):
        self.home = home
        self.stats = dict(prefetches=0, gradient_returns=0, moved_tokens=0, remapped=0)
        self.replica_grad = [0.]*3

    def build_route(self, ids, group):
        assert self.ids[group] == ids
        slots = len(ids)*K
        threshold = self.threshold
        load = [sum(e//L == r for seq in self.ids for row in seq for e in row) for r in range(R)]
        move = load[0]-slots if load[0] > threshold else 0
        extra = int(move>0)
        width = L+extra
        mapping = [0,1,-1,2,3,0] if extra else [0,1,2,3]
        copies = [[-1,-1],[0 if extra else -1,-1]]
        counts = [[0]*(width*R) for _ in range(R)]
        virtual = [[],[]]
        remain = sum(e == 0 for seq in self.ids for row in seq for e in row)
        for src, seq in enumerate(self.ids):
            for row in seq:
                out = []
                for e in row:
                    v = e//L*width + e%L
                    if e == 0:
                        remain -= 1
                        if remain < move:
                            v = 2*width-1
                    assert mapping[v] == e
                    counts[src][v] += 1
                    out.append(v)
                virtual[src].append(out)
        after = [sum(sum(row[r*width:(r+1)*width]) for row in counts) for r in range(R)]
        assert sum(after) == R*slots and (not extra or after == [slots]*R)
        self.route = dict(load=load, threshold=threshold, after=after, virtual_to_home=mapping,
                          actual_copies=sum(i>=0 for row in copies for i in row),
                          slots_allocated=extra*R, counts_by_source=counts)
        return NS(virtual_ids=virtual[group], counts_by_source=counts, width=width,
                  copies=copies, extra_experts=extra, mapping=mapping)

    def prefetch_weight(self, plan):
        # Fetch from the current step. Count logical copies per participant.
        buf = [tuple(self.home[h]) if h>=0 else None for h in plan.mapping]
        if plan.extra_experts:
            self.stats['prefetches'] += 1
        return buf

    def return_generated_gradients(self, dw, plan, multiplier):
        home = [[0.]*3 for _ in range(E)]
        for v, h in enumerate(plan.mapping):
            if h < 0:
                assert not any(dw[v])
                continue
            replica = v % (L+plan.extra_experts) >= L
            for j, g in enumerate(dw[v]):
                home[h][j] += g*(multiplier if replica else 1)
                if replica:
                    self.replica_grad[j] += g
        if plan.extra_experts:
            self.stats['gradient_returns'] += 1
        return home


class ReplicaExecutor:
    def __init__(self, world, rank):
        self.world, self.rank = world, rank
        self.pending = []

    def forward(self, x, ids, probs):
        n = self.world.capacity
        flat = x + [0.]*(n-len(x))
        ids, probs = padded(ids, probs, n)
        plan = self.world.build_route(ids, self.rank)

        def check(p):
            assert len(p.virtual_ids) == n
            assert p.counts_by_source[self.rank] == [
                sum(v == slot for row in p.virtual_ids for v in row)
                for slot in range(len(p.mapping))]
            report = audit_routes(
                owners={e: e//L for e in range(E)},
                slots={v:(h,v//p.width) for v,h in enumerate(p.mapping) if h>=0},
                selected={(i,j):ids[i][j] for i in range(len(x)) for j in range(K)},
                placed={(i,j):p.virtual_ids[i][j] for i in range(len(x)) for j in range(K)})
            self.world.stats["moved_tokens"] += report["moved"]
            self.world.stats["remapped"] += sum(
                v != ids[i][j] for i, row in enumerate(p.virtual_ids[:len(x)])
                for j,v in enumerate(row))

        def execute(p, weights):
            output = [0.]*n
            routes = sorted((v,tok,j) for tok,row in enumerate(p.virtual_ids)
                            for j,v in enumerate(row))
            for v, tok, j in routes:
                output[tok] += probs[tok][j]*ffn(flat[tok],weights[v])[0]
            return output

        def restore(p, output):
            assert len(output) == n and all(y == 0. for y in output[len(x):])
            return output[:len(x)]

        result, ticket = execute_planned(
            plan=plan, check=check, prefetch=self.world.prefetch_weight,
            execute=execute, restore=restore,
            return_gradients=lambda p,dw: self.world.return_generated_gradients(
                dw,p,self.world.multiplier))
        self.pending.append((x, probs[:len(x)], ticket))
        return result

    def backward(self, dy):
        x, probs, ticket = self.pending.pop()
        plan = ticket.plan
        buf = self.world.prefetch_weight(plan)
        dx, dp, dw = gradients(x, plan.virtual_ids[:len(x)], probs, buf, dy)
        home = ticket.consume(dw)
        ticket.verify_consumed()
        return dx, dp, home
