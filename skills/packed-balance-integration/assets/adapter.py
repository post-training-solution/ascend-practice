"""按完整微批重排一次更新。只依赖标准库，数据与并行约定由调用方提供。"""
from itertools import islice
from math import isfinite
from operator import index


def _integer(value, name, minimum=1):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def balance_window(rows, *, cost, guard_peak=False):
    """输入为一次完整更新的各逻辑分片。每个元素是不可拆分的微批。"""
    if type(guard_peak) is not bool:
        raise ValueError("guard_peak must be a boolean")
    rows = tuple(tuple(row) for row in rows)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected equally many microbatches per partition")
    tasks = []
    baseline = 0.0
    for row in rows:
        load = 0.0
        for unit in row:
            score = cost(unit)
            if isinstance(score, (bool, str, bytes)):
                raise ValueError("expected a numeric microbatch cost")
            try:
                score = float(score)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("invalid microbatch cost") from exc
            if score < 0 or not isfinite(score):
                raise ValueError("cost must be finite and nonnegative")
            tasks.append((score, unit))
            load += score
        if guard_peak and not isfinite(load):
            raise ValueError("cumulative workload overflow")
        baseline = max(baseline, load)
    # 同分保留输入次序，避免比较任意类型的样本键。
    tasks.sort(key=lambda pair: pair[0], reverse=True)
    output = [[] for _ in rows]
    loads = [0.0] * len(rows)
    for offset in range(0, len(tasks), len(rows)):
        order = sorted(range(len(rows)), key=loads.__getitem__)
        for dest, (value, unit) in zip(order, tasks[offset:offset+len(rows)]):
            output[dest].append(unit)
            loads[dest] += value
            if not isfinite(loads[dest]):
                raise ValueError("cumulative workload overflow")
    # 对照 TorchTurbo PR #84 的 _assign，所有分片在同一窗口做同一决定。
    if guard_peak and max(loads) > baseline:
        return rows
    return tuple(tuple(row) for row in output)


def _layout(partition, base):
    size, local, count = partition(base)
    size = _integer(size, "partitions")
    local = _integer(local, "local slot", 0)
    if local >= size:
        raise ValueError("local slot outside partition range")
    return size, local, _integer(count, "items per stream", 0)


class _Balanced:
    def __init__(self, base, layout, partition, stream, batch, block, cost, advance, confirm_plan, guard_peak):
        self.guard_peak = guard_peak
        self.confirm_plan = confirm_plan
        self.base, self.layout = base, layout
        self.partition, self.stream = partition, stream
        self.batch, self.block = batch, block
        self.cost, self.advance = cost, advance

    def __len__(self):
        return self.layout[2]

    def set_epoch(self, epoch):
        if self.advance is None:
            raise RuntimeError("supply advance(base, epoch) to change the epoch")
        self.advance(self.base, epoch)

    def __iter__(self):
        if _layout(self.partition, self.base) != self.layout:
            raise ValueError("partition changed, rebuild the wrapper")
        size, local, remaining = self.layout
        feeds = [iter(self.stream(self.base, slot)) for slot in range(size)]
        if len({id(it) for it in feeds}) != size:
            raise ValueError("partitions must not share one iterator")
        while remaining:
            take = min(remaining, self.block)
            rows = [tuple(islice(feed, take)) for feed in feeds]
            if any(len(row) != take for row in rows):
                raise ValueError("partition shorter than declared")
            remaining -= take
            if take < self.block:
                yield from rows[local]
                continue
            units = [[row[i:i+self.batch] for i in range(0, take, self.batch)]
                     for row in rows]
            plan = balance_window(units, cost=self.cost, guard_peak=self.guard_peak)
            if self.confirm_plan is not None and self.confirm_plan(plan) is not True:
                raise ValueError("partitions disagree on the update plan")
            for unit in plan[local]:
                yield from unit
        if any(tuple(islice(feed, 1)) for feed in feeds):
            raise ValueError("partition longer than declared")


def wrap_sampler(base, *, enabled=False, partition=None, stream=None, batch_size=None,
                 batches_per_update=None, cost=None, read_cost=None, advance=None,
                 confirm_plan=None, guard_peak=False):
    """定长索引流适配。cost(unit) 直接评分，或由 read_cost(base) 一次构造。

    partition(base) 返回分片数、本地序号、每条流长度。stream(base, slot)
    按当前轮次重建独立分片。advance(base, epoch) 由需要更新轮次的调用方提供。
    """
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return base
    if type(guard_peak) is not bool:
        raise ValueError("guard_peak must be a boolean")
    if isinstance(base, _Balanced):
        raise ValueError("already balanced")
    if not callable(partition) or not callable(stream):
        raise ValueError("explicit partition and stream callbacks required")
    layout = _layout(partition, base)
    if layout[0] == 1:
        return base
    batch = _integer(batch_size, "batch_size")
    block = batch * _integer(batches_per_update, "batches_per_update")
    if (cost is None) == (read_cost is None):
        raise ValueError("supply either cost or read_cost")
    if confirm_plan is not None and not callable(confirm_plan):
        raise ValueError("confirm_plan must be callable")
    if advance is not None and not callable(advance):
        raise ValueError("advance must be callable")
    if layout[2] < block:
        return base
    if read_cost is not None:
        cost = read_cost(base)
        if cost is None:  # 已在所有分片确认该输入不适用。
            return base
    if not callable(cost):
        raise ValueError("expected a microbatch cost callback")
    return _Balanced(base, layout, partition, stream, batch, block, cost, advance, confirm_plan, guard_peak)
