"""Local toy pipeline. All names, topology and scores belong to this fixture."""
from dataclasses import dataclass
from itertools import islice
import random


@dataclass
class TrainConfig:
    training: bool = True
    packed: bool = True
    reorder: bool = False
    dp: int = 2
    placement: tuple = (1, 0, 1, 0)  # explicit non-contiguous replica assignment
    batch: int = 2
    gradient_accumulation_steps: int = 3
    seed: int = 1234


def pack_examples():
    # Example costs are arbitrary lookup values in local units, never seconds.
    work = (1040, 544, 320, 384, 408, 416, 352, 308)
    patterns = [(16,)*16, (32,)*8, (64,)*4, (128,)*2, (96,96,64),
                (192,64), (128,64,64), (64,64,64,32)]
    for idx in range(27):
        sizes = patterns[idx % len(patterns)]
        active = tuple(k for k,n in enumerate(sizes,1) for _ in range(n))
        mask = active + (0,)*(256-len(active))
        tokens = tuple((idx+i)%13 if m else 0 for i,m in enumerate(mask))
        labels = tuple((idx+t)%7 if m else -100 for t,m in zip(tokens,mask))
        yield dict(index=idx, input_ids=tokens, labels=labels, attention_mask=mask,
                   work=work[idx % len(work)])


class Cache:
    def __init__(self):
        self.rows = list(pack_examples())
        self.scans = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def work_table(self):
        self.scans += 1
        return {row['index']: row['work'] for row in self.rows}


class DistributedSampler:
    """The trainer supplies logical DP rank. Two SP replicas share each stream."""
    def __init__(self, data, replicas, rank, seed):
        self.dataset, self.num_replicas, self.rank = data, replicas, rank
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return (len(self.dataset)+self.num_replicas-1)//self.num_replicas

    def __iter__(self):
        ids = list(range(len(self.dataset)))
        random.Random(self.seed+self.epoch).shuffle(ids)
        ids = (ids*self.num_replicas)[:len(self)*self.num_replicas]
        return iter(ids[self.rank::self.num_replicas])

    def set_epoch(self, epoch):
        self.epoch = epoch


def collate_fn(rows):
    return {k: tuple(r[k] for r in rows)
            for k in ('index', 'input_ids', 'labels', 'attention_mask')}


class DataLoader:
    def __init__(self, data, *, sampler, batch_size, collate_fn):
        self.data, self.sampler = data, sampler
        self.batch_size, self.collate_fn = batch_size, collate_fn

    def __iter__(self):
        indices = iter(self.sampler)
        while True:
            rows = [self.data[i] for i in islice(indices, self.batch_size)]
            if not rows:
                return
            yield self.collate_fn(rows)


def get_train_dataloader(data, cfg, rank):
    sampler = DistributedSampler(data, cfg.dp, cfg.placement[rank], cfg.seed)
    if cfg.training and cfg.packed and cfg.reorder:
        from adapter import wrap_sampler
        sampler = wrap_sampler(
            sampler, enabled=cfg.reorder, partition=describe,
            stream=replay, read_cost=read_cost, batch_size=cfg.batch,
            batches_per_update=cfg.gradient_accumulation_steps,
            advance=DistributedSampler.set_epoch,
        )
    return DataLoader(data, sampler=sampler, batch_size=cfg.batch, collate_fn=collate_fn)


def describe(source):
    return source.num_replicas, source.rank, len(source)


def replay(source, slot):
    shard = DistributedSampler(source.dataset, source.num_replicas, slot, source.seed)
    shard.set_epoch(source.epoch)
    return shard


def read_cost(source):
    weights = source.dataset.work_table()
    return lambda unit: sum(weights[key] for key in unit)
