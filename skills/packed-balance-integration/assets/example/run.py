"""Synthetic data path check, launched by scripts/demo.py"""
import collections
from fractions import Fraction
import json
from itertools import islice
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent/'framework'))
import sft

assert sft.TrainConfig().reorder is False
# Independently rebuild the unwrapped baseline from the original sampler.
native = sft.Cache()
cfg = sft.TrainConfig()
for rank in range(len(cfg.placement)):
    base = sft.DistributedSampler(native,cfg.dp,cfg.placement[rank],cfg.seed)
    loader = sft.DataLoader(native,sampler=base,batch_size=cfg.batch,collate_fn=sft.collate_fn)
    off = sft.get_train_dataloader(native,cfg,rank)
    assert list(loader)==list(off) and native.scans==0
for override in (dict(packed=False),dict(training=False),dict(dp=1,placement=(0,0))):
    data=sft.Cache()
    l=sft.get_train_dataloader(data,sft.TrainConfig(reorder=True,**override),0)
    assert type(l.sampler) is sft.DistributedSampler and data.scans==0

def read(setting):
    cfg=sft.TrainConfig(reorder=setting)
    data=sft.Cache()
    loaders=[sft.get_train_dataloader(data,cfg,r) for r in range(len(cfg.placement))]
    epochs=[]
    for epoch in (0,1):
        ranks=[]
        for loader in loaders:
            loader.sampler.set_epoch(epoch)
            rows=list(loader)
            loader.sampler.set_epoch(epoch)
            assert list(islice(loader,cfg.gradient_accumulation_steps,None))==rows[cfg.gradient_accumulation_steps:]
            for batch in rows:
                for pos,idx in enumerate(batch['index']):
                    assert all(batch[k][pos]==data[idx][k] for k in batch)
            ranks.append(rows)
        groups = [ranks[cfg.placement.index(k)] for k in range(cfg.dp)]
        assert all(results == groups[k] for results, k in zip(ranks, cfg.placement))
        idx=[i for group in groups for b in group for i in b['index']]
        assert len(idx)==28 and len(set(idx))==27
        epochs.append(list(zip(*groups)))
    assert epochs[0]!=epochs[1]
    assert data.scans==(len(loaders) if cfg.reorder else 0)
    return epochs,data.scans

def scalar_update(weight,waves):
    # Control for numerical effects of regrouping on an exact, symmetric toy loss.
    # Use a single denominator over all non-ignored labels in the update.
    n=xx=xy=yy=0
    for wave in waves:
        for batch in wave:
            for xs,ys in zip(batch['input_ids'],batch['labels']):
                for x,y in zip(xs,ys):
                    if y!=-100:
                        n+=1; xx+=x*x; xy+=x*y; yy+=y*y
    loss=(weight**2*xx-2*weight*xy+yy)/n
    grad=2*(weight*xx-xy)/n
    return weight-grad/1024,loss,grad

def units(waves):
    return collections.Counter(b['index'] for w in waves for b in w)

def timing_proxy(waves):
    costs=[[sum(scores[i] for i in b['index']) for b in w] for w in waves]
    return dict(dp_costs=costs, sum_wave_max=sum(map(max,costs)),
                sum_wave_gap=sum(max(c)-min(c) for c in costs))

scores=[row['work'] for row in sft.pack_examples()]
before,n0=read(False)
after,n1=read(True)
ga=sft.TrainConfig().gradient_accumulation_steps
results=[]
weight=Fraction(1,8)
for ep,(old,new) in enumerate(zip(before,after)):
    assert len(old)==len(new)==7
    assert old[-1]==new[-1]
    for offset in range(0,7,ga):
        a,b=old[offset:offset+ga],new[offset:offset+ga]
        assert units(a)==units(b)
        aa,bb=scalar_update(weight,a),scalar_update(weight,b)
        assert aa==bb
        weight=aa[0]
    results.append(dict(epoch=ep,off=timing_proxy(old),on=timing_proxy(new)))
out=dict(context="Synthetic local pipeline. Injected scores are estimates, not measured runtime.",
         config=dict(dp=2,sp=2,ga=3,batch=2,packs=27,with_repeats=28,seed=1234,epochs=2),
         results=results, scans=dict(off=n0,on=n1),
         checks=dict(unchanged_when_disabled=True,sp_consistency=True,epoch_replay=True,
                     unchanged_partial_tails=2,full_update_multisets=4,full_and_partial_scalar_updates=6,
                     max_abs_scalar_loss_grad_weight_diff=0, unpacked_eval_single_partition_bypasses=True))
for metric in ('sum_wave_max','sum_wave_gap'):
    x,y=[sum(v[k][metric] for v in results) for k in ('off','on')]
    out[metric]=dict(off=x,on=y,reduction_pct=round(100*(1-y/x),2))
Path("result.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
