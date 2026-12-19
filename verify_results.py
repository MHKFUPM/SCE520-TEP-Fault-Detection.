"""Independently verify recorded metrics against the exported time-series alarms."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
rdir=ROOT/'results'
c=json.loads((rdir/'config.json').read_text())
m=pd.read_csv(rdir/'run_metrics.csv')
assert len(m)==63 and (m.groupby('idv').size()==3).all()
assert len(set(m.seed))==63
assert set(m.seed).isdisjoint(c['normal_training_seeds']+c['normal_calibration_seeds'])
total=dict(normal_samples=0,false_alarms=0,fault_samples=0,fault_alarms=0,detected=0,missed=0,shutdown=0)
for r in m.itertuples():
    file=rdir/'data'/f'IDV{r.idv:02d}_seed{r.seed}'
    raw=pd.read_csv(file.with_suffix('.csv'))
    d=pd.read_csv(str(file)+'_scores.csv')
    assert raw.shape[1]==53 and np.isfinite(raw.to_numpy()).all()
    assert len(d)==len(raw)-2==r.observed_samples
    assert np.allclose(np.diff(raw.time_h),.05,atol=1e-8)
    assert np.allclose(d.time_h,raw.time_h.iloc[2:],atol=1e-8)
    flags=(d.T2>c['t2_limit'])|(d.SPE>c['spe_limit'])
    # Independent vectorized reconstruction of persistence (causal trailing window).
    confirmed=(flags.rolling(3,min_periods=3).sum()==3).to_numpy(bool)
    assert np.array_equal(confirmed,d.confirmed_alarm.to_numpy(bool))
    pre=(d.time_h<=2+1e-8).to_numpy() if r.idv else np.ones(len(d),bool)
    post=~pre
    actual=dict(normal_samples=int(pre.sum()),false_alarms=int((pre&confirmed).sum()),
                fault_samples=int(post.sum()),fault_alarms=int((post&confirmed).sum()))
    for k,val in actual.items():
        assert val==getattr(r,k),(r.idv,r.seed,k)
        total[k]+=val
    if r.idv:
        if post.any():
            h=np.flatnonzero(post&confirmed)
            assert int(len(h)>0)==r.detected
            if len(h):
                assert abs((d.time_h.iloc[h[0]]-2)*60-r.delay_min)<1e-7
                total['detected']+=1
            else:total['missed']+=1
        total['shutdown']+=int(r.shutdown)

summary=pd.read_csv(rdir/'fault_summary.csv')
for a in summary.itertuples():
    group=m[m.idv==a.idv]
    assert a.normal_samples==group.normal_samples.sum()
    assert a.false_alarms==group.false_alarms.sum()
    assert a.fault_samples==group.fault_samples.sum()
    assert a.fault_alarms==group.fault_alarms.sum()

total['sample_FDR_percent']=100*total['fault_alarms']/total['fault_samples']
total['pooled_FAR_percent']=100*total['false_alarms']/total['normal_samples']
total['run_detection_percent']=100*total['detected']/(total['detected']+total['missed'])
total['mean_delay_min_detected']=float(m.delay_min.mean())
total['validation']='PASS: all 63 test CSVs, sample times, independent seeds, persistence alarms, per-run counts and per-fault aggregates independently verified'
(rdir/'verified_totals.json').write_text(json.dumps(total,indent=2))
print(json.dumps(total,indent=2))
