"""Reproducible SCE520 Activity 1 using course TEP. Python 3.12+ recommended.
Inputs: normal_datasets.npz (provided from Colab, training seed 1000..1004,
calibration 2000..2003), or --generate-normal to recreate both groups.
Independent test seeds: 3000 + IDV*10 + repetition.
Run with TEP 2.5.0 installed from the course repository.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tep import TEPSimulator, ControlMode
from tep.constants import DISTURBANCE_NAMES

DURATION=12.0
ONSET=2.0
SAMPLE=180
LAG=2
NAMES=[f'XMEAS_{i:02d}' for i in range(1,42)]+[f'XMV_{i:02d}' for i in range(1,12)]

def dynamic(x):
    x=np.asarray(x,dtype=float)
    if len(x)<=LAG:return np.empty((0,156))
    return np.concatenate([x[LAG-k:len(x)-k] for k in range(LAG+1)],axis=1)

def simulate(fault,seed):
    sim=TEPSimulator(random_seed=int(seed),control_mode=ControlMode.CLOSED_LOOP,backend='python')
    sim.initialize()
    r=sim.simulate(duration_hours=DURATION,dt_hours=1/3600,record_interval=SAMPLE,
                   disturbances={fault:(ONSET,1)} if fault else None)
    x=np.column_stack([r.measurements,r.manipulated_vars[:,:11]])
    t=np.asarray(r.time,float)
    good=np.isfinite(x).all(axis=1)&np.isfinite(t)
    bad=np.flatnonzero(~good)
    n=int(bad[0]) if len(bad) else len(t)
    return dict(seed=seed,idv=fault,t=t[:n],x=x[:n],shutdown=bool(r.shutdown),
                shutdown_time_h=r.shutdown_time,nonfinite_removed=int(len(t)-n))

class Detector:
    def fit(self,train,cal):
        a=np.vstack([dynamic(x) for x in train])
        self.keep=a.std(axis=0)>1e-10
        self.scaler=StandardScaler().fit(a[:,self.keep])
        z=self.scaler.transform(a[:,self.keep])
        self.pca=PCA(n_components=.95,svd_solver='full').fit(z)
        self.cal_scores=[self.scores(x) for x in cal]
        self.tlim=max(float(np.quantile(np.concatenate([s[0] for s in self.cal_scores]),.995)),1e-12)
        self.qlim=max(float(np.quantile(np.concatenate([s[1] for s in self.cal_scores]),.995)),1e-12)
        return self
    def scores(self,x):
        a=dynamic(x)
        if len(a)==0:return np.empty(0),np.empty(0)
        z=self.scaler.transform(a[:,self.keep])
        p=self.pca.transform(z)
        t2=np.sum(p**2/np.maximum(self.pca.explained_variance_,1e-12),axis=1)
        q=np.sum((z-self.pca.inverse_transform(p))**2,axis=1)
        return t2,q
    def alarm(self,t2,q):
        raw=(t2>self.tlim)|(q>self.qlim)
        a=np.zeros(len(raw),bool); consecutive=0
        for i,r in enumerate(raw):
            consecutive=consecutive+1 if r else 0
            a[i]=consecutive>=3
        return a

def ratio(a,b):return 100*a/b if b else np.nan

def metrics(r,det):
    t=r['t'][LAG:]; t2,q=det.scores(r['x']); alarm=det.alarm(t2,q)
    # At nominal onset the sample can be recorded before disturbance activation.
    # 2.00 h is treated as pre-fault; first post-fault sample is 2.05 h.
    pre=np.ones(len(t),bool) if r['idv']==0 else t<=ONSET+1e-8
    post=~pre
    hit=np.flatnonzero(post&alarm)
    m=dict(idv=r['idv'],seed=r['seed'],shutdown=r['shutdown'],shutdown_time_h=r['shutdown_time_h'],
           observed_samples=len(t),raw_samples=len(r['t']),nonfinite_removed=r['nonfinite_removed'],
           last_recorded_h=float(r['t'][-1]) if len(r['t']) else np.nan,
           normal_samples=int(pre.sum()),fault_samples=int(post.sum()),false_alarms=int((pre&alarm).sum()),
           fault_alarms=int((post&alarm).sum()),detected=int(len(hit)>0) if post.any() else np.nan,
           delay_min=float((t[hit[0]]-ONSET)*60) if len(hit) else np.nan)
    return m,t,t2,q,alarm

def save_run(root,r,det):
    tag=f"IDV{r['idv']:02d}_seed{r['seed']}"
    d=pd.DataFrame(r['x'],columns=NAMES);d.insert(0,'time_h',r['t']);d.to_csv(root/'data'/f'{tag}.csv',index=False)
    m,t,t2,q,alarm=metrics(r,det)
    pd.DataFrame(dict(time_h=t,T2=t2,SPE=q,confirmed_alarm=alarm.astype(int))).to_csv(root/'data'/f'{tag}_scores.csv',index=False)
    if r['seed']%10==0:
        fig,ax=plt.subplots(2,1,figsize=(9,5),sharex=True)
        for a,y,limit,label in [(ax[0],t2,det.tlim,'T² / limit'),(ax[1],q,det.qlim,'SPE / limit')]:
            if len(t):
                a.plot(t,y/limit,lw=1.1,color='#225c9b')
                a.scatter(t[alarm],(y/limit)[alarm],s=9,color='#d17a00',label='Confirmed alarm')
            a.axhline(1,color='#b91c1c',ls='--',label='Control limit')
            if r['idv']:a.axvline(ONSET,color='#111827',ls=':',label='Fault onset')
            a.set_ylabel(label);a.set_yscale('symlog',linthresh=1);a.grid(alpha=.2)
            a.legend(loc='upper left',fontsize=7)
        ax[-1].set_xlabel('Simulation time (h)');fig.suptitle(f'IDV {r["idv"]:02d} — seed {r["seed"]}')
        fig.tight_layout();fig.savefig(root/'plots'/f'IDV{r["idv"]:02d}.png',dpi=160);plt.close(fig)
    return m

def summary(df):
    result=[]
    for f,g in df.groupby('idv'):
        assessed=g.detected.notna().sum()
        result.append(dict(idv=f,description='Normal operation' if f==0 else DISTURBANCE_NAMES[f-1],
                runs=len(g),assessed_runs=int(assessed),shutdown_runs=int(g.shutdown.sum()),
                detected_runs=int(g.detected.fillna(0).sum()),missed_runs=int((g.detected==0).sum()),
                unassessed_runs=int(len(g)-assessed) if f else 0,
                normal_samples=int(g.normal_samples.sum()),false_alarms=int(g.false_alarms.sum()),
                fault_samples=int(g.fault_samples.sum()),fault_alarms=int(g.fault_alarms.sum()),
                sample_FDR_percent=ratio(g.fault_alarms.sum(),g.fault_samples.sum()),
                FAR_percent=ratio(g.false_alarms.sum(),g.normal_samples.sum()),
                run_detection_percent=ratio(g.detected.fillna(0).sum(),assessed),
                mean_delay_min_detected=g.delay_min.mean(),median_delay_min_detected=g.delay_min.median()))
    return pd.DataFrame(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--normal-file',default='normal_datasets.npz');p.add_argument('--generate-normal',action='store_true')
    p.add_argument('--output',default='results');p.add_argument('--workers',type=int,default=6)
    args=p.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    for sub in ['data','plots','raw_cache']:(root/sub).mkdir(exist_ok=True)
    if args.generate_normal:
        train=np.array([simulate(0,i)['x'] for i in range(1000,1005)])
        cal=np.array([simulate(0,i)['x'] for i in range(2000,2004)])
        np.savez_compressed(args.normal_file,training=train,calibration=cal)
    provided=np.load(args.normal_file);train=provided['training'];cal=provided['calibration']
    assert train.shape==(5,241,52) and cal.shape==(4,241,52)
    assert np.isfinite(train).all() and np.isfinite(cal).all()
    det=Detector().fit(train,cal)
    config=dict(backend='python',duration_h=DURATION,onset_h=ONSET,sample_interval_s=SAMPLE,normal_training_seeds=list(range(1000,1005)),
                normal_calibration_seeds=list(range(2000,2004)),test_repetitions=3,initial_features=156,
                nonconstant_features=int(det.keep.sum()),components=int(det.pca.n_components_),
                variance_percent=float(det.pca.explained_variance_ratio_.sum()*100),
                t2_limit=det.tlim,spe_limit=det.qlim,percentile=99.5,persistence=3,lag_order=LAG,
                onset_boundary='Nominal sample at 2.00 h is pre-fault; first post-fault sample 2.05 h.')
    (root/'config.json').write_text(json.dumps(config,indent=2));print('CONFIG',config,flush=True)
    for label,arr,start in [('train',train,1000),('calibration',cal,2000)]:
        for j,x in enumerate(arr):
            d=pd.DataFrame(x,columns=NAMES);d.insert(0,'time_h',np.arange(len(x))*.05);d.to_csv(root/'data'/f'{label}_seed{start+j}.csv',index=False)
    jobs=[(f,3000+10*f+j) for f in range(21) for j in range(3)]
    # Archive all real test data as soon as each run completes.
    def update(rows):
        df=pd.DataFrame(rows).sort_values(['idv','seed']);df.to_csv(root/'run_metrics.csv',index=False)
        summary(df).to_csv(root/'fault_summary.csv',index=False)
    rows=[];pending=[]
    for f,s in jobs:
        path=root/'raw_cache'/f'IDV{f:02d}_seed{s}.npz'
        if path.exists():
            a=np.load(path);r=dict(idv=f,seed=s,t=a['t'],x=a['x'],shutdown=bool(a['shutdown']),shutdown_time_h=float(a['shutdown_time_h']),nonfinite_removed=int(a['nonfinite_removed']))
            rows.append(save_run(root,r,det))
        else:pending.append((f,s))
    if rows:update(rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(simulate,f,s):(f,s) for f,s in pending}
        for fut in as_completed(futures):
            f,s=futures[fut];r=fut.result()
            path=root/'raw_cache'/f'IDV{f:02d}_seed{s}.npz'
            np.savez_compressed(path,t=r['t'],x=r['x'],shutdown=r['shutdown'],shutdown_time_h=np.nan if r['shutdown_time_h'] is None else r['shutdown_time_h'],nonfinite_removed=r['nonfinite_removed'])
            rows.append(save_run(root,r,det));update(rows)
            print(f'COMPLETED {len(rows)}/{len(jobs)} IDV{f:02d} seed={s} samples={len(r["t"])} shutdown={r["shutdown"]}',flush=True)
    df=pd.DataFrame(rows);assert len(df)==63
    sm=summary(df);sm.to_csv(root/'fault_summary.csv',index=False)
    v=sm[sm.idv>0]
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True,gridspec_kw={'height_ratios':[1,1]})
    ax[0].bar(v.idv,v.sample_FDR_percent,color='#2666a5',label='Sample FDR')
    ax[0].plot(v.idv,v.run_detection_percent,'o',color='#d97706',label='Run detection rate')
    ax[0].set_ylim(0,108);ax[0].set_ylabel('Detection (%)');ax[0].legend(loc='lower right');ax[0].grid(axis='y',alpha=.2)
    ax[1].bar(v.idv,v.mean_delay_min_detected,color='#157c69');ax[1].set_ylabel('Mean delay (min)\nDetected runs only')
    ax[1].set_xticks(range(1,21));ax[1].set_xlabel('Fault (IDV)');ax[1].grid(axis='y',alpha=.2)
    for r in v.itertuples():
        if r.detected_runs==0:ax[1].text(r.idv,0,'Miss',rotation=90,fontsize=8,color='#b91c1c',ha='center',va='bottom')
    fig.tight_layout();fig.savefig(root/'plots'/'all_faults.png',dpi=190);plt.close(fig)
    # Normal calibration diagnostics/thresholds across independent runs.
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for a,j,lim,label in [(ax[0],0,det.tlim,'T²'),(ax[1],1,det.qlim,'SPE')]:
        vals=np.concatenate([s[j] for s in det.cal_scores]);a.hist(vals,bins=32,color='#4978a5',alpha=.8)
        a.axvline(lim,c='#b91c1c',ls='--',label='99.5th percentile');a.set_xlabel(label);a.set_ylabel('Samples');a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'plots'/'calibration_limits.png',dpi=180);plt.close(fig)
    print(sm.to_string(index=False),flush=True)

if __name__=='__main__':main()
