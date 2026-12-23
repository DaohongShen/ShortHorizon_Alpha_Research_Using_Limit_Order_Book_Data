"""Week 5 Part 4: audit existing chronological prediction pipeline; no retraining."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
HORIZONS = (0.1, 0.5, 1, 5, 10, 30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factor-dir', type=Path, default=BASE/'alpha_factor_results')
    p.add_argument('--prediction-dir', type=Path, default=BASE/'short_horizon_prediction_results')
    p.add_argument('--microstructure', type=Path, default=BASE/'market_microstructure_results'/'microstructure_features.csv.gz')
    p.add_argument('--output-dir', type=Path, default=BASE/'validation_protocol_results')
    args = p.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    checks = []
    def check(name, ok, detail=''):
        status = 'NOT VERIFIED' if ok is None else 'PASS' if ok else 'FAIL'
        checks.append(dict(check=name,status=status,detail=detail))
        print(f'{status}: {name} | {detail}')
    def same(a,b,atol=1e-8):
        return np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=1e-7,atol=atol,equal_nan=True)
    def finish():
        pd.DataFrame(checks).to_csv(out/'validation_checks.csv',index=False)
        print(f'Results: {out}')
        return int(any(c['status']=='FAIL' for c in checks))
    f = pd.read_csv(args.factor_dir/'sampled_factors.csv.gz')
    lab = pd.read_csv(args.factor_dir/'forward_returns.csv.gz')
    settings = json.loads((args.prediction_dir/'run_settings.json').read_text())
    t = f.time_seconds.to_numpy(float)
    dt = float(settings['sample_seconds']); hmax = max(HORIZONS)
    aligned = len(t)>0 and np.isfinite(t).all() and np.array_equal(t,lab.time_seconds.to_numpy(float)) and np.all(np.diff(t)>0) and np.allclose(np.diff(t),dt,atol=1e-7,rtol=0)
    check('Aligned chronological clock grid',aligned,f'{len(t):,} samples; dt={dt:g}s')
    if not aligned: return finish()
    cols = [f'return_{h:g}s_bps' for h in HORIZONS]
    valid = np.isfinite(lab[cols].to_numpy(float)).all(axis=1)
    raw = f.drop(columns=['time_seconds','mid_price_usd']).replace([np.inf,-np.inf],np.nan)
    check('Feature whitelist',list(raw.columns)==settings['features'] and len(raw.columns)==11)
    a,b = int(.6*len(t)),int(.8*len(t)); i=np.arange(len(t)); start=max(settings['lookbacks'])-1
    splits = {'train':i[(i>=start)&(t+hmax<t[a]-1e-8)&valid],
              'validation':i[(i>=a)&(t+hmax<t[b]-1e-8)&valid],
              'test':i[(i>=b)&valid]}
    check('Declared split and purge',settings['split_fractions']==[.6,.2,.2] and settings['purge_seconds']==hmax)
    if min(map(len,splits.values()))==0:
        check('Nonempty splits',False); return finish()
    saved=pd.read_csv(args.prediction_dir/'data_split.csv').set_index('split')
    rows=[]
    for s,idx in splits.items():
        row=dict(split=s,n=len(idx),start_seconds=t[idx[0]],end_seconds=t[idx[-1]],latest_label_end_seconds=t[idx[-1]]+hmax)
        rows.append(row)
        check(f'{s} split matches Part 3',same(list(row.values())[1:],saved.loc[s,list(row.keys())[1:]].to_numpy(float)))
    pd.DataFrame(rows).to_csv(out/'split_audit.csv',index=False)
    purge=[]
    for left,right,boundary in [('train','validation',a),('validation','test',b)]:
        eligible=(i>= (start if left=='train' else a))&(i<boundary)&valid
        for h in HORIZONS:
            end=t[splits[left][-1]]+h
            purge.append(dict(left=left,right=right,horizon_s=h,boundary_seconds=t[boundary],latest_label_end_seconds=end,gap_to_boundary_s=t[boundary]-end,removed_by_common_purge=int(eligible.sum()-len(splits[left])),would_cross_without_purge=int((eligible&(t+h>=t[boundary]-1e-8)).sum()),pass_check=bool(end<t[boundary]-1e-8)))
    purge=pd.DataFrame(purge); purge.to_csv(out/'purge_audit.csv',index=False)
    check('No cross-boundary label leakage',purge.pass_check.all())
    train=splits['train']; med=raw.iloc[train].median().fillna(0); filled=raw.iloc[train].fillna(med)
    scaler=StandardScaler().fit(filled.to_numpy())
    pre=pd.read_csv(args.prediction_dir/'preprocessing.csv').set_index('factor').loc[raw.columns]
    rec=pd.DataFrame({'factor':raw.columns,'train_median':med.values,'train_mean_after_imputation':scaler.mean_,'train_scale':scaler.scale_}).set_index('factor')
    audit=[]
    for name in rec.columns:
        for factor in rec.index:
            x,y=rec.loc[factor,name],pre.loc[factor,name]
            audit.append(dict(factor=factor,parameter=name,recomputed=x,saved=y,pass_check=same(x,y)))
    audit=pd.DataFrame(audit); audit.to_csv(out/'preprocessing_audit.csv',index=False)
    check('Training-only preprocessing matches',audit.pass_check.all())
    # Verify saved predictions use precisely the expected held-out timestamps and labels.
    config=pd.read_csv(args.prediction_dir/'model_parameters.csv')
    threshold=float(settings['threshold_bps']); prediction_audit=[]
    for h in HORIZONS:
        pred=pd.read_csv(args.prediction_dir/f'predictions_{h:g}s.csv.gz')
        expected=set(map(tuple,config.loc[np.isclose(config.horizon_s,h),['model','task']].to_numpy()))
        observed=set(map(tuple,pred[['model','task']].drop_duplicates().to_numpy()))
        check(f'{h:g}s model coverage',expected==observed and bool(expected) and np.allclose(pred.horizon_s,h) and set(pred.split)=={'validation','test'})
        for model,task in sorted(expected|observed):
            for split in ('validation','test'):
                g=pred[(pred.model==model)&(pred.task==task)&(pred.split==split)]
                idx=splits[split]; y=lab[f'return_{h:g}s_bps'].to_numpy(float)[idx]
                time_ok=np.array_equal(g.time_seconds.to_numpy(float),t[idx])
                label_ok=same(g.actual_return_bps.to_numpy(float),y)
                if task=='classification':
                    c=np.where(y>threshold,1,np.where(y< -threshold,-1,0))
                    label_ok=label_ok and np.array_equal(g.actual_class.to_numpy(),c)
                    value_ok=g.predicted_class.isin([-1,0,1]).all()
                else: value_ok=np.isfinite(g.predicted_return_bps).all()
                prediction_audit.append(dict(horizon_s=h,model=model,task=task,split=split,n=len(g),timestamps_match=time_ok,labels_match=label_ok,predictions_valid=value_ok))
    pa=pd.DataFrame(prediction_audit); pa.to_csv(out/'prediction_alignment_audit.csv',index=False)
    check('Prediction timestamps and labels',not pa.empty and pa[['timestamps_match','labels_match','predictions_valid']].all().all())
    # Prefix invariance: recompute Part 2 features using only historical Part 1 rows.
    # This verifies Part 2 transformations, not the provenance of Part 1 features.
    if args.microstructure.exists():
        try:
            from alpha_factor_research import construct_factors, asof
        except ImportError:
            check('Part 2 prefix causality',None,'alpha_factor_research.py unavailable')
        else:
            events=pd.read_csv(args.microstructure); et=events.time_seconds.to_numpy(float)
            event_ok=len(et)>0 and np.isfinite(et).all() and np.all(np.diff(et)>=0)
            check('Part 1 event chronology',event_ok)
            if event_ok:
                full=construct_factors(events); ix=np.searchsorted(et,t,side='right')-1
                check('Clock factors match causal as-of sampling',np.all(ix>=0) and same(full.iloc[ix][raw.columns].to_numpy(),raw.to_numpy(),atol=1e-7) and same(events.mid_price_usd.to_numpy()[ix],f.mid_price_usd.to_numpy()))
                prefix=[]
                for cutoff in (t[a],t[b],t[len(t)//4],t[3*len(t)//4]):
                    n=np.searchsorted(et,cutoff,side='right'); short=construct_factors(events.iloc[:n].copy())
                    for col in raw.columns:
                        prefix.append(dict(cutoff_seconds=cutoff,factor=col,n=n,pass_check=same(short[col].to_numpy(),full[col].iloc[:n].to_numpy(),atol=1e-7)))
                prefix=pd.DataFrame(prefix); prefix.to_csv(out/'feature_causality_audit.csv',index=False)
                check('Part 2 prefix causality',prefix.pass_check.all(),'Four historical cutoffs; Part 1 inputs treated as given')
                for h in HORIZONS:
                    y=(asof(et,events.mid_price_usd.to_numpy(float),t+h)/f.mid_price_usd.to_numpy()-1)*1e4
                    check(f'{h:g}s forward label reconstruction',same(y,lab[f'return_{h:g}s_bps'].to_numpy(),atol=1e-7))
    else: check('Part 2 prefix causality and label reconstruction',None,'Part 1 output unavailable')
    check('Part 1 raw-event feature causality',None,'Requires independent raw-event replay; not established by Part 2 prefix tests')
    check('Actual model fitting and hyperparameter provenance',None,'Saved outputs cannot independently prove training-only fitting; Part 3 source implements chronological selection')
    # Quantify within-split overlap without changing test sets or selecting models.
    overlap=[]
    for s,idx in splits.items():
        times=t[idx]
        for h in HORIZONS:
            count=0; last=-np.inf
            for v in times:
                if v>=last-1e-8: count+=1; last=v+h
            overlap.append(dict(split=s,horizon_s=h,n=len(times),adjacent_overlap_fraction=float(np.mean(np.diff(times)<h-1e-8)) if len(times)>1 else 0,nonoverlapping_label_count=count))
    pd.DataFrame(overlap).to_csv(out/'label_overlap.csv',index=False)
    print('Nonoverlapping label counts are not independent effective sample sizes.')
    return finish()

if __name__=='__main__':
    raise SystemExit(main())
