"""Week 5 Part 5: fixed-signal alpha decay and held-out regime analysis.
Run beside Parts 1–4. No model fitting, no test-set threshold selection.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
HORIZONS = (0.1, 0.5, 1, 5, 10, 30)


def metrics(x, y):
    d = pd.DataFrame({'x': x, 'y': y}).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    ok = n >= 3 and d.x.nunique() > 1 and d.y.nunique() > 1
    return dict(n=n, pearson_ic=d.x.corr(d.y) if ok else np.nan,
                spearman_ic=d.x.rank().corr(d.y.rank()) if ok else np.nan)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factor-dir', type=Path, default=BASE/'alpha_factor_results')
    p.add_argument('--prediction-dir', type=Path, default=BASE/'short_horizon_prediction_results')
    p.add_argument('--validation-dir', type=Path, default=BASE/'validation_protocol_results')
    p.add_argument('--microstructure', type=Path, default=BASE/'market_microstructure_results'/'microstructure_features.csv.gz')
    p.add_argument('--output-dir', type=Path, default=BASE/'alpha_decay_regime_results')
    p.add_argument('--tick-size', type=float, default=.01)
    p.add_argument('--trade-window-s', type=float, default=1.)
    p.add_argument('--direction-window-s', type=float, default=10.)
    args = p.parse_args()
    if min(args.tick_size,args.trade_window_s,args.direction_window_s)<=0: p.error('Positive settings required')
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(args.factor_dir/'sampled_factors.csv.gz')
    lab=pd.read_csv(args.factor_dir/'forward_returns.csv.gz')
    ev=pd.read_csv(args.microstructure)
    split=pd.read_csv(args.validation_dir/'split_audit.csv').set_index('split')
    audit=pd.read_csv(args.validation_dir/'prediction_alignment_audit.csv')
    for c in ['timestamps_match','labels_match','predictions_valid']:
        if audit.empty or not audit[c].astype(str).str.lower().eq('true').all():
            raise ValueError('Part 4 prediction audit failed: '+c)
    purge=pd.read_csv(args.validation_dir/'purge_audit.csv')
    if purge.empty or not purge.pass_check.astype(str).str.lower().eq('true').all():
        raise ValueError('Part 4 purge audit failed')
    t=f.time_seconds.to_numpy(float); et=ev.time_seconds.to_numpy(float)
    if not np.array_equal(t,lab.time_seconds.to_numpy(float)) or not np.all(np.diff(t)>0) or not np.all(np.diff(et)>=0):
        raise ValueError('Invalid chronology or label alignment')
    ix=np.searchsorted(et,t,side='right')-1
    if np.any(ix<0) or np.any(t>et[-1]): raise ValueError('Clock grid outside event session')
    if not np.allclose(ev.mid_price_usd.to_numpy()[ix],f.mid_price_usd): raise ValueError('Mid-price alignment failed')
    d=f[['time_seconds','top_book_imbalance']].copy()
    for c in ['spread_usd','realised_volatility_bps','total_depth_shares']:
        d[c]=ev[c].to_numpy()[ix]
    # Actual execution messages in (t-window,t], not order arrivals.
    cs=np.r_[0,np.cumsum(ev.event_type.isin([4,5]).to_numpy(dtype=int))]
    right=np.searchsorted(et,t,side='right'); left=np.searchsorted(et,t-args.trade_window_s,side='right')
    d['trade_intensity']=(cs[right]-cs[left])/args.trade_window_s
    d.loc[t-args.trade_window_s<et[0],'trade_intensity']=np.nan
    past=np.searchsorted(et,t-args.direction_window_s,side='right')-1
    m=ev.mid_price_usd.to_numpy(float)
    d['recent_return_bps']=np.where(past>=0,(m[ix]/m[np.maximum(past,0)]-1)*1e4,np.nan)
    train=(t>=split.loc['train','start_seconds']-1e-8)&(t<=split.loc['train','end_seconds']+1e-8)
    test=(t>=split.loc['test','start_seconds']-1e-8)&(t<=split.loc['test','end_seconds']+1e-8)
    if train.sum()!=split.loc['train','n'] or test.sum()!=split.loc['test','n']: raise ValueError('Split count mismatch')
    thresholds=[]
    regimes={}
    hours=np.floor(t/3600).astype(int)
    regimes['time_of_day']=pd.Series([f'{h:02d}:00–{h+1:02d}:00' for h in hours])
    ticks=d.spread_usd/args.tick_size
    if not np.allclose(ticks,np.round(ticks),atol=1e-5,rtol=0) or (ticks<=0).any(): raise ValueError('Check --tick-size against actual quote increments')
    regimes['spread']=pd.Series(np.where(np.isclose(ticks,1),'One tick','Multiple ticks'))
    thresholds.append(dict(regime='spread',variable='spread_usd',threshold=args.tick_size,rule='one tick versus multiple'))
    for name,col in [('volatility','realised_volatility_bps'),('liquidity','total_depth_shares')]:
        v=d[col]; cut=v[train].median()
        regimes[name]=pd.Series(np.where(v.notna(),np.where(v<=cut,'Low','High'),None))
        thresholds.append(dict(regime=name,variable=col,threshold=cut,rule='training median; ties low'))
    v=d.trade_intensity; positive=v[train & (v>0)]; cut=positive.median()
    regimes['trade_intensity']=pd.Series(np.where(v.isna(),None,np.where(v==0,'No trades',np.where(v<=cut,'Low','High') if np.isfinite(cut) else 'Positive (uncalibrated)')))
    thresholds.append(dict(regime='trade_intensity',variable='trades_per_second',threshold=cut,rule='training positive median; zero separate'))
    v=d.recent_return_bps
    regimes['market_direction']=pd.Series(np.where(v.isna(),None,np.where(v>1e-9,'Up',np.where(v< -1e-9,'Down','Flat'))))
    thresholds.append(dict(regime='market_direction',variable='recent_return_bps',threshold=0,rule=f'trailing {args.direction_window_s:g}s return sign'))
    pd.DataFrame(thresholds).to_csv(out/'regime_thresholds.csv',index=False)
    # Restrict all analyses to common held-out timestamps and labels.
    labels=lab.loc[test].reset_index(drop=True); state=d.loc[test].reset_index(drop=True)
    groups={k:v.loc[test].reset_index(drop=True) for k,v in regimes.items()}
    signals=[]
    for h in HORIZONS:
        pred=pd.read_csv(args.prediction_dir/f'predictions_{h:g}s.csv.gz')
        pred=pred[pred.split.eq('test')]
        for (model,task),g in pred.groupby(['model','task']):
            if not np.array_equal(g.time_seconds.to_numpy(float),labels.time_seconds.to_numpy(float)) or not np.allclose(g.actual_return_bps,labels[f'return_{h:g}s_bps']):
                raise ValueError(f'Prediction alignment failed: {model} {task} {h}')
            col='predicted_class' if task=='classification' else 'predicted_return_bps'
            signals.append((model,task,h,g[col].to_numpy(float)))
    decay=[]; rows=[]
    # Raw imbalance is the brief's explicit example; model scores are unchanged.
    signals.append(('Top-of-book imbalance','factor',None,state.top_book_imbalance.to_numpy(float)))
    for model,task,source_h,x in signals:
        for h in HORIZONS:
            y=labels[f'return_{h:g}s_bps'].to_numpy(float)
            decay.append(dict(model=model,task=task,signal_horizon_s=source_h,evaluation_horizon_s=h,**metrics(x,y)))
            # Regime comparisons use the original forecast horizon; raw factor uses every horizon.
            if source_h is not None and h!=source_h: continue
            for name,group in groups.items():
                for level in sorted(group.dropna().unique()):
                    mask=group.eq(level).to_numpy()
                    rows.append(dict(model=model,task=task,horizon_s=h,regime=name,level=level,**metrics(x[mask],y[mask])))
    decay=pd.DataFrame(decay); result=pd.DataFrame(rows)
    decay.to_csv(out/'alpha_decay.csv',index=False)
    result.to_csv(out/'regime_comparison.csv',index=False)
    for name in groups:
        result[result.regime.eq(name)].to_csv(out/f'{name}_regime.csv',index=False)
    # One plot per source horizon avoids confusing separately trained models with decay.
    for h in HORIZONS:
        fig,ax=plt.subplots(figsize=(10,6))
        sub=decay[decay.signal_horizon_s.eq(h)|decay.task.eq('factor')]
        for (model,task),g in sub.groupby(['model','task']):
            ax.plot(g.evaluation_horizon_s,g.pearson_ic,marker='o',label=f'{model} ({task})')
        ax.set(xscale='log',xlabel='Evaluation horizon (s)',ylabel='Pearson IC',title=f'Fixed signals: {h:g}s forecast horizon (test)')
        ax.set_xticks(HORIZONS,labels=[str(v) for v in HORIZONS]); ax.axhline(0,color='black',lw=.7); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/f'alpha_decay_{h:g}s.png',dpi=150); plt.close(fig)
    for name in groups:
        sub=result[(result.regime==name)&(result.horizon_s==1)].copy()
        sub['signal']=sub.model+' ('+sub.task+')'
        if sub.empty: continue
        table=sub.pivot(index='signal',columns='level',values='pearson_ic')
        ax=table.plot.bar(figsize=(12,6)); ax.set(ylabel='Pearson IC',title=f'{name}: 1s forecast (test)'); ax.axhline(0,color='black',lw=.7)
        ax.figure.tight_layout(); ax.figure.savefig(out/f'{name}_regime.png',dpi=150); plt.close(ax.figure)
    print(f'Train samples: {train.sum():,}; test samples: {test.sum():,}; fixed signals: {len(signals)}')
    print(pd.DataFrame(thresholds).to_string(index=False))
    print('Time-of-day coverage (test only):',groups['time_of_day'].value_counts().sort_index().to_dict())
    print('Overlapping labels: IC is descriptive; counts are not independent observations.')
    print('Results:',out)

if __name__=='__main__':
    main()
