"""Week 5 Part 2: Alpha Factor Research. Single-session LOBSTER data.
Reads Part 1 output; no raw-data reload. All factors are causal.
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


def asof(t, values, query):
    """Last observed state at or before query; no interpolation."""
    idx = np.searchsorted(t, query, side='right') - 1
    out = np.full(len(query), np.nan)
    good = (idx >= 0) & (query <= t[-1])
    out[good] = values[idx[good]]
    return out


def corr(x, y, rank=False):
    a = pd.DataFrame({'x': x, 'y': y}).dropna()
    if len(a) < 3 or a.x.nunique() < 2 or a.y.nunique() < 2:
        return np.nan
    if rank:
        a = a.rank()
    return a.x.corr(a.y)


def construct_factors(df):
    t = df.time_seconds.to_numpy(float)
    m = df.mid_price_usd.to_numpy(float)
    s = df.relative_spread_bps.to_numpy(float)
    flow = df.trade_flow_imbalance.to_numpy(float)
    f = df[['top_book_imbalance', 'depth_imbalance', 'microprice_minus_mid_usd',
            'trade_flow_imbalance', 'realised_volatility_bps']].copy()
    f['short_term_momentum'] = (m / asof(t, m, t-1) - 1)*1e4
    # Clock-time weighted mean of the piecewise constant mid-price over 10 s.
    area = np.r_[0., np.cumsum(m[:-1]*np.diff(t))]
    q = t-10
    j = np.searchsorted(t, q, side='right')-1
    valid = j >= 0
    avg = np.full(len(t), np.nan)
    avg[valid] = (area[valid]-area[j[valid]]-m[j[valid]]*(q[valid]-t[j[valid]]))/10
    f['short_term_mean_reversion'] = (avg/m-1)*1e4
    f['spread_change'] = s-asof(t,s,t-1)
    f['order_flow_acceleration'] = flow-asof(t,flow,t-1)
    f['imbalance_x_spread'] = f.top_book_imbalance*s
    f['imbalance_x_volatility'] = f.top_book_imbalance*f.realised_volatility_bps
    return f.replace([np.inf,-np.inf], np.nan)


def quantile_edges(x):
    # Never split identical values into artificial distinct groups.
    edges = np.unique(np.quantile(x.dropna(), np.linspace(0,1,6))) if x.notna().any() else np.array([])
    if len(edges)<2:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def factor_groups(name, v, cut):
    """TFI uses fixed economic groups; other factors use calibration quantiles."""
    if name == 'trade_flow_imbalance':
        bins = pd.Series(np.nan, index=v.index)
        # Tolerate floating point roundoff at the three exact boundaries.
        a = v.to_numpy(float)
        valid = np.isfinite(a)
        if np.any(valid & (np.abs(a) > 1 + 1e-10)):
            raise ValueError('Trade flow imbalance outside [-1, 1]')
        for b, mask in enumerate([np.isclose(a, -1, atol=1e-10, rtol=0),
                                  (a > -1) & (a < 0),
                                  np.isclose(a, 0, atol=1e-10, rtol=0),
                                  (a > 0) & (a < 1),
                                  np.isclose(a, 1, atol=1e-10, rtol=0)]):
            bins.loc[valid & mask] = b
        # Exact endpoints take precedence over interior intervals.
        bins.loc[valid & np.isclose(a, -1, atol=1e-10, rtol=0)] = 0
        bins.loc[valid & np.isclose(a, 0, atol=1e-10, rtol=0)] = 2
        return bins, 5, 'fixed_economic_groups'
    edges = quantile_edges(v.iloc[:cut])
    if edges is None:
        return pd.Series(np.nan, index=v.index), 0, 'calibration_quantiles'
    return pd.cut(v, edges, labels=False, include_lowest=True), len(edges)-1, 'calibration_quantiles'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=BASE/'market_microstructure_results'/'microstructure_features.csv.gz')
    p.add_argument('--output-dir', type=Path, default=BASE/'alpha_factor_results')
    p.add_argument('--sample-ms', type=int, default=100)
    args=p.parse_args()
    if args.sample_ms<=0: p.error('--sample-ms must be positive')
    out=args.output_dir; out.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(args.input)
    t=df.time_seconds.to_numpy(float); m=df.mid_price_usd.to_numpy(float)
    if len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<0) or not np.isfinite(m).all() or np.any(m<=0):
        raise ValueError('Expected one chronological session with positive finite mid-prices')
    f=construct_factors(df)
    # Save causal event-level factors for subsequent modelling, separately from labels.
    pd.concat([df[['time_seconds','mid_price_usd']],f],axis=1).to_csv(out/'alpha_factors.csv.gz',index=False)
    # Regular clock grid prevents active periods receiving disproportionate event weight.
    dt=args.sample_ms/1000
    grid=np.arange(np.ceil(t[0]/dt)*dt,t[-1],dt)
    idx=np.searchsorted(t,grid,side='right')-1
    x=f.iloc[idx].reset_index(drop=True)
    mid=m[idx]
    labels=pd.DataFrame({f'return_{h:g}s_bps':(asof(t,m,grid+h)/mid-1)*1e4 for h in HORIZONS})
    pd.concat([pd.DataFrame({'time_seconds':grid,'mid_price_usd':mid}),x],axis=1).to_csv(out/'sampled_factors.csv.gz',index=False)
    pd.concat([pd.DataFrame({'time_seconds':grid}),labels],axis=1).to_csv(out/'forward_returns.csv.gz',index=False)
    x.describe(percentiles=[.05,.25,.5,.75,.95]).T.to_csv(out/'factor_distribution.csv')
    # First 60% calibrates quantile thresholds, remaining 40% is descriptive evaluation.
    # Purge labels crossing the calibration/evaluation boundary; no outcome-based tuning.
    cut=int(.6*len(grid)); boundary=grid[cut]
    block=np.floor((grid-grid[0])/1800).astype(int)
    ic=[]; quant=[]; stability=[]; auto=[]; turnover=[]
    for name in x:
        v=x[name]
        bins, nbin, grouping = factor_groups(name, v, cut)
        # Fixed thresholds, hypothetical -1/0/+1 positions, not executed trades.
        pos=pd.Series(np.nan,index=v.index)
        if nbin>=2:
            pos.loc[bins.notna()]=0
            pos.loc[bins==0]=-1; pos.loc[bins==nbin-1]=1
        ev=pos.iloc[cut:]
        # Explicit rule: no available TFI signal means flat, not a carried position.
        if name == 'trade_flow_imbalance':
            ev = ev.fillna(0)
        delta=ev.diff().abs(); valid_delta=delta.dropna()
        turnover.append(dict(factor=name,grouping=grouping,missing_signal_policy='flat' if name=='trade_flow_imbalance' else 'exclude_adjacent_transitions',bins=nbin,valid_transitions=len(valid_delta),
            position_change_fraction=(valid_delta>0).mean(),units_per_transition=valid_delta.mean(),
            units_per_hour=valid_delta.mean()*3600/dt))
        for h in HORIZONS:
            y=labels[f'return_{h:g}s_bps']
            lag=asof(grid,v.to_numpy(float),grid-h)
            auto.append(dict(factor=name,lag_s=h,autocorrelation=corr(v,lag)))
            for split,mask in [('calibration',(grid<boundary)&(grid+h<boundary)),('evaluation',grid>=boundary)]:
                ic.append(dict(factor=name,horizon_s=h,split=split,n=int((v.notna()&y.notna()&mask).sum()),pearson_ic=corr(v[mask],y[mask]),spearman_ic=corr(v[mask],y[mask],True)))
                means={}
                for b in range(nbin):
                    ret=y[mask & (bins==b)].dropna(); means[b]=ret.mean()
                    quant.append(dict(factor=name,horizon_s=h,split=split,grouping=grouping,quantile=b+1,n=len(ret),mean_return_bps=ret.mean(),long_short_bps=np.nan))
                if nbin>=2:
                    quant.append(dict(factor=name,horizon_s=h,split=split,grouping=grouping,quantile='high_minus_low',n=np.nan,mean_return_bps=np.nan,long_short_bps=means[nbin-1]-means[0]))
            for b in np.unique(block):
                mask=(block==b)&(grid+h<grid[0]+(b+1)*1800)
                z=v[mask]
                stability.append(dict(factor=name,horizon_s=h,block=int(b),start_seconds=grid[0]+b*1800,n=int((z.notna()&y[mask].notna()).sum()),factor_mean=z.mean(),factor_std=z.std(),pearson_ic=corr(z,y[mask]),spearman_ic=corr(z,y[mask],True)))
    tables={'factor_ic':ic,'quantile_returns':quant,'factor_stability':stability,'factor_autocorrelation':auto,'turnover_implications':turnover}
    for name,rows in tables.items(): pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    results=pd.DataFrame(ic); evaluation=results[results.split=='evaluation']
    for metric in ('pearson_ic','spearman_ic'):
        fig,ax=plt.subplots(figsize=(10,6))
        for name,g in evaluation.groupby('factor'):
            ax.plot(g.horizon_s,g[metric],marker='o',label=name)
        ax.set(xscale='log',xlabel='Forecast horizon (seconds)',ylabel=metric,title='Alpha decay — chronological evaluation')
        ax.axhline(0,color='grey',lw=.7); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/f'alpha_decay_{metric}.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(12,10))
    for name,ax in zip(x,axes.flat):
        ax.hist(x[name].dropna(),bins=50); ax.set_title(name,fontsize=9)
    for ax in list(axes.flat)[len(x.columns):]: ax.set_visible(False)
    fig.tight_layout(); fig.savefig(out/'factor_distributions.png',dpi=160); plt.close(fig)
    print(f'Event rows: {len(df):,}; clock samples: {len(grid):,}; factors: {len(x.columns)}')
    print(f'Calibration/evaluation boundary: {boundary:.3f} seconds after midnight')
    print(evaluation[evaluation.horizon_s==1][['factor','pearson_ic','spearman_ic','n']].to_string(index=False))
    print('TFI fixed groups: -1, (-1,0), 0, (0,1), +1; missing signal is flat for turnover.')
    print(pd.DataFrame(quant).query("factor == 'trade_flow_imbalance' and horizon_s == 1 and split == 'evaluation'").to_string(index=False))
    print(pd.DataFrame(turnover).query("factor == 'trade_flow_imbalance'").to_string(index=False))
    print(f'Results: {out}')
    print('Single-session descriptive research; overlapping labels are dependent. Not proof of OOS tradable alpha.')

if __name__=='__main__':
    main()
