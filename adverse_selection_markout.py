"""Week 5 Part 7: post-fill markouts on the frozen Part 6 test trades."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
HORIZONS = (0.1, 1., 5.)


def asof_mid(t, mid, query):
    idx = np.searchsorted(t, query, side='right') - 1
    valid = (idx >= 0) & (query <= t[-1])
    result = np.full(len(query), np.nan)
    result[valid] = mid[idx[valid]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backtest-dir', type=Path, default=BASE/'trading_strategy_backtest_results')
    p.add_argument('--microstructure', type=Path, default=BASE/'market_microstructure_results'/'microstructure_features.csv.gz')
    p.add_argument('--output-dir', type=Path, default=BASE/'adverse_selection_markout_results')
    a = p.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fills = pd.read_csv(a.backtest_dir/'executed_fills.csv')
    quotes = pd.read_csv(a.microstructure, usecols=['time_seconds','mid_price_usd'])
    t = quotes.time_seconds.to_numpy(float)
    mid = quotes.mid_price_usd.to_numpy(float)
    if not len(t) or not np.isfinite(t).all() or not np.isfinite(mid).all() or np.any(np.diff(t)<0) or np.any(mid<=0):
        raise ValueError('Invalid quote history')
    required = ['time_seconds','side','shares','fill_price','mid_price_usd','fee_usd']
    fills[required] = fills[required].astype(float)
    if not np.isfinite(fills[required].to_numpy()).all() or not fills.side.isin([-1,1]).all() or (fills[['shares','fill_price','mid_price_usd']]<=0).any().any() or (fills.fee_usd<0).any():
        raise ValueError('Invalid fill ledger')
    if not fills.leg.isin(['entry','exit']).all() or fills.duplicated(['trade_id','leg']).any():
        raise ValueError('Invalid trade legs')
    ft = fills.time_seconds.to_numpy(float)
    m0 = fills.mid_price_usd.to_numpy(float)
    side = fills.side.to_numpy(float)
    price = fills.fill_price.to_numpy(float)
    if not np.allclose(asof_mid(t,mid,ft),m0,rtol=0,atol=1e-7):
        raise ValueError('Fill mid-prices do not align with Part 1 quotes')
    cost = side*(price-m0)/m0*1e4
    fee = fills.fee_usd.to_numpy(float)/fills.shares.to_numpy(float)/m0*1e4
    frames=[]
    for h in HORIZONS:
        d = fills.copy()
        future = asof_mid(t,mid,ft+h)
        d['horizon_s'] = h
        d['future_mid_usd'] = future
        d['mid_markout_bps'] = side*(future-m0)/m0*1e4
        d['execution_cost_bps'] = cost
        d['fee_bps_on_mid'] = fee
        d['execution_markout_bps'] = side*(future-price)/m0*1e4
        d['net_markout_bps'] = d.execution_markout_bps-fee
        d['valid_horizon'] = np.isfinite(future)
        frames.append(d)
    detail = pd.concat(frames,ignore_index=True)
    detail.to_csv(out/'fill_markouts.csv',index=False)
    rows=[]
    # Entries diagnose the predictive signal; exits diagnose closing execution.
    # Each fill has equal weight. Missing future quotes are not treated as zero.
    for group in ['all','entry','exit','entry_buy','entry_sell']:
        subset = detail if group=='all' else detail[detail.leg.eq(group.split('_')[0])]
        if group.endswith('_buy'): subset=subset[subset.side.eq(1)]
        if group.endswith('_sell'): subset=subset[subset.side.eq(-1)]
        for h in HORIZONS:
            g=subset[subset.horizon_s.eq(h)]
            v=g[g.valid_horizon]
            n=len(v)
            rows.append(dict(group=group,horizon_s=h,n_fills=len(g),n_valid=n,n_unavailable=len(g)-n,
                mean_mid_markout_bps=v.mid_markout_bps.mean(),
                mean_execution_cost_bps=v.execution_cost_bps.mean(),
                mean_fee_bps=v.fee_bps_on_mid.mean(),
                mean_execution_markout_bps=v.execution_markout_bps.mean(),
                mean_net_markout_bps=v.net_markout_bps.mean(),
                adverse_move_rate=(v.mid_markout_bps<0).mean() if n else np.nan,
                positive_net_rate=(v.net_markout_bps>0).mean() if n else np.nan,
                cost_eroded_rate=((v.mid_markout_bps>0)&(v.net_markout_bps<=0)).mean() if n else np.nan))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'markout_summary.csv',index=False)
    for group in ['entry','exit']:
        g=summary[summary.group.eq(group)]
        fig,ax=plt.subplots(figsize=(8,5))
        for col,label in [('mean_mid_markout_bps','Mid-price'),('mean_execution_markout_bps','After spread/slippage'),('mean_net_markout_bps','After fees')]:
            ax.plot(g.horizon_s,g[col],marker='o',label=label)
        ax.axhline(0,color='black',lw=.8)
        ax.set(xscale='log',xlabel='Time after fill (seconds)',ylabel='Mean signed markout (bps)',title=f'{group.capitalize()} fill markouts')
        ax.set_xticks(HORIZONS,labels=['100 ms','1 s','5 s'])
        if not g.n_valid.any(): ax.text(.5,.5,'No valid fills',transform=ax.transAxes,ha='center')
        ax.legend(); fig.tight_layout(); fig.savefig(out/f'{group}_markout.png',dpi=150); plt.close(fig)
    print(f'Executed fills: {len(fills):,} | entry: {fills.leg.eq("entry").sum():,} | exit: {fills.leg.eq("exit").sum():,}')
    print(summary[summary.group.eq('entry')].to_string(index=False))
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
