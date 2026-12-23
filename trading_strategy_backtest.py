"""Week 5 Part 6: chronological, cost-aware market-order backtest.
Run beside Parts 1–5. Frozen Part 3 models; no refitting or test tuning.
Each signal opens at t+latency, exits by signal horizon (or holding cap).
Only one position at a time. All fills are simulated, not actual trades.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
HORIZONS = (.1, .5, 1, 5, 10, 30)
TRADE_COLS = ['signal_time','entry_time','exit_time','side','shares','prediction_bps',
              'entry_mid','exit_mid','entry_price','exit_price','gross_pnl','spread_cost',
              'slippage_cost','fees','net_pnl','turnover_usd','holding_seconds']


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction-dir', type=Path, default=BASE/'short_horizon_prediction_results')
    p.add_argument('--validation-dir', type=Path, default=BASE/'validation_protocol_results')
    p.add_argument('--microstructure', type=Path, default=BASE/'market_microstructure_results'/'microstructure_features.csv.gz')
    p.add_argument('--output-dir', type=Path, default=BASE/'trading_strategy_backtest_results')
    p.add_argument('--capital', type=float, default=100000)
    p.add_argument('--max-shares', type=int, default=1)
    p.add_argument('--fee-bps', type=float, default=.1, help='One-way fee on executed notional')
    p.add_argument('--slippage-bps', type=float, default=.1, help='One-way adverse fill adjustment')
    p.add_argument('--latency-ms', type=float, default=100)
    p.add_argument('--max-holding-s', type=float, default=30)
    p.add_argument('--thresholds-bps', type=float, nargs='+', default=[0,.1,.25,.5,1,2,5])
    p.add_argument('--min-validation-trades', type=int, default=20)
    p.add_argument('--mark-seconds', type=float, default=1)
    return p


class Book:
    def __init__(self, path):
        d = pd.read_csv(path)
        self.t = d.time_seconds.to_numpy(float)
        self.mid = d.mid_price_usd.to_numpy(float)
        self.spread = d.spread_usd.to_numpy(float)
        self.bid = self.mid-self.spread/2
        self.ask = self.mid+self.spread/2
        if not len(self.t) or not np.isfinite(np.column_stack((self.t,self.mid,self.spread))).all() or np.any(np.diff(self.t)<0) or np.any(self.bid<=0) or np.any(self.spread<=0):
            raise ValueError('Invalid or crossed/locked quote data')
    def index(self, t):
        # Book state available at the requested clock time; no future quote.
        return np.searchsorted(self.t,t,side='right')-1


def trades_for(book, frame, horizon, threshold, start, end, a):
    t = frame.time_seconds.to_numpy(float)
    pred = frame.predicted_return_bps.to_numpy(float)
    lag = a.latency_ms/1000
    # Exit order is scheduled in advance, with its own latency. Do not
    # enter if the forecast has expired before entry or exit order submission.
    duration = min(horizon-lag, a.max_holding_s)
    if duration < lag-1e-9 or duration<=1e-9:
        return pd.DataFrame(columns=TRADE_COLS)
    entry = t+lag
    exit = entry+duration
    ii, jj = book.index(entry),book.index(exit)
    valid = (t>=start)&(exit<=end)&(ii>=0)&(exit<=book.t[-1])&(np.abs(pred)>threshold)
    rows=[]; free=start
    slip=a.slippage_bps/1e4; fee=a.fee_bps/1e4
    for k in np.flatnonzero(valid):
        if t[k]<free-1e-9: continue
        side=1 if pred[k]>0 else -1
        i,j=ii[k],jj[k]; m0,m1=book.mid[i],book.mid[j]
        p0=m0+side*book.spread[i]/2; p1=m1-side*book.spread[j]/2
        x0=p0*(1+side*slip); x1=p1*(1-side*slip)
        # Fixed small size, capped by initial capital (no compounding).
        q=min(a.max_shares,int(a.capital/max(x0,m0)))
        if q<1: continue
        gross=side*q*(m1-m0); spread=q*(book.spread[i]+book.spread[j])/2
        slippage=q*slip*(p0+p1); turnover=q*(x0+x1); fees=fee*turnover
        net=side*q*(x1-x0)-fees
        rows.append((t[k],entry[k],exit[k],side,q,pred[k],m0,m1,x0,x1,gross,spread,slippage,fees,net,turnover,duration))
        free=exit[k]
    return pd.DataFrame(rows,columns=TRADE_COLS)


def account(book, trades, start, end, a):
    # Include actual fill times and regular marks, so intratrade drawdown is
    # observed at every historical quote update as well as at fills.
    grid=np.arange(start,end,a.mark_seconds)
    events=book.t[(book.t>=start)&(book.t<=end)]
    t=np.unique(np.r_[grid,events,end,trades.entry_time.to_numpy(float),trades.exit_time.to_numpy(float)])
    mid=book.mid[book.index(t)]
    gross=np.zeros(len(t)); cash=np.zeros(len(t)); position=np.zeros(len(t)); turnover=np.zeros(len(t))
    fee=a.fee_bps/1e4
    if len(trades):
        i=np.searchsorted(t,trades.entry_time); j=np.searchsorted(t,trades.exit_time)
        q=trades.side.to_numpy()*trades.shares.to_numpy()
        x=trades.entry_price.to_numpy(); y=trades.exit_price.to_numpy(); n=np.abs(q)
        np.add.at(position,i,q); np.add.at(position,j,-q)
        np.add.at(cash,i,-q*x-fee*n*x); np.add.at(cash,j,q*y-fee*n*y)
        np.add.at(gross,i,-q*trades.entry_mid.to_numpy()); np.add.at(gross,j,q*trades.exit_mid.to_numpy())
        np.add.at(turnover,i,n*x); np.add.at(turnover,j,n*y)
    pos=np.cumsum(position); gross=np.cumsum(gross)+pos*mid
    net=np.cumsum(cash)+pos*mid
    equity=a.capital+net; peak=np.maximum.accumulate(np.r_[a.capital,equity])[1:]
    if np.any(equity<=0): raise ValueError('Equity exhausted; reduce position size')
    result=pd.DataFrame(dict(time_seconds=t,position_shares=pos,gross_pnl=gross,net_pnl=net,equity=equity,drawdown=equity/peak-1,turnover_usd=np.cumsum(turnover)))
    assert abs(pos[-1])<1e-9 and np.isclose(net[-1],trades.net_pnl.sum(),atol=1e-6)
    return result


def metrics(book, trades, start, end, a):
    curve=account(book,trades,start,end,a)
    # Nonannualised Sharpe at fixed clock interval; include flat periods.
    grid=start+np.arange(0,int(np.floor((end-start)/a.mark_seconds))+1)*a.mark_seconds
    eq=curve.equity.to_numpy()[np.searchsorted(curve.time_seconds,grid,side='right')-1]
    ret=np.diff(eq)/eq[:-1] if len(eq)>1 else np.array([])
    sd=ret.std(ddof=1) if len(ret)>1 else 0
    n=len(trades); net=float(trades.net_pnl.sum()); turnover=float(trades.turnover_usd.sum())
    return dict(gross_pnl=float(trades.gross_pnl.sum()),net_pnl=net,sharpe_ratio=float(ret.mean()/sd) if sd>0 else np.nan,
                max_drawdown=float(curve.drawdown.min()),hit_rate=float((trades.net_pnl>0).mean()) if n else np.nan,
                turnover=turnover/a.capital,average_pnl_per_trade=net/n if n else np.nan,
                average_holding_period_s=float(trades.holding_seconds.mean()) if n else np.nan,
                profit_per_unit_turnover=net/turnover if turnover else np.nan,n_trades=n,
                turnover_usd=turnover,spread_cost=float(trades.spread_cost.sum()),slippage_cost=float(trades.slippage_cost.sum()),fees=float(trades.fees.sum())),curve


def main():
    p=args_parser(); a=p.parse_args()
    nums=[a.capital,a.fee_bps,a.slippage_bps,a.latency_ms,a.max_holding_s,a.mark_seconds,*a.thresholds_bps]
    if not np.isfinite(nums).all() or min(nums)<0 or min(a.capital,a.max_holding_s,a.mark_seconds,a.max_shares,a.min_validation_trades)<=0 or a.slippage_bps>=1e4:
        p.error('Invalid execution settings')
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    audit=pd.read_csv(a.validation_dir/'prediction_alignment_audit.csv')
    purge=pd.read_csv(a.validation_dir/'purge_audit.csv')
    checks=pd.read_csv(a.validation_dir/'validation_checks.csv')
    if checks.status.eq('FAIL').any() or audit.empty or purge.empty or not audit[['timestamps_match','labels_match','predictions_valid']].astype(str).apply(lambda s:s.str.lower().eq('true')).all().all() or not purge.pass_check.astype(str).str.lower().eq('true').all():
        raise ValueError('Part 4 validation failed')
    split=pd.read_csv(a.validation_dir/'split_audit.csv').set_index('split')
    book=Book(a.microstructure)
    vs=float(split.loc['validation','start_seconds']); ts=float(split.loc['test','start_seconds'])
    ve=float(split.loc['validation','latest_label_end_seconds']); te=min(book.t[-1],float(split.loc['test','latest_label_end_seconds']))
    if not book.t[0]<=vs<ve<ts<te: raise ValueError('Invalid split boundaries')
    candidates=[]; test_frames={}
    for h in HORIZONS:
        df=pd.read_csv(a.prediction_dir/f'predictions_{h:g}s.csv.gz')
        df=df[df.task.eq('regression')]
        for model,g in df.groupby('model'):
            for s in ('validation','test'):
                z=g[g.split.eq(s)]
                expected=split.loc[s]; tt=z.time_seconds.to_numpy(float)
                if len(tt)!=int(expected.n) or not np.all(np.diff(tt)>0) or not np.isclose(tt[0],expected.start_seconds,rtol=0,atol=1e-7) or not np.isclose(tt[-1],expected.end_seconds,rtol=0,atol=1e-7) or not np.isfinite(z.predicted_return_bps).all():
                    raise ValueError(f'Prediction alignment failed: {model}, {h}, {s}')
            v=g[g.split.eq('validation')]; test_frames[(model,h)]=g[g.split.eq('test')]
            for th in sorted(set(a.thresholds_bps)):
                tr=trades_for(book,v,h,th,vs,ve,a)
                # Candidate selection is economic, not test IC. No expensive
                # full account replay needed for validation ranking.
                candidates.append(dict(model=model,horizon_s=h,threshold_bps=th,n_trades=len(tr),net_pnl=float(tr.net_pnl.sum()),gross_pnl=float(tr.gross_pnl.sum())))
    rank=pd.DataFrame(candidates).sort_values(['net_pnl','n_trades','model','horizon_s','threshold_bps'],ascending=[False,False,True,True,True])
    rank['eligible']=rank.n_trades>=a.min_validation_trades
    rank.to_csv(out/'validation_strategy_selection.csv',index=False)
    eligible=rank[rank.eligible]
    if eligible.empty: raise ValueError('No candidate meets minimum validation trade count; see selection table')
    best=eligible.iloc[0]; model=best.model; h=float(best.horizon_s); th=float(best.threshold_bps)
    # Even a negative validation winner is replayed for research only.
    # A flat zero-P&L benchmark is retained, not silently replaced by a winner.
    frame=test_frames[(model,h)]
    tr=trades_for(book,frame,h,th,ts,te,a)
    met,curve=metrics(book,tr,ts,te,a)
    assert np.isclose(met['gross_pnl']-met['spread_cost']-met['slippage_cost']-met['fees'],met['net_pnl'],atol=1e-6)
    tr.to_csv(out/'executed_trades.csv',index=False)
    # Part 7 can read this fill-level ledger; no markouts are computed here.
    fills=[]
    for k,r in tr.iterrows():
        for leg,side,t,price,mid in [('entry',r.side,r.entry_time,r.entry_price,r.entry_mid),('exit',-r.side,r.exit_time,r.exit_price,r.exit_mid)]:
            fills.append(dict(trade_id=k,leg=leg,time_seconds=t,side=int(side),shares=int(r.shares),fill_price=price,mid_price_usd=mid,fee_usd=r.shares*price*a.fee_bps/1e4))
    pd.DataFrame(fills,columns=['trade_id','leg','time_seconds','side','shares','fill_price','mid_price_usd','fee_usd']).to_csv(out/'executed_fills.csv',index=False)
    curve.to_csv(out/'account_curve.csv.gz',index=False)
    pd.DataFrame([dict(model=model,horizon_s=h,threshold_bps=th,**met)]).to_csv(out/'performance_metrics.csv',index=False)
    # Chronological reporting blocks, without pretending the frozen models
    # have been retrained. Allocate completed trades by exit time.
    rows=[]
    for k,(lo,hi) in enumerate(zip(np.linspace(ts,te,5)[:-1],np.linspace(ts,te,5)[1:])):
        g=tr[(tr.exit_time>=lo)&((tr.exit_time<hi) if k<3 else (tr.exit_time<=hi))]
        rows.append(dict(block=k+1,start_seconds=lo,end_seconds=hi,n_closed_trades=len(g),gross_pnl=g.gross_pnl.sum(),net_pnl=g.net_pnl.sum(),turnover_usd=g.turnover_usd.sum()))
    pd.DataFrame(rows).to_csv(out/'chronological_test_blocks.csv',index=False)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(selected_model=model,selected_horizon_s=h,selected_threshold_bps=th,validation_net_pnl=float(best.net_pnl),validation_profitable=bool(best.net_pnl>0),test_start=ts,test_end=te,protocol='Frozen-model chronological holdout; no rolling refit',sharpe='Nonannualised fixed-clock returns, zero risk-free rate',execution='Small market orders at as-of best bid/ask plus slippage; no queue/impact or depth verification',holding='One nonoverlapping trade; scheduled exit by forecast expiry or holding cap')
    (out/'run_settings.json').write_text(json.dumps(settings,indent=2))
    for name,cols,ylabel in [('pnl',['gross_pnl','net_pnl'],'P&L (USD)'),('drawdown',['drawdown'],'Drawdown (fraction)'),('turnover',['turnover_usd'],'Cumulative turnover (USD)')]:
        fig,ax=plt.subplots(figsize=(10,5))
        for col in cols: ax.plot((curve.time_seconds-ts)/60,curve[col],label=col)
        ax.set(xlabel='Minutes since test start',ylabel=ylabel,title=f'Test {name}: {model}, {h:g}s'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=150); plt.close(fig)
    print(f'Selected on validation: {model}, {h:g}s, threshold={th:g} bps; validation net P&L={best.net_pnl:.6f}')
    print(pd.Series(met).to_string()); print('Results:',out)
    print('Single-session, frozen-model holdout; no rolling retraining or deployment profitability claim.')

if __name__=='__main__':
    main()
