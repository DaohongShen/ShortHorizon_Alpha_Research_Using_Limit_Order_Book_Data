"""Week 5 Part 3: chronological short-horizon prediction from Part 2 outputs."""
from pathlib import Path
import argparse
import json
import random
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)
from xgboost import XGBRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
HORIZONS = (0.1, 0.5, 1, 5, 10, 30)
SEED = 42


def direction(y, threshold):
    return np.where(y > threshold, 1, np.where(y < -threshold, -1, 0))


def correlation(y, p, rank=False):
    a, b = pd.Series(y), pd.Series(p)
    if rank:
        a, b = a.rank(), b.rank()
    return a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else np.nan


def regression_metrics(y, p, train_mean):
    mse = mean_squared_error(y, p)
    denominator = np.mean((y - train_mean)**2)
    return dict(rmse_bps=np.sqrt(mse), pearson_ic=correlation(y,p),
                spearman_ic=correlation(y,p,True),
                oos_r2=1-mse/denominator if denominator > 0 else np.nan)


def classification_metrics(y, p):
    return dict(accuracy=accuracy_score(y,p), balanced_accuracy=balanced_accuracy_score(y,p),
                macro_f1=f1_score(y,p,labels=[-1,0,1],average='macro',zero_division=0))


def preprocess(raw, train):
    # Missing trade flow is not equivalent to observed zero imbalance.
    # Preserve missingness as indicators; estimate imputation/scaling on train only.
    med = raw.iloc[train].median().fillna(0)
    missing = raw.isna().to_numpy(dtype=np.float32)
    filled = raw.fillna(med).to_numpy()
    scaler = StandardScaler().fit(filled[train])
    values = np.column_stack([scaler.transform(filled), missing]).astype(np.float32)
    return values, med, scaler


class Windows(Dataset):
    def __init__(self, x, y, c, indices, lookback):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y.astype(np.float32))
        self.c = torch.from_numpy((c+1).astype(np.int64))
        self.indices = indices
        self.lookback = lookback

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        return self.x[i-self.lookback+1:i+1], self.y[i], self.c[i]


class GRU(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.gru = nn.GRU(n_features, 32, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.reg = nn.Linear(32, 1)
        self.cls = nn.Linear(32, 3)

    def forward(self, x):
        _, h = self.gru(x)
        z = self.dropout(h[-1])
        return self.reg(z).squeeze(-1), self.cls(z)


def gru_fit(x, y, c, train, val, test, args, device):
    # One GRU per horizon, with separate regression/classification heads.
    mu, sd = float(y[train].mean()), max(float(y[train].std()), 1e-8)
    z = (y-mu)/sd
    best = None
    for lookback in args.lookbacks:
        torch.manual_seed(SEED)
        model = GRU(x.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        def loader(idx):
            return DataLoader(Windows(x,z,c,idx,lookback),batch_size=args.batch_size,shuffle=False)
        def predict(idx):
            model.eval()
            pp, cc = [], []
            with torch.no_grad():
                for xb, _, _ in loader(idx):
                    r, logits = model(xb.to(device))
                    pp.append(r.cpu().numpy()*sd+mu)
                    cc.append(torch.softmax(logits,dim=1).cpu().numpy())
            return np.concatenate(pp), np.concatenate(cc)
        local_best, stale = float('inf'), 0
        for epoch in range(args.epochs):
            model.train()
            for xb, yr, yc in loader(train):
                opt.zero_grad()
                r, logits = model(xb.to(device))
                loss = nn.functional.mse_loss(r,yr.to(device)) + nn.functional.cross_entropy(logits,yc.to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            vp, vc = predict(val)
            # Dimensionless joint validation loss, identical across lookbacks.
            score = np.mean(((vp-y[val])/sd)**2) - np.log(np.maximum(vc[np.arange(len(val)),c[val]+1],1e-12)).mean()
            if score < local_best - 1e-6:
                local_best, stale = score, 0
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if best is None or score < best[0]:
                    best = (score, lookback, epoch+1, state)
            else:
                stale += 1
                if stale >= args.patience:
                    break
        print(f'  GRU lookback={lookback}: validation loss={local_best:.6f}',flush=True)
    score, lookback, epoch, state = best
    model.load_state_dict(state)
    vp, vc = predict(val)
    tp, tc = predict(test)
    return vp, vc, tp, tc, dict(lookback=lookback, epoch=epoch, validation_loss=float(score)), state, mu, sd


def candidates(args):
    # Small, predetermined hyperparameter grids. Selection uses validation only.
    yield 'Linear Regression', [({}, LinearRegression())]
    yield 'Ridge Regression', [({'alpha':a},Ridge(alpha=a)) for a in (0.1,1,10,100)]
    yield 'Lasso Regression', [({'alpha':a},Lasso(alpha=a,max_iter=10000)) for a in (0.0001,0.001,0.01)]
    yield 'Elastic Net', [({'alpha':a,'l1_ratio':r},ElasticNet(alpha=a,l1_ratio=r,max_iter=10000)) for a in (0.0001,0.001,0.01) for r in (0.2,0.8)]
    yield 'Random Forest', [({'max_depth':d},RandomForestRegressor(n_estimators=args.trees,max_depth=d,min_samples_leaf=30,n_jobs=args.jobs,random_state=SEED)) for d in (5,10)]
    yield 'XGBoost', [({'max_depth':d},XGBRegressor(n_estimators=args.trees,max_depth=d,learning_rate=0.05,subsample=1,colsample_bytree=1,n_jobs=args.jobs,random_state=SEED,tree_method='hist',objective='reg:squarederror')) for d in (3,5)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=BASE/'alpha_factor_results')
    p.add_argument('--output-dir',type=Path,default=BASE/'short_horizon_prediction_results')
    p.add_argument('--threshold-bps',type=float,default=0.0,help='No-move band; zero means unchanged mid-price (up to numerical tolerance).')
    p.add_argument('--lookbacks',type=int,nargs='+',default=[10,20,50])
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--trees',type=int,default=100)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args = p.parse_args()
    if min(args.lookbacks)<1 or min(args.epochs,args.patience,args.batch_size,args.trees,args.jobs)<1 or args.threshold_bps<0 or not np.isfinite(args.threshold_bps):
        p.error('Invalid model settings')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(args.jobs)
    device = torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    out = args.output_dir; out.mkdir(parents=True,exist_ok=True)
    f = pd.read_csv(args.input_dir/'sampled_factors.csv.gz')
    lab = pd.read_csv(args.input_dir/'forward_returns.csv.gz')
    t = f.time_seconds.to_numpy(float)
    if len(f)!=len(lab) or not np.array_equal(t,lab.time_seconds.to_numpy(float)) or not np.isfinite(t).all() or len(t)<100 or not np.all(np.diff(t)>0):
        raise ValueError('Expected aligned, strictly chronological Part 2 clock samples')
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t),dt,atol=1e-7,rtol=0):
        raise ValueError('Expected regular clock samples')
    raw = f.drop(columns=['time_seconds','mid_price_usd']).replace([np.inf,-np.inf],np.nan)
    if raw.shape[1]!=11:
        raise ValueError(f'Expected 11 Part 2 factors, got {raw.shape[1]}')
    a,b = int(.6*len(t)),int(.8*len(t))
    start = max(args.lookbacks)-1
    # Use common 30-second purge so all horizons/models share identical timestamps.
    # Past feature windows may cross a boundary: they are already observable at prediction time.
    valid = np.isfinite(lab[[f'return_{h:g}s_bps' for h in HORIZONS]].to_numpy(float)).all(axis=1)
    i = np.arange(len(t)); hmax = max(HORIZONS)
    train = i[(i>=start)&(t+hmax<t[a]-1e-8)&valid]
    val = i[(i>=a)&(t+hmax<t[b]-1e-8)&valid]
    test = i[(i>=b)&valid]
    if min(map(len,[train,val,test]))<20:
        raise ValueError('Too few observations after purging')
    x, med, scaler = preprocess(raw,train)
    pd.DataFrame({'factor':raw.columns,'train_median':med.values,'train_mean_after_imputation':scaler.mean_,'train_scale':scaler.scale_}).to_csv(out/'preprocessing.csv',index=False)
    pd.DataFrame([dict(split=s,n=len(idx),start_seconds=t[idx[0]],end_seconds=t[idx[-1]],latest_label_end_seconds=t[idx[-1]]+hmax) for s,idx in [('train',train),('validation',val),('test',test)]]).to_csv(out/'data_split.csv',index=False)
    threshold = max(args.threshold_bps,1e-8)
    reg_rows, cls_rows, cm_rows, config_rows, predictions, class_counts = [],[],[],[],[],[]
    print(f'Clock samples={len(t):,}; train={len(train):,}; validation={len(val):,}; test={len(test):,}; device={device}',flush=True)
    for h in HORIZONS:
        print(f'Horizon {h:g}s',flush=True)
        y = lab[f'return_{h:g}s_bps'].to_numpy(float)
        c = direction(y,threshold)
        mean, sd = y[train].mean(), max(y[train].std(),1e-8)
        for split,idx in [('train',train),('validation',val),('test',test)]:
            for k in (-1,0,1):
                class_counts.append(dict(horizon_s=h,split=split,label=k,n=int((c[idx]==k).sum())))
        def record_reg(name,vp,tp,params):
            for split,idx,pr in [('validation',val,vp),('test',test,tp)]:
                reg_rows.append(dict(model=name,horizon_s=h,split=split,n=len(idx),**regression_metrics(y[idx],pr,mean)))
                predictions.append(pd.DataFrame(dict(model=name,task='regression',horizon_s=h,split=split,time_seconds=t[idx],actual_return_bps=y[idx],predicted_return_bps=pr)))
            config_rows.append(dict(model=name,task='regression',horizon_s=h,parameters=json.dumps(params)))
        def record_cls(name,vp,tp,params,vprob=None,tprob=None):
            for split,idx,pr,prob in [('validation',val,vp,vprob),('test',test,tp,tprob)]:
                cls_rows.append(dict(model=name,horizon_s=h,split=split,n=len(idx),**classification_metrics(c[idx],pr)))
                frame=pd.DataFrame(dict(model=name,task='classification',horizon_s=h,split=split,time_seconds=t[idx],actual_return_bps=y[idx],actual_class=c[idx],predicted_class=pr))
                if prob is not None:
                    frame[['prob_down','prob_flat','prob_up']]=prob
                predictions.append(frame)
                cm=confusion_matrix(c[idx],pr,labels=[-1,0,1])
                for j,k in enumerate((-1,0,1)):
                    for l,m in enumerate((-1,0,1)):
                        cm_rows.append(dict(model=name,horizon_s=h,split=split,actual_class=k,predicted_class=m,n=int(cm[j,l])))
            config_rows.append(dict(model=name,task='classification',horizon_s=h,parameters=json.dumps(params)))
        record_reg('Zero Return Baseline',np.zeros(len(val)),np.zeros(len(test)),{})
        majority = int(pd.Series(c[train]).mode().iloc[0])
        record_cls('Majority Class Baseline',np.full(len(val),majority),np.full(len(test),majority),{'class':majority})
        # Fit scaled returns to make regularisation strengths comparable between horizons.
        for name, options in candidates(args):
            best = None
            for params, model in options:
                model.fit(x[train],(y[train]-mean)/sd)
                vp = model.predict(x[val])*sd+mean
                score = mean_squared_error(y[val],vp)
                if best is None or score<best[0]:
                    best=(score,params,model,vp)
            _,params,model,vp=best
            record_reg(name,vp,model.predict(x[test])*sd+mean,params)
            print(f'  {name}: validation RMSE={np.sqrt(best[0]):.6f} bps',flush=True)
        if len(np.unique(c[train]))>=2:
            best=None
            for C in (0.01,0.1,1,10):
                model=LogisticRegression(C=C,max_iter=1000,class_weight='balanced',random_state=SEED).fit(x[train],c[train])
                vp=model.predict(x[val]); score=f1_score(c[val],vp,labels=[-1,0,1],average='macro',zero_division=0)
                if best is None or score>best[0]:
                    best=(score,C,model,vp)
            _,C,model,vp=best
            def probabilities(idx):
                prob=np.zeros((len(idx),3)); prob[:,model.classes_+1]=model.predict_proba(x[idx]); return prob
            record_cls('Logistic Regression',vp,model.predict(x[test]),{'C':C,'class_weight':'balanced'},probabilities(val),probabilities(test))
        else:
            print('  Logistic Regression skipped: only one training class.',flush=True)
        vp,vc,tp,tc,params,state,mu,scale=gru_fit(x,y,c,train,val,test,args,device)
        record_reg('GRU',vp,tp,params)
        record_cls('GRU',vc.argmax(1)-1,tc.argmax(1)-1,params,vc,tc)
        torch.save(dict(state_dict=state,parameters=params,target_mean=mu,target_scale=scale,feature_names=list(raw.columns),input_dim=x.shape[1],threshold_bps=threshold),out/f'gru_{h:g}s.pt')
        # Save incremental results after each completed horizon.
        for name,rows in [('regression_metrics',reg_rows),('classification_metrics',cls_rows),('confusion_matrices',cm_rows),('model_parameters',config_rows),('class_distribution',class_counts)]:
            pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
        horizon_frames=[frame for frame in predictions if frame.horizon_s.iloc[0]==h]
        pd.concat(horizon_frames,ignore_index=True).to_csv(out/f'predictions_{h:g}s.csv.gz',index=False)
        predictions.clear()
    for name,rows,metrics in [('regression',reg_rows,['rmse_bps','pearson_ic','spearman_ic','oos_r2']),('classification',cls_rows,['accuracy','macro_f1','balanced_accuracy'])]:
        df=pd.DataFrame(rows).query("split == 'test'")
        for metric in metrics:
            fig,ax=plt.subplots(figsize=(9,5))
            for model,g in df.groupby('model'):
                ax.plot(g.horizon_s,g[metric],marker='o',label=model)
            ax.set(xscale='log',xlabel='Forecast horizon (seconds)',ylabel=metric,title=f'Test {metric}')
            ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'{name}_{metric}.png',dpi=150); plt.close(fig)
    (out/'run_settings.json').write_text(json.dumps(dict(sample_seconds=dt,threshold_bps=threshold,purge_seconds=hmax,seed=SEED,device=str(device),lookbacks=args.lookbacks,epochs=args.epochs,patience=args.patience,batch_size=args.batch_size,trees=args.trees,jobs=args.jobs,split_fractions=[.6,.2,.2],features=list(raw.columns),oos_r2_reference='training mean',gru_selection='standardised MSE + cross entropy'),indent=2))
    print(pd.DataFrame(reg_rows).query("split == 'test'").to_string(index=False))
    print(pd.DataFrame(cls_rows).query("split == 'test'").to_string(index=False))
    print(f'Results: {out}\nSingle-session holdout; overlapping labels are dependent. No trading profitability claim.')

if __name__=='__main__':
    main()
