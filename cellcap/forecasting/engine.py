from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

METHODS = ['Calendar Ridge','Weekly naive','Traffic-aware Ridge','Random Forest']

def _features(values, t, extra=False):
    s = values['prb']
    vals = [s[t-1], s[t-7], s[t-14] if t >= 14 else s[t-7], float(t), float(t % 7)]
    if extra:
        for name in ['traffic','users']:
            vals.extend([values[name][t-1], values[name][t-7]])
    return vals

def _path(df, cut, horizon, method):
    values = {'prb':df.bh_dl_prb_pct.astype(float).tolist(),
              'traffic':df.bh_dl_traffic_gb.astype(float).tolist(),
              'users':df.bh_active_users.astype(float).tolist()}
    extra = method == 'Traffic-aware Ridge'
    if method == 'Weekly naive': model = None
    else:
        start = 14 if method == 'Random Forest' else 7
        X = [_features(values,t,extra) for t in range(start,cut)]
        y = values['prb'][start:cut]
        if len(y) < 10: raise ValueError('Insufficient training observations')
        model = (RandomForestRegressor(n_estimators=160,max_depth=5,min_samples_leaf=2,random_state=42,n_jobs=1)
                 if method == 'Random Forest' else Ridge(alpha=10.0))
        model.fit(X,y)
    out=[]
    for t in range(cut,cut+horizon):
        pred = values['prb'][t-7] if method == 'Weekly naive' else float(model.predict([_features(values,t,extra)])[0])
        pred=float(np.clip(pred,0,100)); out.append(pred); values['prb'].append(pred)
        # Explicit v2.0 assumption: weekly carry-forward for exogenous predictors.
        values['traffic'].append(values['traffic'][t-7]); values['users'].append(values['users'][t-7])
    return out

def evaluate_cell(df, horizon=7, folds=4):
    df = df.sort_values('date').reset_index(drop=True)
    n=len(df); holdout_start=n-horizon
    if holdout_start < 28 + horizon:
        raise ValueError('Insufficient history for validation plus final holdout')
    candidate_ends=list(range(28,holdout_start-horizon+1,7))[-folds:]
    if not candidate_ends:
        raise ValueError('No chronological validation windows available')
    scores={m:[] for m in METHODS}; window_metrics={m:[] for m in METHODS}
    for cut in candidate_ends:
        for method in METHODS:
            try:
                pred=np.asarray(_path(df,cut,horizon,method),dtype=float)
                actual=df.bh_dl_prb_pct.iloc[cut:cut+horizon].to_numpy(dtype=float)
                err=pred-actual
                scores[method].extend(np.abs(err).tolist())
                window_metrics[method].append({'mae':float(mean_absolute_error(actual,pred)),
                    'rmse':float(np.sqrt(mean_squared_error(actual,pred))), 'bias':float(np.mean(err))})
            except Exception:
                continue
    model_metrics={}
    for method, windows in window_metrics.items():
        if windows:
            abs_errors=np.asarray(scores[method],dtype=float)
            model_metrics[method]={'mae':float(np.mean(abs_errors)),
                'rmse':float(np.sqrt(np.mean(abs_errors**2))),
                'bias_pp':float(np.mean([w['bias'] for w in windows])),
                'folds':len(windows),'observations':int(len(abs_errors))}
        else:
            model_metrics[method]={'mae':np.nan,'rmse':np.nan,'bias_pp':np.nan,'folds':0,'observations':0}
    valid={k:v['mae'] for k,v in model_metrics.items() if np.isfinite(v['mae'])}
    if not valid: raise ValueError('Not enough history for rolling model selection')
    selected=min(valid,key=valid.get)

    holdout_pred=np.asarray(_path(df,holdout_start,horizon,selected),dtype=float)
    actual=df.bh_dl_prb_pct.iloc[holdout_start:].to_numpy(dtype=float)
    holdout_error=holdout_pred-actual
    holdout_mae=float(mean_absolute_error(actual,holdout_pred))
    holdout_rmse=float(np.sqrt(mean_squared_error(actual,holdout_pred)))
    holdout_bias=float(np.mean(holdout_error))
    final_pred=np.asarray(_path(df,n,horizon,selected),dtype=float)
    residual=np.asarray(scores[selected],dtype=float)
    spread=float(np.quantile(residual,0.90)) if len(residual) else holdout_mae
    future_dates=pd.date_range(df.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon)
    forecast=pd.DataFrame({'date':future_dates,'predicted_bh_dl_prb_pct':final_pred,
        'lower_90':np.clip(final_pred-spread,0,100),'upper_90':np.clip(final_pred+spread,0,100),
        'empirical_error_envelope_pp':spread})
    return {'selected_model':selected,'validation_mae':{k:v['mae'] for k,v in model_metrics.items()},
        'model_metrics':model_metrics,'validation_folds':len(candidate_ends),
        'validation_windows':[int(x) for x in candidate_ends],
        'holdout_mae':holdout_mae,'holdout_rmse':holdout_rmse,'holdout_bias_pp':holdout_bias,
        'holdout_actual':actual.tolist(),'holdout_predicted':holdout_pred.tolist(),
        'forecast':forecast,'validation_abs_errors':residual.tolist(),
        'uncertainty_method':'90th percentile of rolling-validation absolute errors; descriptive, not a calibrated prediction interval'}

def prepare_cell(g, min_days=42):
    g=g.sort_values('date').reset_index(drop=True).copy()
    if len(g)<min_days: return None,'Insufficient history'
    if g.date.duplicated().any(): return None,'Duplicate daily busy-hour records'
    if not g.date.diff().dropna().eq(pd.Timedelta(days=1)).all(): return None,'Missing dates in daily cadence'
    needed=['bh_dl_prb_pct','bh_dl_traffic_gb','bh_active_users']
    if g[needed].isna().any().any(): return None,'Missing predictor values'
    if (~g.bh_dl_prb_pct.between(0,100)).any(): return None,'DL PRB outside 0–100%'
    if (g[['bh_dl_traffic_gb','bh_active_users']]<0).any().any(): return None,'Negative traffic or user values'
    return g,None
