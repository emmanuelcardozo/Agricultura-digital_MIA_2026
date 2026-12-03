import numpy as np


def regression_metrics(actual,pred):
    actual,pred=np.asarray(actual,float),np.asarray(pred,float)
    valid=np.isfinite(pred)&np.isfinite(actual)
    out={"coverage_pct":float(100*valid.mean()) if len(valid) else 0.,"n":int(valid.sum()),"total":len(valid)}
    if not valid.any():return out
    y,p=actual[valid],pred[valid];e=p-y;a=np.abs(e);den=((y-y.mean())**2).sum()
    out.update(mae_pp=float(a.mean()),rmse_pp=float(np.sqrt((e**2).mean())),bias_pp=float(e.mean()),
               r2=float(1-(e**2).sum()/den) if den>0 else None,median_absolute_error_pp=float(np.median(a)),
               p90_absolute_error_pp=float(np.percentile(a,90)),p95_absolute_error_pp=float(np.percentile(a,95)),
               max_absolute_error_pp=float(a.max()),mape_pct=float(100*np.mean(a[y>0]/y[y>0])) if (y>0).any() else None,
               zero_target_mae_pp=float(a[y==0].mean()) if (y==0).any() else None)
    for t in [.05,.1,.2]:out[f"accuracy_at_{t:.2f}pp_pct"]=float(100*(a<=t).mean())
    return out


def paired_bootstrap(frame,pred_columns,config):
    """Frame already contains one row per independent group; same draws for all models."""
    from src.evaluation.commercial_metrics import commercial_metrics
    rng=np.random.default_rng(config["seed"]);values={}
    for _ in range(config["bootstrap_samples"]):
        sample=frame.iloc[rng.integers(0,len(frame),len(frame))]
        for name in pred_columns:
            y,p=sample.y_true.to_numpy(),sample[name].to_numpy();valid=np.isfinite(p)
            metrics=regression_metrics(y,p)
            if valid.any():
                cm=commercial_metrics(y[valid],p[valid],config["thresholds"])
                metrics.update({k:cm[k] for k in ["concordance_pct","sensitivity_out_of_standard","specificity","balanced_accuracy","macro_f1"]})
                for category in range(4):
                    for key in ["precision","recall","f1"]:
                        if cm["support"][category]>0:metrics[f"{key}_grade_{category+1}"]=cm[key][category]
            for k,v in metrics.items():
                if k not in {"n","total"} and v is not None and np.isfinite(v):values.setdefault((name,k),[]).append(v)
    return [dict(model=m,metric=k,lower_95=float(np.percentile(v,2.5)),upper_95=float(np.percentile(v,97.5)),resamples=len(v)) for (m,k),v in values.items()]
