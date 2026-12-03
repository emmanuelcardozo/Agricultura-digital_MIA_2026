import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def classify_impurity_grade(weight_pct,thresholds=(.2,.8,1.5)):
    if not np.isfinite(weight_pct) or not 0<=weight_pct<=100:
        raise ValueError("Porcentaje inválido")
    # equality belongs to the lower grade, including floating point thresholds.
    return int(np.searchsorted(thresholds,weight_pct,side="left")+1)


def commercial_metrics(actual,pred,thresholds=(.2,.8,1.5)):
    true=np.array([classify_impurity_grade(x,thresholds) for x in actual]);guess=np.array([classify_impurity_grade(x,thresholds) for x in pred])
    cm=confusion_matrix(true,guess,labels=[1,2,3,4]);p,r,f,s=precision_recall_fscore_support(true,guess,labels=[1,2,3,4],zero_division=0)
    tp=int(((true==4)&(guess==4)).sum());fn=int(((true==4)&(guess!=4)).sum());tn=int(((true!=4)&(guess!=4)).sum());fp=int(((true!=4)&(guess==4)).sum())
    present=s>0
    return dict(concordance_pct=float(100*(true==guess).mean()),balanced_accuracy=float(r[present].mean()),
                macro_f1=float(f.mean()),sensitivity_out_of_standard=float(tp/(tp+fn)) if tp+fn else None,
                specificity=float(tn/(tn+fp)) if tn+fp else None,false_negatives=fn,false_positives=fp,
                precision=p.tolist(),recall=r.tolist(),f1=f.tolist(),support=s.tolist(),confusion_matrix=cm.tolist())
