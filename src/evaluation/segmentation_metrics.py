import numpy as np


def confusion(target,pred,nclasses):
    keep=(target!=255)
    return np.bincount(nclasses*target[keep].astype(int)+pred[keep].astype(int),minlength=nclasses**2).reshape(nclasses,nclasses)


def segmentation_metrics(cm):
    tp=np.diag(cm).astype(float)
    actual,pred=cm.sum(1),cm.sum(0)
    def div(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
    iou=div(tp,actual+pred-tp);dice=div(2*tp,actual+pred)
    return dict(iou=iou,dice=dice,precision=div(tp,pred),recall=div(tp,actual),
                mean_iou=float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
                mean_dice=float(np.nanmean(dice)) if np.isfinite(dice).any() else None,
                pixel_accuracy=float(tp.sum()/cm.sum()) if cm.sum() else None,confusion_matrix=cm.tolist())
