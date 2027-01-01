from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-8


def confusion_counts(prob, target, threshold=0.5, valid=None):
    p = np.asarray(prob).ravel()
    y = np.asarray(target).ravel().astype(bool)
    if valid is not None:
        m = np.asarray(valid).ravel().astype(bool)
        p, y = p[m], y[m]
    b = p >= threshold
    tp = float(np.sum(b & y)); fp = float(np.sum(b & ~y))
    fn = float(np.sum(~b & y)); tn = float(np.sum(~b & ~y))
    return np.array([tp, fp, fn, tn], dtype=np.float64)


def ece_score(prob, target, n_bins=15, valid=None):
    p = np.asarray(prob).ravel().astype(float)
    y = np.asarray(target).ravel().astype(float)
    if valid is not None:
        m = np.asarray(valid).ravel().astype(bool); p, y = p[m], y[m]
    bins = np.linspace(0, 1, n_bins + 1); out = 0.0
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        if m.any():
            out += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(out)


def reliability_bins(prob, target, n_bins=15, valid=None):
    p = np.asarray(prob).ravel().astype(float)
    y = np.asarray(target).ravel().astype(float)
    if valid is not None:
        m = np.asarray(valid).ravel().astype(bool); p, y = p[m], y[m]
    edges = np.linspace(0, 1, n_bins + 1); rows=[]
    for i,(lo,hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = ((p>=lo)&(p<=hi)) if i==n_bins-1 else ((p>=lo)&(p<hi))
        if m.any():
            rows.append({"bin":i,"lo":lo,"hi":hi,"count":int(m.sum()),"confidence":float(p[m].mean()),"frequency":float(y[m].mean()),"abs_gap":abs(float(p[m].mean()-y[m].mean()))})
    return rows


def binary_metrics(prob, target, threshold=0.5, valid=None):
    p = np.asarray(prob).ravel().astype(float)
    y = np.asarray(target).ravel().astype(float)
    if valid is not None:
        m = np.asarray(valid).ravel().astype(bool); p, y = p[m], y[m]
    c = confusion_counts(p, y, threshold)
    tp,fp,fn,tn = c
    out = {
        "iou": tp/(tp+fp+fn+EPS),
        "dice": 2*tp/(2*tp+fp+fn+EPS),
        "f1": 2*tp/(2*tp+fp+fn+EPS),
        "precision": tp/(tp+fp+EPS),
        "recall": tp/(tp+fn+EPS),
        "specificity": tn/(tn+fp+EPS),
        "accuracy": (tp+tn)/(tp+fp+fn+tn+EPS),
        "brier": float(np.mean((p-y)**2)),
        "nll": float(-np.mean(y*np.log(np.clip(p,EPS,1-EPS))+(1-y)*np.log(np.clip(1-p,EPS,1-EPS)))),
        "ece": ece_score(p,y),
        "n_valid": int(len(y)),
        "tp":tp,"fp":fp,"fn":fn,"tn":tn,
    }
    try: out["pr_auc"] = float(average_precision_score(y,p))
    except Exception: out["pr_auc"] = float("nan")
    return {k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in out.items()}


def predictive_entropy(prob):
    p = np.clip(np.asarray(prob, dtype=float), EPS, 1-EPS)
    return -(p*np.log(p)+(1-p)*np.log(1-p))


def uncertainty_error_metrics(uncertainty, prob, target, threshold=0.5, valid=None):
    u=np.asarray(uncertainty).ravel().astype(float); p=np.asarray(prob).ravel().astype(float); y=np.asarray(target).ravel().astype(float)
    if valid is not None:
        m=np.asarray(valid).ravel().astype(bool); u,p,y=u[m],p[m],y[m]
    err=((p>=threshold)!=(y>=0.5)).astype(int)
    out={}
    if len(np.unique(err))==2:
        out["error_auroc"] = float(roc_auc_score(err,u))
        out["error_auprc"] = float(average_precision_score(err,u))
    else:
        out["error_auroc"] = float("nan"); out["error_auprc"] = float("nan")
    return out


def risk_coverage(uncertainty, prob, target, threshold=0.5, steps=20, valid=None):
    u=np.asarray(uncertainty).ravel().astype(float); p=np.asarray(prob).ravel().astype(float); y=np.asarray(target).ravel().astype(float)
    if valid is not None:
        m=np.asarray(valid).ravel().astype(bool); u,p,y=u[m],p[m],y[m]
    err=((p>=threshold)!=(y>=0.5)).astype(float)
    order=np.argsort(u)  # low uncertainty retained first
    err=err[order]
    rows=[]
    for cov in np.linspace(1/steps,1,steps):
        n=max(1,int(round(cov*len(err))))
        rows.append({"coverage":float(cov),"risk":float(err[:n].mean()),"n_retained":int(n)})
    return rows


def uncertainty_deciles(uncertainty, prob, target, threshold=0.5, valid=None, bins=10):
    u=np.asarray(uncertainty).ravel().astype(float); p=np.asarray(prob).ravel().astype(float); y=np.asarray(target).ravel().astype(float)
    if valid is not None:
        m=np.asarray(valid).ravel().astype(bool); u,p,y=u[m],p[m],y[m]
    err=((p>=threshold)!=(y>=0.5)).astype(float)
    qs=np.quantile(u,np.linspace(0,1,bins+1)); rows=[]
    for i in range(bins):
        lo,hi=qs[i],qs[i+1]
        m=(u>=lo)&(u<=hi) if i==bins-1 else (u>=lo)&(u<hi)
        rows.append({"decile":i+1,"u_lo":float(lo),"u_hi":float(hi),"u_mean":float(u[m].mean()) if m.any() else float("nan"),"error_rate":float(err[m].mean()) if m.any() else float("nan"),"count":int(m.sum())})
    return rows
