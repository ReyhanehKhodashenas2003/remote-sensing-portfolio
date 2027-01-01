from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_reliability(rows,out):
    df=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(5,5)); ax.plot([0,1],[0,1],'--',label='Perfect calibration'); ax.plot(df.confidence,df.frequency,'o-',label='Model'); ax.set(xlabel='Predicted probability',ylabel='Observed frequency',xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(out,dpi=600); plt.close(fig)


def plot_risk_coverage(rows,out):
    df=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(5.5,4)); ax.plot(df.coverage,df.risk,'o-'); ax.set(xlabel='Coverage',ylabel='Selective risk',xlim=(0,1)); fig.tight_layout(); fig.savefig(out,dpi=600); plt.close(fig)


def plot_uncertainty_deciles(rows,out):
    df=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(5.5,4)); ax.plot(df.decile,df.error_rate,'o-'); ax.set(xlabel='Uncertainty decile',ylabel='Error rate',xticks=range(1,11)); fig.tight_layout(); fig.savefig(out,dpi=600); plt.close(fig)
