from __future__ import annotations
from pathlib import Path
import argparse, json, time, shutil
import numpy as np, pandas as pd, yaml, torch
from flood_utils import ensure_dir, device_from_arg, package_versions, json_dump, seed_everything
from flood_data import MultiSensorDataset, TrainingNormalizer, load_modalities, audit_event_leakage
from flood_training import train_model, load_model_checkpoint, finetune_checkpoint
from flood_inference import predict_dataset


def fit_normalizers(df,cfg,out, overrides=None, suffix=''):
    overrides=overrides or {}
    rows=df[df.split=='train'].copy()
    if len(rows)==0: raise ValueError('No train rows')
    if len(rows)>cfg.get('normalizer_sample_patches',256): rows=rows.sample(cfg.get('normalizer_sample_patches',256),random_state=42)
    sar_arrays=[]; opt_arrays=[]; ns_names=no_names=None
    for r in rows.itertuples(index=False):
        sar,opt,sn,on,*_=load_modalities(r,include_s2=overrides.get('include_s2',cfg['include_s2']),include_dem=overrides.get('include_dem',cfg['include_dem']),include_indices=overrides.get('include_indices',cfg['include_indices']))
        sar_arrays.append(sar); opt_arrays.append(opt); ns_names=sn; no_names=on
    ns=TrainingNormalizer().fit(sar_arrays,ns_names); no=TrainingNormalizer().fit(opt_arrays,no_names)
    ns.save(out/f'normalization_sar{suffix}.json'); no.save(out/f'normalization_opt{suffix}.json'); return ns,no


def make_ds(df,ns,no,train,cfg, overrides=None):
    o={'include_s2':cfg['include_s2'],'include_dem':cfg['include_dem'],'include_indices':cfg['include_indices']}; o.update(overrides or {})
    return MultiSensorDataset(df,ns,no,train=train,**o)


def aggregate(rows):
    df=pd.DataFrame(rows)
    nums=[c for c in ['iou','dice','f1','precision','recall','specificity','accuracy','brier','nll','ece','pr_auc','inference_ms_per_patch'] if c in df]
    out=[]
    for m,g in df.groupby('model'):
        r={'model':m,'n_seeds':len(g)}
        for c in nums: r[c+'_mean']=g[c].mean(); r[c+'_std']=g[c].std(ddof=1) if len(g)>1 else 0.0
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap=argparse.ArgumentParser(description='Independent Paper 1 pipeline: multisensor gated flood segmentation')
    ap.add_argument('--index',help='CSV manifest with event_id, patch_id, split, mask and sensor paths')
    ap.add_argument('--external-index',default=None,help='Optional external CSV with protocol/domain columns for P1/P2')
    ap.add_argument('--adapt',action='store_true',help='Run P2 limited adaptation when P2_train/P2_val/P2_test rows are present')
    ap.add_argument('--config',default='flood_config.yaml'); ap.add_argument('--output',default='outputs_paper1'); ap.add_argument('--device',default=None)
    ap.add_argument('--quick',action='store_true',help='1 epoch, one seed, custom UNet fallback for smoke test')
    a=ap.parse_args(); root=Path(__file__).resolve().parent; cfg=yaml.safe_load((root/a.config).read_text()); out=ensure_dir(root/a.output if not Path(a.output).is_absolute() else a.output)
    if not a.index: raise SystemExit('Provide --index. Run: python prepare_demo.py --root demo_data for a smoke-test dataset.')
    df=pd.read_csv(a.index); audit=audit_event_leakage(df); json_dump(audit,out/'leakage_audit.json')
    if not audit.get('ok',False): raise RuntimeError(f'Leakage audit failed: {audit}')
    dev=str(device_from_arg(a.device)); json_dump({'config':cfg,'versions':package_versions(),'device':dev},out/'run_manifest.json')
    ns,no=fit_normalizers(df,cfg,out)
    tr=make_ds(df[df.split=='train'],ns,no,True,cfg); va=make_ds(df[df.split=='val'],ns,no,False,cfg) if (df.split=='val').any() else None; te=make_ds(df[df.split=='test'],ns,no,False,cfg)
    models=cfg['models']; seeds=cfg['seed_list']; epochs=cfg['epochs']
    if a.quick: models=['unet_custom','early_fusion','gated_fusion']; seeds=[42]; epochs=1
    rows=[]; checkpoints={}
    for m in models:
        for seed in seeds:
            run=ensure_dir(out/'runs'/m/f'seed_{seed}')
            try:
                ck=train_model(m,tr,va,run,seed,epochs,cfg['batch_size'],cfg['learning_rate'],dev,cfg.get('patience',8))
                model,state=load_model_checkpoint(ck,dev); pred=predict_dataset(model,m,te,dev,cfg['batch_size'],run/'predictions')
                r={**pred['metrics'],'model':m,'seed':seed,'checkpoint':str(ck)}; rows.append(r); checkpoints[(m,seed)]=ck
                pd.DataFrame([r]).to_csv(run/'test_metrics.csv',index=False)
            except Exception as e:
                rows.append({'model':m,'seed':seed,'status':'failed','error':repr(e)})
            pd.DataFrame(rows).to_csv(out/'metrics_by_seed.csv',index=False)
    good=[r for r in rows if 'iou' in r]
    if good: aggregate(good).to_csv(out/'model_summary.csv',index=False)

    # Gated fusion ablations using the first seed. Each variant is trained rather than inferred by masking a full model.
    seed=seeds[0]; ablations=[
        ('full',{},'gated_fusion'),('without_s2',{'include_s2':False},'gated_fusion'),('without_dem',{'include_dem':False},'gated_fusion'),
        ('without_indices',{'include_indices':False},'gated_fusion'),('without_learnable_gates',{},'no_gate')]
    ab=[]
    for name,ov,mname in ablations:
        run=ensure_dir(out/'ablation'/name)
        nsv,nov=fit_normalizers(df,cfg,run,ov,suffix='')
        trv=make_ds(df[df.split=='train'],nsv,nov,True,cfg,ov); vav=make_ds(df[df.split=='val'],nsv,nov,False,cfg,ov) if (df.split=='val').any() else None; tev=make_ds(df[df.split=='test'],nsv,nov,False,cfg,ov)
        try:
            ck=train_model(mname,trv,vav,run,seed,epochs,cfg['batch_size'],cfg['learning_rate'],dev,cfg.get('patience',8)); model,_=load_model_checkpoint(ck,dev); pred=predict_dataset(model,mname,tev,dev,cfg['batch_size'])
            ab.append({'variant':name,**pred['metrics']})
        except Exception as e: ab.append({'variant':name,'status':'failed','error':repr(e)})
        pd.DataFrame(ab).to_csv(out/'fusion_ablation.csv',index=False)

    # External validation is optional and uses a separate manifest with protocol/domain columns.
    ext_path=a.external_index or cfg.get('external_index')
    if ext_path:
        edf=pd.read_csv(ext_path); primary=cfg.get('primary_model','gated_fusion'); ck=checkpoints.get((primary,seeds[0]))
        if ck:
            model,_=load_model_checkpoint(ck,dev); erows=[]
            eval_rows=edf[~edf['protocol'].astype(str).isin(['P2_train','P2_val'])].copy() if 'protocol' in edf.columns else edf.copy()
            if 'protocol' not in eval_rows.columns: eval_rows['protocol']='P1'
            if 'domain' not in eval_rows.columns: eval_rows['domain']='external'
            for (protocol,domain),g in eval_rows.groupby(['protocol','domain'],dropna=False):
                ds_ext=make_ds(g,ns,no,False,cfg); pred=predict_dataset(model,primary,ds_ext,dev,cfg['batch_size'],out/'external_predictions'/str(protocol)/str(domain)); erows.append({'protocol':protocol,'domain':domain,**pred['metrics']})
            pd.DataFrame(erows).to_csv(out/'external_validation.csv',index=False)

            adcfg=cfg.get('adaptation',{})
            do_adapt=bool(a.adapt or adcfg.get('enabled',False))
            if do_adapt and 'protocol' in edf.columns:
                tr_ext=edf[edf.protocol.astype(str)=='P2_train']; va_ext=edf[edf.protocol.astype(str)=='P2_val']; te_ext=edf[edf.protocol.astype(str)=='P2_test']
                if len(tr_ext) and len(te_ext):
                    trds=make_ds(tr_ext,ns,no,True,cfg); vads=make_ds(va_ext,ns,no,False,cfg) if len(va_ext) else None
                    ft=finetune_checkpoint(ck,primary,trds,vads,out/'adaptation',seed=seeds[0],epochs=int(adcfg.get('epochs',8)),batch_size=int(adcfg.get('batch_size',cfg['batch_size'])),lr=float(adcfg.get('learning_rate',1e-4)),device=dev,head_only=bool(adcfg.get('head_only',False)),patience=int(adcfg.get('patience',4)))
                    adapted,_=load_model_checkpoint(ft,dev); arows=[]
                    if 'domain' not in te_ext.columns: te_ext=te_ext.assign(domain='external_p2_test')
                    for domain,g in te_ext.groupby('domain',dropna=False):
                        ds_p2=make_ds(g,ns,no,False,cfg); pred=predict_dataset(adapted,primary,ds_p2,dev,cfg['batch_size'],out/'adapted_predictions'/str(domain)); arows.append({'protocol':'P2_test','domain':domain,**pred['metrics'],'checkpoint':str(ft)})
                    pd.DataFrame(arows).to_csv(out/'adapted_external_validation.csv',index=False)
                else:
                    (out/'adaptation_SKIPPED.txt').write_text('P2 adaptation requested but P2_train and/or P2_test rows are absent from external manifest.',encoding='utf-8')
    print(f'Paper 1 outputs written to {out}')

if __name__=='__main__': main()
