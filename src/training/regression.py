import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from xgboost import XGBRegressor

from src.common import save_json, sha256
from src.evaluation.regression_metrics import regression_metrics


METADATA={"sample_id","group_id","fold","impurity_weight_pct","prediction_status"}


def train_regression(oof_path,validation_path,manifest,config,output,unet_dir,manifest_hash):
    oof_path,validation_path=Path(oof_path),Path(validation_path)
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    provenance=json.loads((oof_path.parent/"oof_provenance.json").read_text())
    val_provenance=json.loads(validation_path.with_suffix(".provenance.json").read_text())
    if provenance.get("source")!="three_grouped_out_of_fold_models" or provenance["manifest_sha256"]!=manifest_hash or provenance["features_sha256"]!=sha256(oof_path):
        raise ValueError("Características OOF sin procedencia verificable")
    if val_provenance.get("manifest_sha256")!=manifest_hash or val_provenance["model_sha256"]!=sha256(Path(unet_dir)/"best_model.pt") or val_provenance["features_sha256"]!=sha256(validation_path):
        raise ValueError("Características validation no corresponden al modelo final/manifiesto")
    tr,va=pd.read_parquet(oof_path),pd.read_parquet(validation_path)
    final_config=json.loads((Path(unet_dir)/"training_metadata.json").read_text())["config"]
    for key in ["image_size","mean","std","texture","input_channels","encoder_channels","bottleneck_channels"]:
        if provenance["config"][key]!=final_config[key]:raise ValueError("Preprocesamiento/arquitectura OOF diferente de U-Net final")
    if sorted(tr.fold.unique())!=[0,1,2]:raise ValueError("OOF requiere tres folds")
    for fold in range(3):
        fp=json.loads((oof_path.parent/f"fold_{fold}_features.provenance.json").read_text())
        groups=set(tr.loc[tr.fold.eq(fold),"group_id"])
        if groups!=set(fp["held_groups"]) or groups&set(fp["train_groups"]):raise ValueError("Fuga o grupos OOF inconsistentes")
    for frame,split in [(tr,"train"),(va,"validation")]:
        expected=manifest[manifest.split.eq(split)&manifest.valid.eq(True)]
        if frame.sample_id.duplicated().any() or set(frame.sample_id)!=set(expected.sample_id):raise ValueError("IDs de características no coinciden")
        joined=frame.merge(expected[["sample_id","group_id","impurity_weight_pct"]],on="sample_id",suffixes=("","_manifest"),validate="one_to_one")
        if not (joined.group_id==joined.group_id_manifest).all() or not np.allclose(joined.impurity_weight_pct,joined.impurity_weight_pct_manifest):raise ValueError("Grupos o targets modificados")
    if set(tr.group_id)&set(va.group_id):raise ValueError("Fuga entre train y validation")
    names=sorted(set(tr.columns)-METADATA)
    if set(names)!=set(va.columns)-METADATA:raise ValueError("Esquemas OOF/validation diferentes")
    if any(not (n.startswith("class_") or n in {"foreground_fraction","area_impurity_pct"}) for n in names):raise ValueError("Predictor no visual")
    good_tr=tr.prediction_status.eq("ok");good_va=va.prediction_status.eq("ok")
    x=tr.loc[good_tr,names];y=tr.loc[good_tr,"impurity_weight_pct"]
    vx=va.loc[good_va,names];vy=va.loc[good_va,"impurity_weight_pct"]
    if len(x)<3 or not len(vx):raise ValueError("Datos válidos insuficientes")
    params={k:v for k,v in config.items() if k!="candidate_depths"};best=None;history=[]
    for depth in config.get("candidate_depths",[config["max_depth"]]):
        logging.info("XGBoost CPU: max_depth=%s, train=%s, validation=%s",depth,len(x),len(vx))
        settings=dict(params,max_depth=depth);model=XGBRegressor(**settings)
        model.fit(x,y,eval_set=[(vx,vy)],verbose=25)
        raw=model.predict(vx);pred=np.clip(raw,0,100);mae=float(np.abs(vy-pred).mean())
        history.append(dict(max_depth=depth,validation_mae_pp=mae,best_iteration=model.best_iteration,clipped=int((raw!=pred).sum())))
        logging.info("max_depth=%s validation_MAE=%.6f pp best_iteration=%s",depth,mae,model.best_iteration)
        if best is None or mae<best[0]:best=mae,model,settings
    output.mkdir(parents=True,exist_ok=True);model=best[1];model.save_model(output/"xgboost_model.json")
    (output/"xgboost_config.yaml").write_text(yaml.safe_dump(best[2]),encoding="utf-8")
    save_json(output/"feature_schema.json",{"names":names,"missing":"NaN handled natively by XGBoost","texture":val_provenance.get("texture",True)})
    save_json(output/"training_metadata.json",{"manifest_sha256":manifest_hash,"unet_sha256":val_provenance["model_sha256"],"oof_features_sha256":sha256(oof_path),"validation_features_sha256":sha256(validation_path),"train_technical_failures":int((~good_tr).sum()),"validation_technical_failures":int((~good_va).sum()),"validation_clipped":history[np.argmin([r['validation_mae_pp'] for r in history])]["clipped"]})
    pd.DataFrame(history).to_csv(output/"search_history.csv",index=False)
    pd.DataFrame(model.evals_result()["validation_0"]).rename_axis("iteration").to_csv(output/"training_history.csv")
    importance=pd.DataFrame({"feature":names,"importance":model.feature_importances_}).sort_values("importance",ascending=False)
    importance.to_csv(output/"feature_importance.csv",index=False)
    from src.evaluation.plots import feature_importance_plot
    feature_importance_plot(importance,output/"feature_importance.png")
    return model
