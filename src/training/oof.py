import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from src.common import data_path, save_json, sha256
from src.data.splits import assert_independent
from src.inference.pipeline import Segmenter
from src.training.segmentation import train_segmentation


def extract_frame(frame,root,model_dir,output,device="auto",provenance=None):
    """Only predicted segmentations are passed to the feature extractor."""
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    segmenter=Segmenter(model_dir,device);rows=[]
    logging.info("Extrayendo características predichas: %s imágenes; salida=%s",len(frame),output)
    for row in tqdm(frame.itertuples(),total=len(frame),desc="Características predichas"):
        base={"sample_id":row.sample_id,"group_id":row.group_id,"impurity_weight_pct":float(row.impurity_weight_pct)}
        with Image.open(data_path(root,row.image_path)) as im:rgb=np.array(im.convert("RGB"))
        try:
            features,*_=segmenter.features(rgb,allow_empty=True)
            base.update(features,prediction_status="ok" if np.isfinite(features["area_impurity_pct"]) else "zero_foreground")
        except ValueError as e:
            if "zero_foreground" not in str(e):raise
            base["prediction_status"]=str(e)
        rows.append(base)
    features=pd.DataFrame(rows);output.parent.mkdir(parents=True,exist_ok=True)
    features.to_parquet(output,index=False)
    save_json(output.with_suffix(".provenance.json"),dict(provenance or {},
              model_sha256=sha256(Path(model_dir)/"best_model.pt"),features_sha256=sha256(output),
              sample_ids=frame.sample_id.tolist(),source="predicted_masks_only",texture=segmenter.config.get("texture",True)))
    return features


def generate_oof(manifest,fold_manifest,root,classes,config,output,device="auto",resume=False,manifest_hash=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/"oof_features.parquet").exists():raise FileExistsError("OOF terminado: usar otro output-dir")
    tr=manifest[manifest.split.eq("train") & manifest.valid.eq(True)].copy()
    folds=fold_manifest
    if folds.sample_id.duplicated().any() or set(folds.sample_id)!=set(tr.sample_id):raise ValueError("fold_manifest no coincide con training")
    if not folds.set_index("sample_id").group_id.sort_index().equals(tr.set_index("sample_id").group_id.sort_index()):
        raise ValueError("Grupos del fold_manifest no coinciden con training")
    frame=tr.merge(folds[["sample_id","fold"]],on="sample_id",validate="one_to_one")
    assert_independent(frame,"fold")
    if sorted(frame.fold.unique())!=[0,1,2]:raise ValueError("Se requieren exactamente tres folds")
    records=[]
    for f in range(3):
        fit=frame[frame.fold.ne(f)];held=frame[frame.fold.eq(f)]
        logging.info("OOF fold=%s/3 train=%s held=%s",f+1,len(fit),len(held))
        assert not set(fit.group_id)&set(held.group_id)
        folder=output/f"fold_{f}";features_path=output/f"fold_{f}_features.parquet"
        provenance={"manifest_sha256":manifest_hash,"fold":f,"train_groups":sorted(set(fit.group_id)),"held_groups":sorted(set(held.group_id)),"config":config}
        if features_path.exists() and resume:
            logging.info("Reutilizando características terminadas del fold %s",f)
            old=json.loads(features_path.with_suffix(".provenance.json").read_text())
            if any(old.get(k)!=v for k,v in provenance.items()) or old["features_sha256"]!=sha256(features_path):
                raise ValueError("OOF cache incompatible")
            features=pd.read_parquet(features_path)
        else:
            train_segmentation(fit,fit.iloc[:0],root,classes,config,folder,device,
                               resume=resume and (folder/"last_model.pt").exists(),fixed_epochs=config["oof_epochs"],manifest_hash=manifest_hash)
            features=extract_frame(held,root,folder,features_path,device,provenance)
        features["fold"]=f;records.append(features)
    oof=pd.concat(records,ignore_index=True)
    if oof.sample_id.duplicated().any() or set(oof.sample_id)!=set(tr.sample_id):raise ValueError("Cobertura OOF incorrecta")
    oof.to_parquet(output/"oof_features.parquet",index=False)
    oof[["sample_id","group_id","fold","impurity_weight_pct","area_impurity_pct","prediction_status"]].to_csv(output/"oof_predictions.csv",index=False)
    folds.to_csv(output/"fold_manifest.csv",index=False)
    save_json(output/"oof_provenance.json",{"manifest_sha256":manifest_hash,"features_sha256":sha256(output/"oof_features.parquet"),"folds_sha256":sha256(output/"fold_manifest.csv"),"source":"three_grouped_out_of_fold_models","config":config})
    return oof
