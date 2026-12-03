import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common import save_json, sha256


def export_artifacts(unet,xgboost,manifests,evaluation,output):
    unet,xgboost,manifests,output=map(Path,[unet,xgboost,manifests,output])
    required={"unet":["best_model.pt","model_config.yaml","preprocessing_config.json","class_mapping.json","training_history.csv","training_metadata.json"],
              "xgboost":["xgboost_model.json","xgboost_config.yaml","feature_schema.json","feature_importance.csv","training_history.csv","training_metadata.json"],
              "manifests":["dataset_manifest.csv","fold_manifest.csv","dataset_audit.json"]}
    sources={"unet":unet,"xgboost":xgboost,"manifests":manifests}
    for key,files in required.items():
        for name in files:
            if not (sources[key]/name).is_file():raise FileNotFoundError(sources[key]/name)
    manifest_hash=sha256(manifests/"dataset_manifest.csv")
    xmeta=json.loads((xgboost/"training_metadata.json").read_text())
    umeta=json.loads((unet/"training_metadata.json").read_text())
    if xmeta["manifest_sha256"]!=manifest_hash or xmeta["unet_sha256"]!=sha256(unet/"best_model.pt") or umeta["manifest_sha256"]!=manifest_hash or umeta["fixed_epochs"] is not None:
        raise ValueError("Modelos y manifiesto no corresponden al mismo experimento")
    if output.exists() or output.with_suffix(".zip").exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    for key,files in required.items():
        (output/key).mkdir()
        for name in files:shutil.copy2(sources[key]/name,output/key/name)
    frame=pd.read_csv(manifests/"dataset_manifest.csv",dtype={"sample_id":str,"group_id":str})
    train=frame[frame.split.eq("train")&frame.valid.eq(True)]
    validation=frame[frame.split.eq("validation")&frame.valid.eq(True)]
    if set(umeta["training_ids"])!=set(train.sample_id) or set(umeta["validation_ids"])!=set(validation.sample_id):
        raise ValueError("La U-Net final debe usar todo training y seleccionar con validation")
    save_json(output/"baseline.json",{"median_pct":float(train.impurity_weight_pct.median()),"source":"train_only"})
    shutil.copy2(evaluation,output/"evaluation_config.yaml")
    versions={d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    (output/"requirements-lock.txt").write_text("\n".join(f"{k}=={v}" for k,v in sorted(versions.items())),encoding="utf-8")
    import torch
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    audit=json.loads((manifests/"dataset_audit.json").read_text())
    save_json(output/"training_metadata.json",dict(exported_utc=datetime.now(timezone.utc).isoformat(),commit=commit,
              python=sys.version,platform=platform.platform(),hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor(),
              manifest_sha256=manifest_hash,seed=umeta["config"]["seed"],dataset_version="local partial copy; upstream version unknown",
              dataset_limitations=audit,dependencies=versions,
              hashes={p.relative_to(output).as_posix():sha256(p) for p in output.rglob("*") if p.is_file()}))
    (output/"README.md").write_text("Paquete congelado de U-Net + XGBoost. No incluye datos.\n"
        "Extraer en models/trained y ejecutar scripts/evaluate_models.py siguiendo docs/training.md.\n"
        "Los límites comerciales son provisionales; revisar dataset_audit.json.\n"
        "requirements-lock.txt registra el entorno de origen, incluso paquetes específicos de Colab.\n"
        "Para CPU usar requirements.txt del repositorio y las versiones relevantes del lock.\n",encoding="utf-8")
    # Archive contains a single top-level directory named trained_models, regardless of output name.
    import zipfile
    archive=output.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
        for p in output.rglob("*"):
            if p.is_file():z.write(p,Path("trained_models")/p.relative_to(output))
    return archive
