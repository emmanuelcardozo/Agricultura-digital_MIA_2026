"""Shared command implementation. Scripts remain thin portable entry points."""
import argparse
import json
import logging
from pathlib import Path


def parser_for(command):
    p=argparse.ArgumentParser(description=f"Wheat impurity: {command}")
    if command=="audit_dataset":
        p.add_argument("--config",default="configs/dataset.yaml");p.add_argument("--output-dir",default="data/manifests")
    elif command=="prepare_dataset":
        p.add_argument("--manifest",default="data/manifests/dataset_manifest.csv");p.add_argument("--seed",type=int,default=42)
    elif command in {"train_unet","generate_oof_features","extract_features","train_xgboost"}:
        p.add_argument("--manifest",default="data/manifests/dataset_manifest.csv")
        p.add_argument("--data-root",default="data/Wheat_images_with_impurity")
        p.add_argument("--config",default="configs/xgboost.yaml" if command=="train_xgboost" else "configs/unet.yaml")
        p.add_argument("--class-mapping",default="data/manifests/class_mapping.json")
        p.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
        p.add_argument("--output-dir",required=True)
        if command in {"train_unet","generate_oof_features"}:
            p.add_argument("--resume",action="store_true");p.add_argument("--batch-size",type=int);p.add_argument("--epochs",type=int)
        if command=="generate_oof_features":p.add_argument("--fold-manifest",default="data/manifests/fold_manifest.csv")
        if command in {"extract_features","train_xgboost"}:p.add_argument("--unet-dir",required=True)
        if command=="extract_features":p.add_argument("--split",choices=["validation"],default="validation")
        if command=="train_xgboost":
            p.add_argument("--oof-features",required=True);p.add_argument("--validation-features",required=True)
    elif command=="export_artifacts":
        for name in ["unet-dir","xgboost-dir"]:p.add_argument("--"+name,required=True)
        p.add_argument("--manifests-dir",default="data/manifests");p.add_argument("--evaluation-config",default="configs/evaluation.yaml")
        p.add_argument("--output-dir",default="models/trained_models")
    elif command=="evaluate_models":
        p.add_argument("--models-dir",default="models/trained");p.add_argument("--data-root",default="data/Wheat_images_with_impurity")
        p.add_argument("--split",choices=["validation","test"],default="test");p.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
        p.add_argument("--output-dir",default="outputs/evaluation")
    elif command=="predict":
        p.add_argument("--image",required=True,help="Imagen o directorio de imágenes")
        p.add_argument("--models-dir",default="models/trained");p.add_argument("--output-dir",default="outputs/inference")
        p.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    else:raise ValueError(command)
    return p


def read_manifest(path):
    import pandas as pd
    frame=pd.read_csv(path,dtype={"sample_id":str,"group_id":str})
    required={"sample_id","group_id","image_path","mask_path","impurity_weight_pct","split","valid","exclusion_reason"}
    if not required.issubset(frame.columns):raise ValueError("Manifiesto incompleto")
    if frame.sample_id.duplicated().any():raise ValueError("sample_id duplicado")
    return frame


def main(command):
    args=parser_for(command).parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    from src.common import load_config, save_json, sha256
    if command=="audit_dataset":
        from src.data.audit import audit
        print(json.dumps(audit(load_config(args.config),args.output_dir),ensure_ascii=False,indent=2))
    elif command=="prepare_dataset":
        from src.data.splits import prepare
        from src.data.splits import assert_independent
        path=Path(args.manifest);frame=read_manifest(path);lock=path.parent/"split_lock.json"
        if lock.exists():raise FileExistsError("Particiones congeladas: no regenerar")
        if frame.split.notna().any():raise ValueError("Manifiesto ya tiene particiones")
        frame,folds=prepare(frame,args.seed)
        frame.to_csv(path,index=False);folds.to_csv(path.parent/"fold_manifest.csv",index=False)
        save_json(lock,{"seed":args.seed,"manifest_sha256":sha256(path),"fold_manifest_sha256":sha256(path.parent/"fold_manifest.csv"),"counts":frame[frame.valid.eq(True)].split.value_counts().to_dict()})
        print(frame.split.value_counts().to_string())
    elif command in {"train_unet","generate_oof_features","extract_features","train_xgboost"}:
        from src.data.splits import assert_independent
        frame=read_manifest(args.manifest);path=Path(args.manifest)
        lock=json.loads((path.parent/"split_lock.json").read_text())
        if lock["manifest_sha256"]!=sha256(path):raise ValueError("Manifiesto modificado después de congelar splits")
        assert_independent(frame[frame.valid.eq(True)])
        mapping=json.loads(Path(args.class_mapping).read_text())
        if not mapping.get("verified",False):raise ValueError("Mapeo de clases no auditado")
        classes=mapping["classes"];config=load_config(args.config)
        if command in {"train_unet","generate_oof_features"}:
            if args.batch_size is not None:config["batch_size"]=args.batch_size
            if args.epochs is not None:config["oof_epochs" if command=="generate_oof_features" else "max_epochs"]=args.epochs
        good=frame[frame.valid.eq(True)]
        if command=="train_unet":
            from src.training.segmentation import train_segmentation
            train_segmentation(good[good.split.eq("train")],good[good.split.eq("validation")],args.data_root,classes,config,args.output_dir,args.device,args.resume,manifest_hash=sha256(path))
        elif command=="generate_oof_features":
            import pandas as pd
            from src.training.oof import generate_oof
            if sha256(args.fold_manifest)!=lock["fold_manifest_sha256"]:raise ValueError("Folds modificados")
            folds=pd.read_csv(args.fold_manifest,dtype={"sample_id":str,"group_id":str})
            generate_oof(good,folds,args.data_root,classes,config,args.output_dir,args.device,args.resume,sha256(path))
        elif command=="extract_features":
            from src.training.oof import extract_frame
            extract_frame(good[good.split.eq("validation")],args.data_root,args.unet_dir,Path(args.output_dir)/"validation_features.parquet",args.device,{"manifest_sha256":sha256(path),"split":"validation"})
        else:
            from src.training.regression import train_regression
            train_regression(args.oof_features,args.validation_features,frame,config,args.output_dir,args.unet_dir,sha256(path))
    elif command=="export_artifacts":
        from src.training.export import export_artifacts
        print(export_artifacts(args.unet_dir,args.xgboost_dir,args.manifests_dir,args.evaluation_config,args.output_dir))
    elif command=="evaluate_models":
        from src.evaluation.runner import evaluate
        print(json.dumps(evaluate(args.models_dir,args.data_root,args.split,args.device,args.output_dir),indent=2))
    elif command=="predict":
        import numpy as np
        from PIL import Image
        from src.inference.pipeline import Pipeline, mask_visuals
        out=Path(args.output_dir)
        if out.exists() and any(out.iterdir()):raise FileExistsError(out)
        pipeline=Pipeline(args.models_dir,args.device)
        source=Path(args.image)
        images=sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}) if source.is_dir() else [source]
        out.mkdir(parents=True,exist_ok=True)
        for i,path in enumerate(images):
            prefix=f"{i:04d}_{path.stem}"
            try:
                with Image.open(path) as im:rgb=np.array(im.convert("RGB"))
                result,image,mask,valid=pipeline.predict(rgb)
                colored,overlay=mask_visuals(image,mask,valid,pipeline.segmenter.classes)
                Image.fromarray(colored).save(out/f"{prefix}_mask.png")
                ids=mask.astype(np.uint8);ids[~valid]=255
                Image.fromarray(ids).save(out/f"{prefix}_class_ids.png")
                Image.fromarray(overlay).save(out/f"{prefix}_overlay.png")
            except (ValueError,OSError,RuntimeError) as e:result={"status":"failed","error":str(e)}
            save_json(out/f"{prefix}_result.json",result)
            print(path.name,result)
