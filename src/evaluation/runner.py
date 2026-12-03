import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.common import data_path, save_json, sha256
from src.data.audit import decode_mask
from src.data.splits import assert_independent
from src.evaluation.commercial_metrics import commercial_metrics, classify_impurity_grade
from src.evaluation.regression_metrics import regression_metrics, paired_bootstrap
from src.evaluation.segmentation_metrics import confusion, segmentation_metrics
from src.evaluation.plots import evaluation_plots
from src.inference.pipeline import Pipeline, mask_visuals
from src.data.transforms import preprocess


def evaluate(models_dir,data_root,split,device,output):
    root=Path(models_dir);output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    pipe=Pipeline(root,device);config=pipe.evaluation
    manifest=root/"manifests/dataset_manifest.csv"
    metadata=json.loads((root/"training_metadata.json").read_text())
    if sha256(manifest)!=metadata["manifest_sha256"]:raise ValueError("Manifiesto modificado")
    for relative,digest in metadata["hashes"].items():
        if sha256(data_path(root,relative))!=digest:raise ValueError(f"Artefacto modificado: {relative}")
    frame=pd.read_csv(manifest,dtype={"sample_id":str,"group_id":str});assert_independent(frame[frame.valid.eq(True)])
    selected=frame[frame.split.eq(split)&frame.valid.eq(True)]
    if not len(selected):raise ValueError("Split sin muestras válidas")
    if config["aggregation"]!="mean":raise ValueError("Agregación no implementada")
    baseline=json.loads((root/"baseline.json").read_text())["median_pct"]
    output.mkdir(parents=True,exist_ok=True);rows=[];failures=[];latencies=[]
    classes=pipe.segmenter.classes;cm=np.zeros((len(classes),len(classes)),np.int64)
    for i,row in enumerate(selected.itertuples()):
        result=dict(sample_id=row.sample_id,group_id=row.group_id,image_path=row.image_path,y_true=float(row.impurity_weight_pct),
                    y_pred_baseline=baseline,y_pred_unet_area=np.nan,y_pred_xgboost=np.nan,prediction_status="failed",clipped=False)
        if hasattr(row,"impurity_type"):result["impurity_type"]=row.impurity_type
        began=time.perf_counter()
        try:
            if hasattr(row,"image_sha256") and sha256(data_path(data_root,row.image_path))!=row.image_sha256:raise ValueError("Imagen modificada desde auditoría")
            with Image.open(data_path(data_root,row.image_path)) as im:rgb=np.array(im.convert("RGB"))
            pred,image,mask,valid=pipe.predict(rgb)
            result.update(y_pred_unet_area=pred["area_weight_pct"],y_pred_xgboost=pred["xgboost_weight_pct"],prediction_status="ok",clipped=pred["clipped"])
            with Image.open(data_path(data_root,row.mask_path)) as im:truth=decode_mask(np.array(im.convert("RGB")),classes)
            _,target,_,_=preprocess(rgb,truth,size=pipe.segmenter.config["image_size"],mean=pipe.segmenter.config["mean"],std=pipe.segmenter.config["std"])
            cm+=confusion(target,mask,len(classes))
            if i<12:
                colored,overlay=mask_visuals(image,mask,valid,classes)
                import matplotlib.pyplot as plt
                fig,axes=plt.subplots(1,5,figsize=(18,4))
                safe_target=target.copy();safe_target[safe_target==255]=0
                palette=np.array([c["color"] for c in classes],np.uint8)
                for ax,pic,title in zip(axes,[image,palette[safe_target],colored,overlay,(mask!=target)&valid],["RGB","Real","Predicha","Overlay","Error"]):ax.imshow(pic);ax.set_title(title);ax.axis("off")
                from src.evaluation.plots import finish
                finish(fig,output/f"figures/segmentation_{row.sample_id}.png")
        except (ValueError,OSError,RuntimeError) as e:
            failures.append(dict(sample_id=row.sample_id,group_id=row.group_id,error=str(e)))
        latencies.append(dict(sample_id=row.sample_id,seconds=time.perf_counter()-began,status=result["prediction_status"]))
        rows.append(result)
    predictions=pd.DataFrame(rows)
    columns=["y_pred_baseline","y_pred_unet_area","y_pred_xgboost"]
    for col in columns:
        suffix={"y_pred_baseline":"baseline","y_pred_unet_area":"unet","y_pred_xgboost":"xgboost"}[col]
        predictions[f"absolute_error_{suffix}"]=abs(predictions[col]-predictions.y_true)
        predictions[f"predicted_grade_{suffix}"]=[classify_impurity_grade(v,config["thresholds"]) if np.isfinite(v) else None for v in predictions[col]]
    predictions["true_impurity_grade"]=[classify_impurity_grade(v,config["thresholds"]) for v in predictions.y_true]
    predictions.to_csv(output/"predictions.csv",index=False)
    # Primary metrics: one observation per physical/dependence group; all views must succeed.
    for _,g in predictions.groupby("group_id"):
        if g.y_true.max()-g.y_true.min()>1e-6:raise ValueError("Un grupo contiene targets diferentes: definir agregación física antes de evaluar")
    grouped=predictions.groupby("group_id")[["y_true",*columns]].mean()
    for col in columns:
        complete=predictions.groupby("group_id")[col].apply(lambda s:s.notna().all())
        grouped.loc[~complete,col]=np.nan
    grouped=grouped.reset_index();grouped.to_csv(output/"predictions_by_group.csv",index=False)
    metrics={};commercial={}
    for col in columns:
        metrics[col]=regression_metrics(grouped.y_true,grouped[col]);ok=grouped[col].notna()
        commercial[col]=commercial_metrics(grouped.loc[ok,"y_true"],grouped.loc[ok,col],config["thresholds"]) if ok.any() else dict(confusion_matrix=np.zeros((4,4),int).tolist(),recall=[0]*4)
        commercial[col]["coverage_pct"]=metrics[col]["coverage_pct"]
        commercial[col]["concordance_all_groups_pct"]=100*sum(classify_impurity_grade(y,config["thresholds"])==classify_impurity_grade(p,config["thresholds"]) for y,p in zip(grouped.loc[ok,"y_true"],grouped.loc[ok,col]))/len(grouped)
    save_json(output/"metrics_summary.json",metrics)
    pd.DataFrame(metrics).T.rename_axis("model").to_csv(output/"metrics_summary.csv")
    pd.DataFrame(commercial).T.rename_axis("model").to_csv(output/"commercial_metrics.csv")
    seg=segmentation_metrics(cm)
    pd.DataFrame({"class":[c["name"] for c in classes],**{k:seg[k] for k in ["iou","dice","precision","recall"]}}).to_csv(output/"segmentation_metrics.csv",index=False)
    save_json(output/"segmentation_summary.json",{k:v for k,v in seg.items() if k not in ["iou","dice","precision","recall"]})
    pd.DataFrame(paired_bootstrap(grouped,columns,config)).to_csv(output/"confidence_intervals.csv",index=False)
    pd.DataFrame(failures,columns=["sample_id","group_id","error"]).to_csv(output/"technical_failures.csv",index=False)
    latency=pd.DataFrame(latencies);latency.to_csv(output/"latency_metrics.csv",index=False)
    save_json(output/"cost_metrics.json",{"device":str(pipe.segmenter.device),"mean_latency_seconds":float(latency.seconds.mean()),"p95_latency_seconds":float(latency.seconds.quantile(.95)),"model_bytes":sum((root/p).stat().st_size for p in ["unet/best_model.pt","xgboost/xgboost_model.json"]),"clipped_predictions":int(predictions.clipped.sum())})
    by_concentration=[];boundary=[]
    for name,g in grouped.groupby(pd.cut(grouped.y_true,config["concentration_bins"],include_lowest=True),observed=False):
        for col in columns:by_concentration.append(dict(interval=str(name),model=col,**regression_metrics(g.y_true,g[col])))
    pd.DataFrame(by_concentration).to_csv(output/"metrics_by_concentration.csv",index=False)
    for t in config["thresholds"]:
        for w in config["boundary_windows"]:
            g=grouped[abs(grouped.y_true-t)<=w]
            for col in columns:boundary.append(dict(threshold=t,window_pp=w,model=col,**regression_metrics(g.y_true,g[col])))
    pd.DataFrame(boundary).to_csv(output/"boundary_metrics.csv",index=False)
    if "impurity_type" in predictions:
        types=predictions.groupby("group_id").impurity_type.first()
        typed=grouped.merge(types,on="group_id");records=[]
        for name,g in typed.groupby("impurity_type"):
            for col in columns:records.append(dict(impurity_type=name,model=col,**regression_metrics(g.y_true,g[col])))
        pd.DataFrame(records).to_csv(output/"metrics_by_impurity_type.csv",index=False)
    else:pd.DataFrame(columns=["impurity_type","model","n","mae_pp"]).to_csv(output/"metrics_by_impurity_type.csv",index=False)
    evaluation_plots(grouped,columns,metrics,commercial,config,output/"figures")
    text=["# Evaluación de modelos congelados", "", f"Split: {split}. Imágenes: {len(predictions)}. Grupos: {len(grouped)}.",
          "", "Errores en puntos porcentuales; agregación media por grupo y bootstrap agrupado pareado.",
          "Fallos técnicos se excluyen de errores y se mantienen en el denominador de cobertura.",
          "Grupos con una vista fallida se consideran fallidos para ese modelo.",
          "", "Límites de materias extrañas provisionales: no determinan el grado comercial integral.",
          "La curva de revisión manual es descriptiva; no calibra márgenes con test.",
          "metrics_by_impurity_type.csv queda vacío si no hay etiquetas de tipo disponibles.",
          "", "Resultados:", ""]
    for name,values in metrics.items():text.append(f"- {name}: MAE {values.get('mae_pp')} pp; cobertura {values['coverage_pct']}%.")
    text.extend(["", "No puede afirmarse aptitud comercial cuando faltan muestras cerca de los límites.",
                 "La independencia física depende de los metadatos; consultar manifests/dataset_audit.json."])
    (output/"evaluation_report.md").write_text("\n".join(text),encoding="utf-8")
    return metrics
