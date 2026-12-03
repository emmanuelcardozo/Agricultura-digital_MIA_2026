"""All images/labels here are SYNTHETIC, solely for software verification."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.common import data_path, load_config, save_json, sha256
from src.data.audit import decode_mask, weight_percentage
from src.data.splits import prepare, assert_independent
from src.data.transforms import preprocess
from src.evaluation.commercial_metrics import classify_impurity_grade, commercial_metrics
from src.evaluation.regression_metrics import regression_metrics, paired_bootstrap
from src.features.extractor import area_percentage, extract_features, ordered_features
from src.models.unet import UNet
from src.training.losses import CEDiceLoss

CLASSES=[dict(id=0,name="Background",color=[0,0,0],role="background"),dict(id=1,name="Wheat",color=[70,70,70],role="wheat"),dict(id=2,name="Straw",color=[128,64,128],role="impurity")]


@pytest.fixture
def synthetic():
    mask=np.zeros((24,40),np.int64);mask[4:20,4:24]=1;mask[4:20,24:36]=2
    rgb=np.full((*mask.shape,3),128,np.uint8)
    return rgb,mask,np.ones(mask.shape,bool)


def test_units_and_mapping():
    assert weight_percentage(.25,"fraction")==25
    assert weight_percentage(.25,"percent")==.25
    for value in [float("nan"),-1,1.1]:
        with pytest.raises(ValueError):weight_percentage(value,"fraction")
    colors=np.array([[c["color"] for c in CLASSES]],np.uint8)
    assert decode_mask(colors,CLASSES).tolist()==[[0,1,2]]
    with pytest.raises(ValueError):decode_mask(np.ones((2,2,3),np.uint8),CLASSES)


def test_area_padding_and_background(synthetic):
    rgb,mask,valid=synthetic
    assert area_percentage(mask,valid,CLASSES)==37.5
    valid[:,24:]=False
    assert area_percentage(mask,valid,CLASSES)==0
    with pytest.raises(ValueError,match="zero_foreground"):area_percentage(np.zeros_like(mask),valid,CLASSES)


def test_transforms_and_features(synthetic):
    rgb,mask,valid=synthetic
    x,target,v,image=preprocess(rgb,mask,size=64)
    assert x.shape==(3,64,64) and (target[~v]==255).all()
    assert set(np.unique(target))=={0,1,2,255}
    features=extract_features(rgb,mask,valid,CLASSES,True)
    assert features["area_impurity_pct"]==37.5
    order=sorted(features)
    assert np.allclose(ordered_features(features,order),[features[k] for k in order],equal_nan=True)
    with pytest.raises(ValueError):ordered_features(features,order[:-1])
    mask[mask==2]=1
    features=extract_features(rgb,mask,valid,CLASSES)
    assert np.isnan(features["class_2_rgb_0_mean"]) and features["class_2_components"]==0
    # GLCM must ignore pairs outside the semantic region.
    assert np.isnan(features["class_2_glcm_contrast"])


def test_metrics():
    m=regression_metrics([0,1,2],[0,2,4])
    assert m["mae_pp"]==1 and m["rmse_pp"]==pytest.approx(np.sqrt(5/3))
    assert regression_metrics([0,1],[np.nan,1])["coverage_pct"]==50
    assert regression_metrics([0,0],[0,0])["r2"] is None
    for value,grade in [(0,1),(.2,1),(.200001,2),(.8,2),(.800001,3),(1.5,3),(1.500001,4),(100,4)]:
        assert classify_impurity_grade(value)==grade
    with pytest.raises(ValueError):classify_impurity_grade(np.nan)
    assert commercial_metrics([0,.5,1,2],[0,.5,1,2])["concordance_pct"]==100


def test_group_splits_and_oof():
    df=pd.DataFrame([dict(sample_id=f"s{i}_{j}",group_id=f"g{i}",image_sha256=f"h{i}_{j}",valid=True,impurity_weight_pct=i,split="") for i in range(30) for j in range(2)])
    result,folds=prepare(df)
    assert_independent(result);assert_independent(folds,"fold")
    assert set(folds.sample_id)==set(result[result.split.eq("train")].sample_id)
    again,again_folds=prepare(df)
    pd.testing.assert_frame_equal(result,again);pd.testing.assert_frame_equal(folds,again_folds)
    result.loc[1,"split"]="test" if result.loc[0,"split"]!="test" else "train"
    with pytest.raises(ValueError):assert_independent(result)


def test_model_cpu_save_load_and_loss(tmp_path):
    torch.set_num_threads(2)
    cfg=dict(num_classes=3,input_channels=3,encoder_channels=[4,8],bottleneck_channels=16)
    model=UNet(**cfg).eval();x=torch.rand(2,3,32,32)
    y=torch.ones(2,32,32,dtype=torch.long);y[:,:4]=255
    out=model(x);loss=CEDiceLoss(torch.ones(3))(out,y)
    assert torch.isfinite(loss);loss.backward()
    path=tmp_path/"model.pt";torch.save({"state_dict":model.state_dict()},path)
    other=UNet(**cfg).eval();other.load_state_dict(torch.load(path,weights_only=True)["state_dict"])
    assert torch.allclose(model(x),other(x))


def test_portable_paths(tmp_path):
    assert data_path(tmp_path,"a\\b.png")==tmp_path/"a"/"b.png"
    for path in ["../escape","C:\\private\\x","/absolute"]:
        with pytest.raises(ValueError):data_path(tmp_path,path)


def test_paired_bootstrap():
    df=pd.DataFrame({"y_true":[0,.5,2],"a":[0,.5,2],"b":[0,.5,2]})
    result=paired_bootstrap(df,["a","b"],{"seed":42,"bootstrap_samples":20,"thresholds":[.2,.8,1.5]})
    a={r["metric"]:(r["lower_95"],r["upper_95"]) for r in result if r["model"]=="a"}
    b={r["metric"]:(r["lower_95"],r["upper_95"]) for r in result if r["model"]=="b"}
    assert a==b


@pytest.mark.parametrize("problem",["missing_mask","wrong_shape","missing_rate","ok"])
def test_audit_correspondence(tmp_path,problem):
    from src.data.audit import audit
    root=tmp_path/"data"
    for name in ["images","masks","rates"]:(root/name).mkdir(parents=True)
    rgb=np.full((20,20,3),120,np.uint8)
    mask=np.zeros((20,20,3),np.uint8);mask[2:18,1:10]=CLASSES[1]["color"];mask[2:18,10:19]=CLASSES[2]["color"]
    Image.fromarray(rgb).save(root/"images/a.jpg")
    if problem!="missing_mask":Image.fromarray(mask[:10] if problem=="wrong_shape" else mask).save(root/"masks/a.png")
    if problem!="missing_rate":(root/"rates/a.txt").write_text("0.1")
    save_json(root/"images/a.json",{"imagePath":"a.jpg","imageHeight":20,"imageWidth":20,"shapes":[
        {"label":"Wheat","shape_type":"polygon","points":[[1,2],[9,2],[9,17],[1,17]]},
        {"label":"Straw","shape_type":"polygon","points":[[10,2],[18,2],[18,17],[10,17]]}]})
    cfg=dict(data_root=str(root),images="images",masks="masks",rates="rates",classes=CLASSES,rate_units="fraction",rate_evidence="SYNTHETIC")
    report=audit(cfg,tmp_path/"audit")
    assert report["valid_count"]==(1 if problem=="ok" else 0)
    if problem=="ok":assert report["target_range_pct"]==[10.,10.]


def test_empty_feature_schema(synthetic):
    rgb,mask,valid=synthetic
    good=extract_features(rgb,mask,valid,CLASSES)
    mask[:]=0
    failed=extract_features(rgb,mask,valid,CLASSES,allow_empty=True)
    assert set(good)==set(failed) and np.isnan(failed["area_impurity_pct"])


def test_empty_segmentation_metrics():
    from src.evaluation.segmentation_metrics import segmentation_metrics
    metrics=segmentation_metrics(np.zeros((3,3),np.int64))
    assert metrics["mean_dice"] is None and metrics["pixel_accuracy"] is None


def test_synthetic_full_flow(tmp_path):
    """Tiny CPU smoke: final U-Net, 3 OOF models, XGB, ZIP, import, evaluation."""
    torch.set_num_threads(2)
    from src.training.segmentation import train_segmentation
    from src.training.oof import generate_oof, extract_frame
    from src.training.regression import train_regression
    from src.training.export import export_artifacts
    from src.evaluation.runner import evaluate
    from src.inference.pipeline import Pipeline
    root=tmp_path/"SYNTHETIC_ONLY";root.mkdir()
    rows=[]
    for i in range(20):
        rgb=np.zeros((32,32,3),np.uint8);rgb[:]=[100+i*2,150,60]
        mask=np.ones((32,32),np.int64);mask[:4]=0;mask[8:24,10:10+1+i%10]=2
        rgb[mask==2]=[190,60,90]
        Image.fromarray(rgb).save(root/f"{i}.png")
        Image.fromarray(np.array([c['color'] for c in CLASSES],np.uint8)[mask]).save(root/f"{i}_mask.png")
        rows.append(dict(sample_id=str(i),group_id=f"s{i}",image_path=f"{i}.png",mask_path=f"{i}_mask.png",impurity_weight_pct=float(5+i),split="",valid=True,exclusion_reason=""))
    frame,folds=prepare(pd.DataFrame(rows));manifests=root/"manifests";manifests.mkdir()
    frame.to_csv(manifests/"dataset_manifest.csv",index=False);folds.to_csv(manifests/"fold_manifest.csv",index=False)
    digest=sha256(manifests/"dataset_manifest.csv")
    save_json(manifests/"dataset_audit.json",{"synthetic":True,"not_scientific_results":True})
    cfg=load_config("configs/unet.yaml");cfg.update(image_size=32,encoder_channels=[4,8],bottleneck_channels=16,max_epochs=1,oof_epochs=1,batch_size=4,texture=False)
    # Use a deterministic seed whose initial head predicts foreground, enabling valid feature paths.
    cfg['seed']=42
    tr=frame[frame.split.eq("train")];va=frame[frame.split.eq("validation")]
    unet=root/"unet"
    train_segmentation(tr,va,root,CLASSES,cfg,unet,"cpu",manifest_hash=digest)
    oof=root/"oof";generate_oof(frame,folds,root,CLASSES,cfg,oof,"cpu",manifest_hash=digest)
    vf=root/"validation_features.parquet"
    extract_frame(va,root,unet,vf,"cpu",{"manifest_sha256":digest,"split":"validation"})
    from src.colab_stage2 import validation_cache, regression_cache, mark_regression_complete, export_cache
    assert validation_cache(vf,manifests/"dataset_manifest.csv",unet)
    assert not validation_cache(root/"absent.parquet",manifests/"dataset_manifest.csv",unet)
    xcfg=load_config("configs/xgboost.yaml");xcfg.update(n_estimators=4,early_stopping_rounds=2,candidate_depths=[2])
    xgb=root/"xgboost";train_regression(oof/"oof_features.parquet",vf,frame,xcfg,xgb,unet,digest)
    xcfg_path=root/"xgboost_source_config.json";save_json(xcfg_path,xcfg)
    assert not regression_cache(root/"new_xgboost",manifests/"dataset_manifest.csv",unet,oof/"oof_features.parquet",vf,xcfg_path)
    mark_regression_complete(xgb,manifests/"dataset_manifest.csv",unet,oof/"oof_features.parquet",vf,xcfg_path)
    assert regression_cache(xgb,manifests/"dataset_manifest.csv",unet,oof/"oof_features.parquet",vf,xcfg_path)
    original_config=xcfg_path.read_bytes();xcfg_path.write_text("modified")
    with pytest.raises(ValueError,match="otros datos"):
        regression_cache(xgb,manifests/"dataset_manifest.csv",unet,oof/"oof_features.parquet",vf,xcfg_path)
    xcfg_path.write_bytes(original_config)
    bundle=root/"trained_models";archive=export_artifacts(unet,xgb,manifests,"configs/evaluation.yaml",bundle)
    assert archive.is_file()
    assert export_cache(bundle,manifests/"dataset_manifest.csv",unet,xgb,"configs/evaluation.yaml")
    changed_evaluation=root/"different_evaluation.yaml";changed_evaluation.write_text("thresholds: [1, 2, 3]")
    with pytest.raises(ValueError,match="desactualizado"):
        export_cache(bundle,manifests/"dataset_manifest.csv",unet,xgb,changed_evaluation)
    import zipfile
    with zipfile.ZipFile(archive) as z:
        assert not any("SYNTHETIC_ONLY" in n for n in z.namelist())
        z.extractall(root/"imported")
    imported=root/"imported/trained_models"
    result,*_=Pipeline(imported,"cpu").predict(np.full((32,32,3),120,np.uint8))
    assert 0<=result["xgboost_weight_pct"]<=100
    # Reduce resamples only for synthetic software smoke test; update frozen config hash explicitly.
    import yaml
    ecfg=load_config(imported/"evaluation_config.yaml");ecfg["bootstrap_samples"]=10
    (imported/"evaluation_config.yaml").write_text(yaml.safe_dump(ecfg))
    metadata=json.loads((imported/"training_metadata.json").read_text());metadata["hashes"]["evaluation_config.yaml"]=sha256(imported/"evaluation_config.yaml")
    save_json(imported/"training_metadata.json",metadata)
    result=evaluate(imported,root,"test","cpu",root/"evaluation")
    assert result["y_pred_baseline"]["coverage_pct"]==100
    assert (root/"evaluation/metrics_summary.csv").is_file()
