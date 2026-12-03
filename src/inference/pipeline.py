import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import device_for, load_config
from src.data.transforms import preprocess
from src.evaluation.commercial_metrics import classify_impurity_grade
from src.features.extractor import extract_features, ordered_features
from src.models.unet import UNet


class Segmenter:
    def __init__(self,model_dir,device="auto"):
        folder=Path(model_dir);self.device=device_for(device)
        self.config=json.loads((folder/"preprocessing_config.json").read_text())
        self.classes=json.loads((folder/"class_mapping.json").read_text())["classes"]
        self.model=UNet(**load_config(folder/"model_config.yaml")).to(self.device)
        checkpoint=torch.load(folder/"best_model.pt",map_location="cpu",weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"]);self.model.eval()

    def segment(self,rgb):
        x,_,valid,image=preprocess(rgb,size=self.config["image_size"],mean=self.config["mean"],std=self.config["std"])
        with torch.inference_mode():
            pred=self.model(torch.from_numpy(x[None]).to(self.device)).argmax(1)[0].cpu().numpy()
        return image,pred,valid

    def features(self,rgb,allow_empty=False):
        image,mask,valid=self.segment(rgb)
        return extract_features(image,mask,valid,self.classes,self.config.get("texture",True),allow_empty),image,mask,valid


class Pipeline:
    def __init__(self,models_dir,device="auto"):
        from xgboost import XGBRegressor
        self.root=Path(models_dir);self.segmenter=Segmenter(self.root/"unet",device)
        self.regressor=XGBRegressor();self.regressor.load_model(self.root/"xgboost/xgboost_model.json")
        self.schema=json.loads((self.root/"xgboost/feature_schema.json").read_text())["names"]
        self.evaluation=load_config(self.root/"evaluation_config.yaml")

    def predict(self,rgb):
        began=time.perf_counter()
        features,image,mask,valid=self.segmenter.features(rgb)
        x=pd.DataFrame([ordered_features(features,self.schema)],columns=self.schema)
        raw=float(self.regressor.predict(x)[0]);prediction=float(np.clip(raw,0,100))
        thresholds=self.evaluation["thresholds"];margin=self.evaluation.get("manual_review_margin_pp")
        result=dict(area_weight_pct=features["area_impurity_pct"],xgboost_weight_pct=prediction,
                    xgboost_raw_pct=raw,clipped=raw!=prediction,
                    impurity_grade=classify_impurity_grade(prediction,thresholds),
                    manual_review=bool(margin is not None and any(abs(prediction-t)<=margin for t in thresholds)),
                    seconds=time.perf_counter()-began,status="ok")
        return result,image,mask,valid


def mask_visuals(image,mask,valid,classes):
    colors=np.array([c["color"] for c in classes],np.uint8)
    colored=colors[mask];colored[~valid]=0
    overlay=(image.astype(float)*.6+colored.astype(float)*.4).astype(np.uint8)
    return colored,overlay
