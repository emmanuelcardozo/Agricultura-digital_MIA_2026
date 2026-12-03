import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common import data_path, device_for, save_json, seed_all, sha256
from src.data.audit import decode_mask
from src.data.dataset import WheatDataset
from src.data.splits import assert_independent
from src.evaluation.segmentation_metrics import confusion, segmentation_metrics
from src.models.unet import UNet, architecture
from src.training.losses import CEDiceLoss


def atomic_checkpoint(state,path):
    path=Path(path); tmp=path.with_suffix(".tmp")
    torch.save(state,tmp);tmp.replace(path)


def restore_scaler(scaler,saved_state):
    # CPU checkpoints have no AMP scaler state; initialize a new scaler on CUDA.
    if scaler.is_enabled() and not saved_state:
        logging.info("Checkpoint sin estado AMP (CPU): se inicializa GradScaler para GPU")
        return
    scaler.load_state_dict(saved_state)


def train_segmentation(training,validation,root,classes,config,output,device="auto",resume=False,fixed_epochs=None,manifest_hash=None):
    output=Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Experimento existente: {output}")
    output.mkdir(parents=True,exist_ok=True)
    if set(training.group_id)&set(validation.group_id):
        raise ValueError("Fuga entre entrenamiento y validación")
    if not len(training) or (not fixed_epochs and not len(validation)):
        raise ValueError("Partición vacía")
    seed_all(config["seed"])
    dev=device_for(device);amp=dev.type=="cuda" and config["mixed_precision"]
    logging.info("Segmentación: device=%s train=%s validation=%s output=%s",dev,len(training),len(validation),output)
    if dev.type=="cpu":
        logging.warning("Entrenamiento en CPU: puede ser mucho más lento. En Colab revisar la GPU antes de continuar.")
    model_cfg=architecture(config,len(classes))
    model=UNet(**model_cfg).to(dev)
    counts=np.zeros(len(classes),np.int64)
    logging.info("Calculando pesos de clases a partir de máscaras de training")
    for row in tqdm(training.itertuples(),total=len(training),desc="Máscaras para pesos de clase"):
        with Image.open(data_path(root,row.mask_path)) as im:
            m=decode_mask(np.array(im.convert("RGB")),classes)
        counts+=np.bincount(m.ravel(),minlength=len(classes))
    weights=1/np.sqrt(np.maximum(counts,1));weights/=weights.mean()
    loss_fn=CEDiceLoss(torch.tensor(weights,dtype=torch.float32,device=dev),config["cross_entropy_weight"],config["dice_weight"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    # torch.cuda.amp remains available in supported PyTorch 2.3 and recent Colab.
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    train_loader=DataLoader(WheatDataset(training,root,classes,config,True),batch_size=config["batch_size"],shuffle=True,num_workers=config["num_workers"])
    val_loader=DataLoader(WheatDataset(validation,root,classes,config),batch_size=config["batch_size"],num_workers=config["num_workers"])
    history=[];start=0;best=-float("inf");bad=0;elapsed=0.
    checkpoint=output/"last_model.pt"
    if resume:
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if state["config"]!=config or state["manifest_hash"]!=manifest_hash or state["training_ids"]!=training.sample_id.tolist() or state["validation_ids"]!=validation.sample_id.tolist():
            raise ValueError("Checkpoint incompatible con configuración/manifiesto/filas")
        model.load_state_dict(state["state_dict"]);optimizer.load_state_dict(state["optimizer"]);restore_scaler(scaler,state["scaler"])
        start=state["epoch"]+1;best=state["best"];bad=state["bad_epochs"];history=state["history"];elapsed=state["elapsed_seconds"]
        random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"]);torch.set_rng_state(state["torch_rng"])
        if dev.type=="cuda" and state["cuda_rng"]:torch.cuda.set_rng_state_all(state["cuda_rng"])
    (output/"model_config.yaml").write_text(yaml.safe_dump(model_cfg),encoding="utf-8")
    save_json(output/"preprocessing_config.json",{k:config[k] for k in ["image_size","mean","std","texture"]})
    save_json(output/"class_mapping.json",{"classes":classes})
    save_json(output/"class_weights.json",{"counts":counts.tolist(),"weights":weights.tolist()})
    impurities=[c["id"] for c in classes if c["role"]=="impurity"]
    epochs=fixed_epochs or config["max_epochs"]
    began=time.perf_counter()
    if not fixed_epochs and bad>=config["early_stopping_patience"]:
        logging.info("Early stopping ya alcanzado; se conserva el checkpoint")
        return output/"best_model.pt"
    for epoch in range(start,epochs):
        logging.info("Inicio epoch=%s/%s",epoch+1,epochs)
        model.train();total=0.
        for batch,(x,y,_) in enumerate(tqdm(train_loader,desc=f"Epoch {epoch+1}/{epochs}"),start=1):
            x,y=x.to(dev),y.to(dev);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp):
                loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError("Loss no finita")
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();total+=loss.item()*len(x)
            if batch==1 or batch%10==0:
                logging.info("epoch=%s/%s batch=%s/%s loss=%.6f",epoch+1,epochs,batch,len(train_loader),loss.item())
        model.eval();cm=np.zeros((len(classes),len(classes)),np.int64);vloss=0.
        with torch.inference_mode():
            for x,y,_ in val_loader:
                x,y=x.to(dev),y.to(dev);logits=model(x);vloss+=loss_fn(logits,y).item()*len(x)
                cm+=confusion(y.cpu().numpy(),logits.argmax(1).cpu().numpy(),len(classes))
        if fixed_epochs:
            score=float(epoch);mdice=miou=None
        else:
            metrics=segmentation_metrics(cm);score=float(np.nanmean(metrics["dice"][impurities]));mdice=metrics["mean_dice"];miou=metrics["mean_iou"]
            if not np.isfinite(score):raise RuntimeError("Dice de validación indefinido")
        improved=score>best
        if improved:best=score;bad=0
        else:bad+=1
        history.append(dict(epoch=epoch+1,loss=total/len(training),val_loss=vloss/len(validation) if len(validation) else None,impurity_dice=score if not fixed_epochs else None,mean_dice=mdice,mean_iou=miou))
        state=dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),epoch=epoch,
                   best=best,bad_epochs=bad,history=history,config=config,architecture=model_cfg,manifest_hash=manifest_hash,
                   training_ids=training.sample_id.tolist(),validation_ids=validation.sample_id.tolist(),
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if dev.type=="cuda" else [],elapsed_seconds=elapsed+time.perf_counter()-began)
        logging.info("Guardando checkpoint epoch=%s en %s",epoch+1,checkpoint)
        atomic_checkpoint(state,checkpoint)
        if improved:atomic_checkpoint({"state_dict":model.state_dict(),"architecture":model_cfg,"epoch":epoch},output/"best_model.pt")
        pd.DataFrame(history).to_csv(output/"training_history.csv",index=False)
        save_json(output/"training_metadata.json",{"manifest_sha256":manifest_hash,"config":config,
                  "training_groups":sorted(set(training.group_id)),"validation_groups":sorted(set(validation.group_id)),
                  "training_ids":training.sample_id.tolist(),"validation_ids":validation.sample_id.tolist(),
                  "fixed_epochs":fixed_epochs,"elapsed_seconds":state["elapsed_seconds"],"device":str(dev),
                  "checkpoint_utc":datetime.now(timezone.utc).isoformat(),
                  "torch_version":torch.__version__,"selected_epoch":int(best) if fixed_epochs else None})
        logging.info("epoch=%s loss=%s selection=%s",epoch+1,history[-1]["loss"],score)
        if not fixed_epochs and bad>=config["early_stopping_patience"]:break
    from src.evaluation.plots import training_curves
    training_curves(pd.DataFrame(history),output/"training_curves.png")
    return output/"best_model.pt"
