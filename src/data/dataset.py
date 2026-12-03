import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.common import data_path
from src.data.audit import decode_mask
from src.data.transforms import preprocess


class WheatDataset(Dataset):
    def __init__(self, frame, root, classes, config, augment=False):
        self.frame, self.root, self.classes = frame.reset_index(drop=True),root,classes
        self.config,self.augment = config,augment

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(data_path(self.root,row.image_path)) as im:
            image = np.array(im.convert("RGB"))
        with Image.open(data_path(self.root,row.mask_path)) as im:
            mask = decode_mask(np.array(im.convert("RGB")),self.classes)
        x,y,v,_ = preprocess(image,mask,size=self.config["image_size"],mean=self.config["mean"],std=self.config["std"],augment=self.augment)
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(v)
