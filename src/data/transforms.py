import cv2
import numpy as np


def preprocess(image, mask=None, size=512, mean=(.485,.456,.406), std=(.229,.224,.225), augment=False):
    h, w = image.shape[:2]
    scale = size/max(h,w)
    nh,nw = max(1,round(h*scale)),max(1,round(w*scale))
    rgb = np.zeros((size,size,3),np.uint8)
    valid = np.zeros((size,size),bool)
    target = np.full((size,size),255,np.int64)
    top,left = (size-nh)//2,(size-nw)//2
    rgb[top:top+nh,left:left+nw] = cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    valid[top:top+nh,left:left+nw] = True
    if mask is not None:
        target[top:top+nh,left:left+nw] = cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)
    if augment:
        # Multiples of 90 degrees preserve the complete sample, including corners.
        k = np.random.randint(4)
        rgb,target,valid = [np.rot90(a,k) for a in (rgb,target,valid)]
        for axis in [0,1]:
            if np.random.random()<.5:
                rgb,target,valid = [np.flip(a,axis) for a in (rgb,target,valid)]
        rgb = np.clip(rgb.astype(float)*np.random.uniform(.9,1.1)+np.random.uniform(-10,10),0,255).astype(np.uint8)
    normalized = (rgb.astype(np.float32)/255-np.asarray(mean,np.float32))/np.asarray(std,np.float32)
    return np.ascontiguousarray(normalized.transpose(2,0,1)),target.copy(),valid.copy(),rgb.copy()
