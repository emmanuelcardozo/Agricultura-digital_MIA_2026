"""Visual predictors only; no labels, IDs or manual masks enter this API."""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.measure import regionprops, label


def area_percentage(mask,valid,classes):
    wheat=np.isin(mask,[c["id"] for c in classes if c["role"]=="wheat"])&valid
    impurity=np.isin(mask,[c["id"] for c in classes if c["role"]=="impurity"])&valid
    denominator=int(wheat.sum()+impurity.sum())
    if not denominator:
        raise ValueError("zero_foreground: denominador de área vacío")
    return 100*float(impurity.sum())/denominator


def extract_features(rgb,mask,valid,classes,texture=True,allow_empty=False):
    if rgb.shape[:2]!=mask.shape or valid.shape!=mask.shape:
        raise ValueError("Dimensiones incompatibles")
    try:
        area=area_percentage(mask,valid,classes)
    except ValueError:
        if not allow_empty:raise
        area=np.nan
    result={"area_impurity_pct":area}
    total=max(1,int(valid.sum()));scale=np.sqrt(total)
    foreground=valid&np.isin(mask,[c["id"] for c in classes if c["role"]!="background"])
    result["foreground_fraction"]=float(foreground.sum()/total)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    spaces={"rgb":rgb.astype(float)/255,"hsv":cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV).astype(float)/[180,255,255],
            "lab":cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float)/255}
    lbp=local_binary_pattern(gray,8,1,method="uniform") if texture else None
    for c in classes:
        if c["role"]=="background":continue
        region=(mask==c["id"])&valid;prefix=f"class_{c['id']}_"
        def add(name,value):result[prefix+name]=float(value)
        add("area_fraction",region.sum()/total)
        components=regionprops(label(region,connectivity=2))
        add("components",len(components))
        areas=np.array([p.area/total for p in components])
        for name,fn in [("mean",np.mean),("median",np.median),("std",np.std),("max",np.max)]:
            add("component_area_"+name,fn(areas) if len(areas) else np.nan)
        for q in [10,25,75,90]:add(f"component_area_p{q}",np.percentile(areas,q) if len(areas) else np.nan)
        add("perimeter",sum(p.perimeter for p in components)/scale)
        shape_values={"circularity":[4*np.pi*p.area/max(p.perimeter**2,1) for p in components],
                      "eccentricity":[p.eccentricity for p in components],"solidity":[p.solidity for p in components],
                      "aspect_ratio":[(p.bbox[3]-p.bbox[1])/max(1,p.bbox[2]-p.bbox[0]) for p in components]}
        for name,values in shape_values.items():add(name,np.mean(values) if values else np.nan)
        for name,array in spaces.items():
            values=array[region]
            for ch in range(3):
                add(f"{name}_{ch}_mean",values[:,ch].mean() if len(values) else np.nan)
                add(f"{name}_{ch}_std",values[:,ch].std() if len(values) else np.nan)
        if texture:
            values=gray[region]
            counts=np.bincount(values,minlength=256).astype(float)
            probs=counts/counts.sum() if counts.sum() else np.zeros(256)
            add("entropy",-np.sum(probs[probs>0]*np.log2(probs[probs>0])) if len(values) else np.nan)
            for code in range(10):add(f"lbp_{code}",np.mean(lbp[region]==code) if len(values) else np.nan)
            # Only pairs with BOTH pixels inside the same semantic region count.
            q=(gray//16).astype(int); pairs=region[:,:-1]&region[:,1:]
            co=np.bincount((q[:,:-1][pairs]*16+q[:,1:][pairs]),minlength=256).reshape(16,16).astype(float)
            co=co+co.T
            if co.sum():
                co/=co.sum();i,j=np.indices(co.shape)
                add("glcm_contrast",np.sum(co*(i-j)**2));add("glcm_homogeneity",np.sum(co/(1+(i-j)**2)));add("glcm_energy",np.sqrt((co**2).sum()))
            else:
                for name in ["contrast","homogeneity","energy"]:add("glcm_"+name,np.nan)
    return result


def ordered_features(features,schema):
    if set(features)!=set(schema):raise ValueError("Esquema de características incompatible")
    values=np.array([features[k] for k in schema],dtype=np.float32)
    if np.isinf(values).any():raise ValueError("Características infinitas")
    return values
