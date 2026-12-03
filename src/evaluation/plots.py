from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def finish(fig,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)


def training_curves(history,path):
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for col in ["loss","val_loss"]:
        if col in history:axes[0].plot(history.epoch,history[col],label=col)
    for col in ["mean_dice","impurity_dice"]:
        if col in history:axes[1].plot(history.epoch,history[col],label=col)
    if "mean_iou" in history:axes[2].plot(history.epoch,history.mean_iou,label="mean IoU")
    for ax,title in zip(axes,["Pérdida","Dice","IoU"]):ax.set(title=title,xlabel="Época");ax.legend()
    finish(fig,path)


def feature_importance_plot(frame,path):
    frame=frame.head(25).iloc[::-1];fig,ax=plt.subplots(figsize=(9,8));ax.barh(frame.feature,frame.importance)
    ax.set(title="XGBoost: importancia de características",xlabel="Importancia");finish(fig,path)


def evaluation_plots(frame,models,metrics,commercial,config,folder):
    folder=Path(folder)
    errors=[]
    for name in models:
        valid=np.isfinite(frame[name]);y=frame.loc[valid,"y_true"].to_numpy();p=frame.loc[valid,name].to_numpy()
        if not len(y):continue
        e=p-y;ae=np.abs(e);errors.append((name,ae))
        fig,axes=plt.subplots(2,3,figsize=(15,9))
        axes[0,0].scatter(y,p,s=12);lo=min(y.min(),p.min());hi=max(y.max(),p.max());axes[0,0].plot([lo,hi],[lo,hi],"k--",label="y = x");axes[0,0].legend();axes[0,0].set(xlabel="Real (%)",ylabel="Predicho (%)",title="Real vs. predicho")
        axes[0,1].hist(e,bins=25);axes[0,1].set(xlabel="Error (pp)",ylabel="Muestras",title="Histograma de residuos")
        axes[0,2].hist(ae,bins=25);axes[0,2].set(xlabel="Error absoluto (pp)",ylabel="Muestras",title="Distribución de error absoluto")
        axes[1,0].scatter(y,ae,s=12);axes[1,0].set(xlabel="Concentración real (%)",ylabel="Error absoluto (pp)",title="Error vs. concentración")
        axes[1,1].scatter(p,e,s=12);axes[1,1].axhline(0,color="k");axes[1,1].set(xlabel="Predicho (%)",ylabel="Residuo (pp)",title="Residuos")
        axes[1,2].scatter((y+p)/2,e,s=12)
        for v in [e.mean(),e.mean()-1.96*e.std(),e.mean()+1.96*e.std()]:axes[1,2].axhline(v,linestyle="--")
        axes[1,2].set(xlabel="Media real/predicho (%)",ylabel="Diferencia (pp)",title="Bland–Altman")
        fig.suptitle(name);finish(fig,folder/f"{name}_regression.png")
        cm=np.array(commercial[name]["confusion_matrix"]);fig,ax=plt.subplots(figsize=(6,5));ax.imshow(cm,cmap="Blues")
        for i in range(4):
            for j in range(4):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=["G1","G2","G3","Fuera"],yticklabels=["G1","G2","G3","Fuera"],xlabel="Predicho",ylabel="Real",title=f"{name}: materias extrañas");finish(fig,folder/f"{name}_confusion.png")
    if errors:
        fig,ax=plt.subplots(figsize=(9,5));ax.boxplot([v for _,v in errors],tick_labels=[n for n,_ in errors]);ax.set(ylabel="Error absoluto (pp)",title="Comparación de errores");finish(fig,folder/"absolute_errors.png")
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,k in zip(axes,["mae_pp","rmse_pp","r2"]):
        ax.bar(list(models),[metrics[m].get(k) if metrics[m].get(k) is not None else np.nan for m in models]);ax.set(title=k,ylabel="pp" if k!="r2" else "R²");ax.tick_params(axis="x",rotation=20)
    finish(fig,folder/"model_comparison.png")
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for name in models:
        ok=np.isfinite(frame[name]);y=frame.loc[ok,"y_true"].to_numpy();p=frame.loc[ok,name].to_numpy()
        if not len(y):continue
        ts=np.linspace(0,1,101);axes[0].plot(ts,[100*(np.abs(p-y)<=t).mean() for t in ts],label=name)
        axes[1].plot(range(1,5),commercial[name]["recall"],marker="o",label=name)
        coverage=[];concordance=[]
        from src.evaluation.commercial_metrics import classify_impurity_grade
        correct=np.array([classify_impurity_grade(v,config["thresholds"])==classify_impurity_grade(w,config["thresholds"]) for v,w in zip(y,p)])
        for margin in np.linspace(0,.5,51):
            auto=np.min(np.abs(p[:,None]-np.array(config["thresholds"])),axis=1)>margin
            coverage.append(100*auto.sum()/len(frame));concordance.append(100*correct[auto].mean() if auto.any() else np.nan)
        axes[2].plot(coverage,concordance,label=name)
    for ax in axes:ax.legend()
    axes[0].set(xlabel="Tolerancia (pp)",ylabel="Concordancia (%)",title="Tolerancia gravimétrica")
    axes[1].set(xlabel="Categoría por materias extrañas",ylabel="Recall",title="Recall por categoría",xticks=[1,2,3,4])
    axes[2].set(xlabel="Cobertura automatizada (%)",ylabel="Concordancia (%)",title="Curva descriptiva: revisión manual")
    finish(fig,folder/"commercial_comparison.png")
