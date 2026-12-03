# Google Colab

1. `01_train_unet.ipynb`: Drive, dependencias, splits congelados, tres folds OOF, U-Net final compartida, curvas y ejemplos validation.
2. `02_train_xgboost.ipynb`: características validation, entrenamiento CPU XGBoost, selección validation, importancia y descarga ZIP.

Ajustar REPO y EXP en ambos notebooks. Los módulos están en src/ y checkpoints/características/modelos quedan en EXP en Drive. No se evalúa test ni se generan splits en Colab. Ver [docs/training.md](../docs/training.md).
