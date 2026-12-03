# Módulos Python

`data/`: auditoría, splits y preprocesamiento. `models/unet.py`: segmentador configurable. `features/`: predictores visuales. `training/`: U-Net, OOF, XGBoost y exportación. `evaluation/`: métricas e informes. `inference/`: modelos congelados. `cli.py`: interfaz compartida por los comandos de `scripts/`.

Los notebooks de `notebooks/` importan estos mismos módulos en Colab. Procedimiento y límites en [docs/training.md](../docs/training.md).
