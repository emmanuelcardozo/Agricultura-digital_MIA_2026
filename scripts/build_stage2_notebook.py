"""Generate notebook 02 with explicit setup and verified restartable stages."""
import json
from pathlib import Path


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(True),
            "execution_count": None, "outputs": []}


def build():
    requirements = (Path(__file__).resolve().parents[1] / "requirements-colab-stage2.txt").read_text(encoding="utf-8")
    cells = [markdown("""# 02 — U-Net + XGBoost y exportación

Ejecutar las celdas en orden. Este notebook **no entrena U-Net ni vuelve a generar OOF**.
Usa los artefactos guardados por el notebook 01 en el mismo EXP.
La GPU acelera la extracción de características de validation; XGBoost se ejecuta en CPU.
No se evalúa test ni se regeneran particiones.

Si se desconectó Colab, volver a montar Drive y ejecutar la configuración inicial.
El ZIP original del repositorio debe estar descomprimido: REPO es una carpeta, no un ZIP.
"""), code('''from google.colab import drive
drive.mount("/content/drive")
'''), markdown("""## Configuración inicial completa

Editar solamente REPO y EXP si se usaron otras rutas. EXP debe apuntar al experimento
que ya contiene `unet/` y `oof/`; no crear uno nuevo aquí.
Los directorios de salida pueden cambiarse si un intento previo quedó incompleto.
No borrar ni sobrescribir automáticamente resultados anteriores.
"""), code('''from pathlib import Path
import os
import sys
import json
import hashlib
import shutil
import importlib
import subprocess

REPO = Path("/content/drive/MyDrive/Agricultura_digital_MIA_2026")
EXP = Path("/content/drive/MyDrive/wheat_experiments/exp_001")
MANIFEST = REPO / "data/manifests/dataset_manifest.csv"
FOLDS = REPO / "data/manifests/fold_manifest.csv"
SOURCE_DATA = REPO / "data/Wheat_images_with_impurity"
DATA = Path("/content/wheat_data")
UNET_DIR = EXP / "unet"
OOF_FEATURES = EXP / "oof/oof_features.parquet"
VALIDATION_DIR = EXP / "validation"
VALIDATION_FEATURES = VALIDATION_DIR / "validation_features.parquet"
XGBOOST_DIR = EXP / "xgboost"
EXPORT_DIR = EXP / "trained_models"
XGBOOST_CONFIG = REPO / "configs/xgboost.yaml"
EVALUATION_CONFIG = REPO / "configs/evaluation.yaml"
INSTALL_DEPENDENCIES = True
ALLOW_CPU_SEGMENTATION = True

assert (REPO / "src").is_dir(), f"Falta {REPO / 'src'}: montar Drive y descomprimir el proyecto."
assert (REPO / "src/colab_stage2.py").is_file(), "Falta aplicar la actualización colab_stage2_fix.zip."
assert EXP.is_dir(), f"No existe el experimento del notebook 01: {EXP}"
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
importlib.invalidate_caches()
from src.colab_utils import run_script
from src.colab_stage2 import (
    check_inputs, validation_cache, regression_cache,
    mark_regression_complete, export_cache,
)

def run(script, *args):
    return run_script(REPO, script, *args, log_dir=EXP / "logs")

MANIFEST_HASH = check_inputs(REPO, EXP)
print("Proyecto:", REPO)
print("Experimento existente:", EXP)
'''), markdown("""## Dependencias sin reemplazar PyTorch

Se instala un archivo específico para esta etapa, sin torch ni torchvision.
Python 3.13 o superior usa NumPy >=2.1,<2.5 (compatible con el Numba observado en Colab).
La celda escribe el archivo definitivo de dependencias; ya no hay celdas de reemplazos manuales.
Sólo se aceptan paquetes binarios para evitar compilaciones largas de NumPy.

Las comprobaciones y los cálculos científicos se ejecutan en procesos nuevos de Python,
con salida visible. No importan NumPy/PyTorch/pandas en el kernel del notebook ni dependen
de las versiones que hayan quedado cargadas antes de instalar. No se fuerza un reinicio
mediante RuntimeError por el solo hecho de que cambió NumPy.
"""), code("STAGE2_REQUIREMENTS = " + repr(requirements) + "\n" + '''from importlib import metadata

def version_or_none(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None

torch_before = version_or_none("torch")
assert torch_before is not None, "El runtime debe tener PyTorch instalado antes de continuar."
requirement_file = REPO / "requirements-colab-stage2.txt"
requirement_file.write_text(STAGE2_REQUIREMENTS, encoding="utf-8")
print("Dependencias definitivas:", requirement_file, flush=True)

if INSTALL_DEPENDENCIES:
    command = [sys.executable, "-u", "-m", "pip", "install", "--only-binary=:all:", "-r", str(requirement_file)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError("Falló pip; revisar la salida antes de continuar.")

assert version_or_none("torch") == torch_before, "La instalación de PyTorch cambió; revisar el entorno."

# A fresh interpreter sees the installed packages, not cached kernel imports.
probe_code = """
import json, sys
import numpy as np
import cv2, pandas, skimage, pyarrow, xgboost, torch
tensor = torch.from_numpy(np.zeros(1, dtype=np.float32))
gpu = bool(torch.cuda.is_available())
if gpu:
    tensor = tensor.to("cuda")
    torch.cuda.synchronize()
print(json.dumps({"python": sys.version.split()[0], "numpy": np.__version__,
                  "opencv": cv2.__version__, "torch": str(torch.__version__),
                  "cuda": torch.version.cuda, "gpu_available": gpu,
                  "gpu_name": torch.cuda.get_device_name(0) if gpu else None}))
"""
probe = subprocess.run([sys.executable, "-u", "-c", probe_code],
                       capture_output=True, text=True)
if probe.stderr:
    print(probe.stderr, flush=True)
if probe.returncode != 0:
    raise RuntimeError("Falló la comprobación en un proceso nuevo. Revisar el error anterior; no iniciar XGBoost todavía.")
ENVIRONMENT = json.loads(probe.stdout.strip().splitlines()[-1])
GPU_AVAILABLE = ENVIRONMENT["gpu_available"]
for key, value in ENVIRONMENT.items():
    print(f"{key}: {value}")
if GPU_AVAILABLE:
    print("U-Net utilizará GPU para extraer características.")
else:
    print("Sin GPU: U-Net hará inferencia en CPU; XGBoost también usará CPU.")
'''), markdown("""## Características de validation con la U-Net final

Si ya existen y sus hashes corresponden al manifiesto y al modelo actuales, se reutilizan.
Si están incompletas o no corresponden, se detiene con una explicación: cambiar VALIDATION_DIR
en la configuración y volver a ejecutar desde esa celda. No se usan máscaras manuales como predictores.
"""), code('''if not validation_cache(VALIDATION_FEATURES, MANIFEST, UNET_DIR):
    assert SOURCE_DATA.is_dir(), f"Falta el dataset original: {SOURCE_DATA}"
    if GPU_AVAILABLE:
        SEGMENTATION_DEVICE = "cuda"
    elif ALLOW_CPU_SEGMENTATION:
        SEGMENTATION_DEVICE = "cpu"
        print("CPU autorizada explícitamente: la extracción será más lenta.", flush=True)
    else:
        raise RuntimeError("No hay GPU para extraer características. Reconectar con T4 o autorizar ALLOW_CPU_SEGMENTATION=True.")

    print("Copiando/verificando copia local del dataset; todavía no se está entrenando XGBoost...", flush=True)
    shutil.copytree(SOURCE_DATA, DATA, dirs_exist_ok=True)
    print("Extrayendo con dispositivo:", SEGMENTATION_DEVICE, flush=True)
    run("extract_features.py", "--manifest", MANIFEST, "--data-root", DATA,
        "--class-mapping", MANIFEST.parent / "class_mapping.json",
        "--unet-dir", UNET_DIR, "--device", SEGMENTATION_DEVICE,
        "--output-dir", VALIDATION_DIR)
    assert validation_cache(VALIDATION_FEATURES, MANIFEST, UNET_DIR)
'''), markdown("""## Entrenar XGBoost en CPU

Selección únicamente por MAE de validation. Se muestran las etapas y el progreso de boosting.
Si la etapa terminó previamente y los archivos/entradas siguen intactos, se reutiliza el resultado.
Un entrenamiento parcial no se reanuda: elegir otro XGBOOST_DIR para repetir sólo XGBoost.
"""), code('''assert validation_cache(VALIDATION_FEATURES, MANIFEST, UNET_DIR)
if not regression_cache(XGBOOST_DIR, MANIFEST, UNET_DIR, OOF_FEATURES,
                        VALIDATION_FEATURES, XGBOOST_CONFIG):
    run("train_xgboost.py", "--manifest", MANIFEST,
        "--class-mapping", MANIFEST.parent / "class_mapping.json",
        "--config", XGBOOST_CONFIG, "--unet-dir", UNET_DIR,
        "--oof-features", OOF_FEATURES, "--validation-features", VALIDATION_FEATURES,
        "--device", "cpu", "--output-dir", XGBOOST_DIR)
    mark_regression_complete(XGBOOST_DIR, MANIFEST, UNET_DIR, OOF_FEATURES,
                             VALIDATION_FEATURES, XGBOOST_CONFIG)
print("Modelo guardado:", XGBOOST_DIR / "xgboost_model.json")
'''), markdown("""## Resultados de validation e importancia

El MAE se expresa en puntos porcentuales. No se interpreta como precisión comercial.
El dataset disponible no contiene muestras próximas a los límites comerciales propuestos.
"""), code('''import csv
from IPython.display import display, Image

with (XGBOOST_DIR / "search_history.csv").open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        print("Profundidad:", row["max_depth"],
              "MAE validation (pp):", row["validation_mae_pp"],
              "Mejor iteración:", row["best_iteration"],
              "Predicciones con clipping:", row["clipped"])
display(Image(filename=str(XGBOOST_DIR / "feature_importance.png")))
'''), markdown("""## Exportar ambos modelos congelados

El ZIP contiene U-Net, XGBoost, baseline, configuraciones, esquema, manifiestos y metadatos.
No incluye el dataset completo ni los checkpoints auxiliares OOF. Si ya existe un ZIP válido
del mismo experimento, se verifica y reutiliza. Una exportación incompleta exige otro EXPORT_DIR.
"""), code('''assert regression_cache(XGBOOST_DIR, MANIFEST, UNET_DIR, OOF_FEATURES,
                        VALIDATION_FEATURES, XGBOOST_CONFIG)
if not export_cache(EXPORT_DIR, MANIFEST, UNET_DIR, XGBOOST_DIR, EVALUATION_CONFIG):
    run("export_artifacts.py", "--unet-dir", UNET_DIR, "--xgboost-dir", XGBOOST_DIR,
        "--manifests-dir", MANIFEST.parent, "--evaluation-config", EVALUATION_CONFIG,
        "--output-dir", EXPORT_DIR)
    assert export_cache(EXPORT_DIR, MANIFEST, UNET_DIR, XGBOOST_DIR, EVALUATION_CONFIG)
ARCHIVE = EXPORT_DIR.with_suffix(".zip")
print("Paquete completo guardado en Drive:", ARCHIVE)
'''), markdown("""## Descargar el ZIP

Esta celda puede repetirse sin volver a entrenar ni exportar. Test se evalúa localmente
después de importar el paquete, siguiendo docs/training.md.
"""), code('''from google.colab import files

ARCHIVE = EXPORT_DIR.with_suffix(".zip")
assert ARCHIVE.is_file(), f"Primero completar la exportación: {ARCHIVE}"
files.download(str(ARCHIVE))
''')]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"name": "02_train_xgboost.ipynb"},
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"stage2-{i:02d}"
    target = Path(__file__).resolve().parents[1] / "notebooks/02_train_xgboost.ipynb"
    target.write_text(json.dumps(notebook, indent=2, ensure_ascii=True), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    build()
