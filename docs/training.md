# Entrenamiento en Google Colab e inferencia local

## Estado y ubicación del código

El flujo implementado sigue TRAINING_PLAN.md: mediana de training, U-Net + proporción de área y la misma U-Net + XGBoost. No incluye ResNet18, SNTP completo ni una aplicación web.

- `src/data/`: auditoría, validación de máscaras RGB, Dataset, preprocesamiento y particiones.
- `src/models/unet.py`: U-Net configurable; el regresor se implementa en `src/training/regression.py`.
- `src/features/extractor.py`: geometría, color y texturas sobre regiones **predichas**.
- `src/training/`: segmentación, OOF, regresión y exportación.
- `src/evaluation/`: métricas, bootstrap, figuras e informe local.
- `src/inference/pipeline.py`: carga sin reentrenamiento y predicción CPU/GPU.
- `scripts/`: comandos CLI que utilizan los módulos anteriores.
- `notebooks/01_train_unet.ipynb` y `notebooks/02_train_xgboost.ipynb`: ejecución en Colab.
- `configs/`: configuración editable. `configs/proyecto.json` conserva el contexto original, no controla los entrenamientos.

No se ejecutaron entrenamientos completos ni se generaron resultados científicos. Las pruebas sintéticas sólo verifican software.

## Auditoría real realizada el 2 de diciembre de 2026

La copia local está en `data/Wheat_images_with_impurity/train/`: 800 JPG, 800 PNG RGB, 800 JSON de X-AnyLabeling y 800 TXT de tasas. No están las 200 imágenes de validation descritas por los autores.

Se observaron seis etiquetas: Wheat, Straw, Wheat_Bran, Weed, Gravel y Glass, más fondo. El mapeo RGB se contrastó con el color dominante del interior erosionado de los polígonos de todos los JSON. No se interpretaron números de píxel como clases sin comprobarlos.

Se conservaron 797 registros. Se excluyeron 1, 2 y 3 por contener anotaciones de tipo line además de polígonos: se requiere revisar su correspondencia con las máscaras antes de readmitirlos. No se encontraron archivos huérfanos ni duplicados exactos por bytes o por píxeles RGB decodificados. No se implementó detección exhaustiva de fotografías similares.

Las tasas TXT están expresadas como fracciones y se convierten mediante `100 * rate`, conservando porcentajes de 0 a 100. La evidencia del método gravimétrico es la [sección 2.1 del artículo original](https://www.mdpi.com/2077-0472/16/5/578): sus autores describen pesaje separado de trigo e impurezas y cálculo del cociente de masas. Los valores locales válidos van de 2,36% a 99,94%. No se suministran masas individuales para recalcular o contrastar los TXT independientemente. No se crearon referencias de peso a partir de máscaras.

No hay muestras en las ventanas ±0,10 o ±0,20 pp de 0,20%, 0,80% y 1,50%. **Este dataset no permite determinar aptitud comercial argentina cerca de esos límites.** Todos los registros válidos superan 1,50%: una concordancia alta en este subconjunto no demostraría que el sistema distingue grados.

No se encontraron IDs físicos, lotes o sesiones. Por defecto, cada hash de imagen decodificada constituye un grupo. Esto mantiene juntos duplicados exactos, pero **no demuestra independencia física**. Para incorporar agrupamiento verificado, proporcionar un CSV completo `sample_id,group_id` en `groups_csv` de `configs/dataset.yaml`, antes de crear un nuevo manifiesto. Un grupo que representa varias vistas de la misma muestra debe conservar el mismo target. Los agrupamientos de lotes con diferentes targets requieren ampliar la representación de muestra física y la agregación de evaluación; el evaluador actual los rechaza explícitamente.

Se inspeccionó visualmente la hoja de contacto de 12 imágenes espaciadas a través del inventario: no se observaron textos ni balanzas en esas vistas. Esto no reemplaza la revisión de las 800 imágenes ni detecta todo posible atajo visual.

No se encontró licencia dentro de la copia local; no atribuir la licencia del artículo a los datos o al código SNTP. La página de Kaggle no pudo verificarse mediante la herramienta de consulta. Registrar versión y condiciones de uso antes de redistribuir datos, manifiestos o resultados. La auditoría produce una hoja de contacto para revisión visual: no constituye certificación de ausencia de textos o balanzas en todas las imágenes. Esa revisión completa permanece pendiente.

Archivos reales de auditoría (locales, ignorados por Git): `data/manifests/dataset_audit.json`, `dataset_audit.md`, `dataset_manifest.csv`, `class_mapping.json`, `contact_sheet.jpg`. Las particiones quedaron congeladas: **477 train, 160 validation, 160 test**, con tres folds OOF dentro de train. `fold_manifest.csv` y `split_lock.json` contienen la asignación y hashes. Los 3 excluidos no tienen split.

## Entorno local

Python 3.10 o superior. Desde la raíz, en PowerShell:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
```

Las dependencias principales son PyTorch, torchvision, NumPy, OpenCV, Pillow, pandas, scikit-learn, scikit-image, XGBoost, PyArrow, Matplotlib, PyYAML y tqdm. En Python anterior a 3.13 se conserva NumPy 1.x para admitir PyTorch 2.3; Python 3.13 o superior usa NumPy >=2.1 y OpenCV compatible con NumPy 2. NumPy 1.26 sólo soporta Python 3.9–3.12 y no debe forzarse en el Colab Python 3.13. El lock exacto del entorno de entrenamiento se registra al exportar; no se presenta requirements.txt como un lock universal.

Para auditar una nueva copia del dataset, usar un directorio nuevo. No sobrescribir las particiones ya congeladas:

```powershell
python scripts/audit_dataset.py --config configs/dataset.yaml --output-dir data/manifests_nueva_version
python scripts/prepare_dataset.py --manifest data/manifests_nueva_version/dataset_manifest.csv --seed 42
```

Una auditoría sin pesos verificables no autoriza implementar ni entrenar una nueva regresión: resolver primero el bloqueo de etiquetas. No inferir unidades por el máximo observado.

## Ejecutar Colab

### Notebook 02 corregido después de la ejecución inicial

Usar la versión actual de `notebooks/02_train_xgboost.ipynb`. Monta Drive y define en una sola celda REPO, EXP, MANIFEST, FOLDS, DATA y todas las salidas; incorpora el proyecto a sys.path antes de importar src. No depende de variables que hayan quedado del notebook 01.

La actualización `colab_stage2_fix.zip` contiene sólo código/notebook/dependencias/documentación. Subirla a Mi unidad y, con Drive montado y sin otro entrenamiento activo, ejecutar:

```python
from google.colab import drive
drive.mount('/content/drive')
import zipfile
with zipfile.ZipFile('/content/drive/MyDrive/colab_stage2_fix.zip') as paquete:
    paquete.extractall('/content/drive/MyDrive')
```

Luego abrir en Colab el archivo local actualizado `notebooks/02_train_xgboost.ipynb` mediante Archivo → Abrir cuaderno → Subir. Mantener EXP apuntando a `exp_001`, donde ya quedaron los modelos y OOF. Ejecutar en orden. No se regeneran U-Net, OOF ni particiones.

La instalación escribe una única versión definitiva de `requirements-colab-stage2.txt` desde el propio notebook, sin celdas de reemplazos manuales ni necesidad de otro ZIP para corregir restricciones antiguas. Usa el Python del kernel, sin pedir que pip instale/reemplace torch ni torchvision. Selecciona NumPy/OpenCV por versión de Python y exige wheels (`--only-binary=:all:`), sin intentar compilar NumPy. Para Python >=3.13 usa NumPy >=2.1,<2.5: el límite superior respeta el Numba 0.64 del entorno observado en Colab.

El notebook limpio no importa bibliotecas científicas en el kernel después de instalar: tanto el diagnóstico de versiones/CPU/GPU como la extracción, XGBoost y exportación se ejecutan en procesos Python nuevos. Así no utiliza NumPy/PyTorch que hayan quedado cargados antes de la instalación y ya no lanza el antiguo RuntimeError que pedía reiniciar por un cambio de NumPy. Las métricas CSV se muestran con csv de la biblioteca estándar; las figuras se muestran como PNG. Se permite CPU por defecto para continuar sin cuota GPU. Usar únicamente las celdas del notebook limpio, en orden, conservando EXP.

El preflight comprueba archivos de ambos modelos previos (U-Net final y OOF de tres folds), configuración y hashes de particiones. La extracción de validation exige GPU por defecto, salvo que se autorice CPU mediante ALLOW_CPU_SEGMENTATION. XGBoost usa CPU y muestra MAE periódicamente. Los comandos muestran salida en vivo y guardan logs en EXP/logs/.

Al repetir celdas, se reutilizan características validation, XGBoost y ZIP sólo después de verificar procedencia/hashes. Si un intento quedó parcial o los inputs cambiaron, se conserva y se pide elegir otra salida (VALIDATION_DIR, XGBOOST_DIR o EXPORT_DIR en la configuración), sin borrar resultados. La descarga del ZIP es una celda separada y se puede repetir sin entrenar.

### Si la celda lleva horas sin imprimir

La versión inicial usaba `subprocess.run()` con stdout/stderr heredados. Esto no asegura que Colab muestre los mensajes del subproceso. Los notebooks corregidos usan `src/colab_utils.py`: Python sin buffering (`-u`), lectura combinada de stdout/stderr y `print(..., flush=True)` hacia la celda. También guardan logs en `EXP/logs/`, muestran el fold, el dispositivo, el conteo de máscaras, los batches y el guardado de checkpoints. El notebook 01 exige GPU para evitar entrenar accidentalmente en CPU; los CLI siguen permitiendo CPU.

Antes de detener una ejecución, revisar desde Drive `EXP/oof/fold_*/training_history.csv` y `training_metadata.json`: las épocas, fecha y dispositivo permiten comprobar avances sin lanzar otro entrenamiento. La ausencia de salida no permite concluir por sí sola que esté bloqueado. Una celda nueva del mismo runtime no ejecuta su diagnóstico mientras la anterior esté ocupada.

Si se interrumpe, conservar EXP y usar `RESUME = True` con exactamente la misma configuración. Se retoma el último checkpoint completo y puede repetirse la época en curso. No borrar carpetas de folds ni checkpoints. Los cambios locales no se aplican automáticamente a la copia de Drive; copiar los archivos corregidos y reabrir el notebook actualizado. No reinstalar dependencias ni ejecutar dos entrenamientos simultáneos para diagnosticar una ejecución activa.

### Copiar el proyecto a Drive usando un ZIP

Se preparó `agricultura_colab.zip` en la raíz local. Incluye el código, configuraciones, notebooks, documentación, manifiestos congelados y dataset; excluye entornos, cachés y credenciales. Es una instantánea: si se modifica código o datos después de generarlo, se debe generar un paquete nuevo.

1. En Google Drive, entrar a **Mi unidad** y subir `agricultura_colab.zip` con **Nuevo → Subir archivo**. Esperar a que termine.
2. Abrir un notebook vacío en Google Colab y ejecutar esta celda para montar Drive y descomprimir:

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import zipfile

base = Path('/content/drive/MyDrive')
repo = base / 'Agricultura_digital_MIA_2026'
if repo.exists():
    raise FileExistsError('La carpeta ya existe; revisarla antes de volver a extraer.')
with zipfile.ZipFile(base / 'agricultura_colab.zip') as archivo:
    archivo.extractall(base)
assert (repo / 'src/training/segmentation.py').is_file()
assert (repo / 'data/manifests/split_lock.json').is_file()
print('Proyecto preparado en:', repo)
```

3. En Colab, usar **Archivo → Abrir cuaderno → Subir** y seleccionar el archivo local `notebooks/01_train_unet.ipynb`. La subida del notebook no vuelve a subir el dataset: el código lo lee desde Drive.
4. El valor `REPO` incluido en el notebook ya coincide con la carpeta creada: `/content/drive/MyDrive/Agricultura_digital_MIA_2026`. Elegir runtime GPU y continuar con los pasos siguientes.
5. Al terminar el notebook 01, abrir del mismo modo `notebooks/02_train_xgboost.ipynb`, conservando REPO y EXP.

También se puede subir la carpeta completa manualmente, seleccionando sólo los archivos indicados a continuación.

1. Copiar el repositorio a Google Drive, incluyendo `src/`, `scripts/`, `configs/`, `requirements*.txt`, los notebooks, **todos los archivos de `data/manifests/`** y el dataset original. Git ignora los datos y manifiestos: clonarlo desde GitHub por sí solo no los recupera. No copiar `.venv`, `.git`, cachés o credenciales.
2. Abrir `notebooks/01_train_unet.ipynb` en Colab y seleccionar un runtime GPU. Ajustar `REPO` a la carpeta del repositorio y `EXP` a una carpeta nueva de experimentos en Drive.
3. Ejecutar las celdas en orden. Montan Drive, instalan `requirements-colab.txt`, comprueban hashes y opcionalmente copian datos a `/content` para acelerar lectura. Si pip solicita reiniciar el runtime, hacerlo antes de importar bibliotecas.
4. Ejecutar los tres folds OOF con épocas fijas previamente definidas (`oof_epochs: 30`). El retenido no se utiliza para early stopping. Cada fila OOF procede de un modelo que no vio su grupo. Después entrenar **una sola U-Net final**, compartida por A y B, con todo training y selección por Dice medio de impurezas en validation.
5. Si se interrumpe Colab, montar Drive de nuevo y poner `RESUME = True`, conservando configuración y rutas. Se recuperan optimizer, GradScaler, época, paciencia y estados aleatorios. Los checkpoints se guardan al final de cada época mediante reemplazo atómico. Los folds terminados se validan mediante su procedencia. No se ofrece reanudación de un batch intermedio. Ante OOM, iniciar un experimento nuevo con batch menor; el reanudado exige la configuración original.
6. Abrir `notebooks/02_train_xgboost.ipynb` usando exactamente el mismo `REPO` y `EXP`. Carga el modelo final, extrae características validation, entrena XGBoost en CPU y compara dos profundidades mediante MAE validation con early stopping. Se manejan NaN nativamente y se fija el orden de características. No se usan pesos, IDs, rutas ni máscaras manuales como predictores.
7. Revisar MAE validation, clipping e importancia de características; exportar `EXP/trained_models.zip` y descargarlo desde la última celda. Drive conserva la copia original.

Ninguno de los notebooks evalúa test ni regenera splits. La copia `/content/wheat_data` debe pertenecer al mismo dataset; si se cambia de versión, usar un runtime limpio o una ruta nueva. No están implementados un modo de entrenamiento reducido como alternativa OOF ni calibración automática de revisión manual: el flujo suministrado usa tres folds.

Los comandos que ejecutan los notebooks son:

```bash
python scripts/generate_oof_features.py --manifest data/manifests/dataset_manifest.csv --data-root data/Wheat_images_with_impurity --output-dir runs/exp_001/oof
python scripts/train_unet.py --manifest data/manifests/dataset_manifest.csv --data-root data/Wheat_images_with_impurity --output-dir runs/exp_001/unet
python scripts/extract_features.py --unet-dir runs/exp_001/unet --output-dir runs/exp_001/validation
python scripts/train_xgboost.py --unet-dir runs/exp_001/unet --oof-features runs/exp_001/oof/oof_features.parquet --validation-features runs/exp_001/validation/validation_features.parquet --output-dir runs/exp_001/xgboost
python scripts/export_artifacts.py --unet-dir runs/exp_001/unet --xgboost-dir runs/exp_001/xgboost --output-dir models/trained_models
```

En Colab, `EXP` reemplaza `runs/exp_001` por una ruta persistente de Drive. No ejecutar estos entrenamientos completos localmente. `--config` permite YAML alternativo y `--help` muestra opciones. `--batch-size`, `--epochs`, `--device cpu` y `--resume` están disponibles en segmentación/OOF.

## Descargar e importar localmente

Extraer el ZIP descargado y mover **su carpeta interna** `trained_models` a `models/trained`. Debe resultar `models/trained/unet/best_model.pt`, junto a `xgboost/`, `manifests/`, `baseline.json` y el resto de archivos. El ZIP excluye las imágenes y los modelos auxiliares OOF. Conservar el dataset original localmente.

Evaluación final CPU, sin reentrenamiento:

```powershell
python scripts/evaluate_models.py --models-dir models/trained --data-root data/Wheat_images_with_impurity --split test --device cpu --output-dir outputs/evaluation
```

También acepta `--device auto`. Usar el test sólo después de congelar toda selección. El evaluador verifica los hashes del paquete, el manifiesto y las imágenes seleccionadas. No modifica modelos. Un directorio de salida existente con archivos se rechaza para proteger resultados previos.

Genera predicciones por imagen y grupo, errores en pp, métricas comerciales, segmentación, cobertura, fallos, latencias, tamaño de modelos, clipping, 1000 bootstrap pareados por grupo, análisis por concentración/ventanas y figuras PNG a 300 dpi. La agregación por grupo es media; una vista fallida invalida la predicción de ese modelo para todo el grupo. `metrics_by_impurity_type.csv` queda vacío si no hay metadatos de tipo. La presencia de una clase en la máscara no se toma como etiqueta gravimétrica por tipo.

Los límites se mantienen **provisionales y no verificados normativamente** en `configs/evaluation.yaml`. Clasifican únicamente materias extrañas. 97–98% se interpreta como concordancia, nunca como R² obligatorio. Si se configura un margen manual, fijarlo usando validation antes de exportar. La curva de concordancia/cobertura de test es descriptiva y no autoriza calibrar con test.

## Inferencia nueva

```powershell
python scripts/predict.py --image path/to/image.jpg --models-dir models/trained --device cpu --output-dir outputs/inference
```

`--image` también acepta un directorio. Produce máscara RGB, IDs de clases (255 es padding), overlay, estimaciones por área y XGBoost, categoría, revisión manual, tiempo y JSON. Se trabaja en la resolución de preprocesamiento y se excluye el padding. No usa anotaciones reales ni tasas de peso. Un denominador de área cero se registra como fallo técnico, sin inventar una predicción.
