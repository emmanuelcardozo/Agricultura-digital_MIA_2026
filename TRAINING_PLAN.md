\# Plan de implementación, entrenamiento y evaluación

\## Estimación del porcentaje en peso de materias extrañas en trigo



\## 1. Rol del agente



Actuá como un ingeniero senior de Machine Learning especializado en Computer Vision, PyTorch, XGBoost y procesamiento de imágenes.



Trabajá sobre el repositorio actualmente abierto en Cursor.



Antes de implementar:



\- Inspeccioná la estructura actual del repositorio.

\- Revisá el código, documentación y configuraciones existentes.

\- Inspeccioná el dataset disponible.

\- Identificá funcionalidades que puedan reutilizarse.

\- Evitá sobrescribir archivos funcionales innecesariamente.

\- Presentá un plan breve de implementación antes de modificar el código.



No ejecutes entrenamientos completos localmente. El entrenamiento se realizará posteriormente en Google Colab.



\## 2. Contexto del proyecto



El proyecto corresponde a la asignatura Agricultura Digital de la Maestría en Inteligencia Artificial de FIUBA.



El objetivo es automatizar la determinación del porcentaje en peso de materias extrañas presentes en muestras de trigo durante el control de calidad realizado por establecimientos de acopio.



Actualmente, esta determinación requiere identificación visual, separación manual y pesaje de las materias extrañas.



Se busca reemplazar eventualmente esta operación mediante visión artificial y aprendizaje automático, previa validación técnica y comercial.



La acopiadora considera deseable alcanzar una precisión del 97-98%.



Este requisito deberá evaluarse mediante concordancia con las decisiones derivadas del método gravimétrico de referencia, además de métricas de regresión.



No interpretar automáticamente este requisito como R² = 0.98.



\## 3. Dataset



Utilizar el dataset Wheat Images with Impurity, asociado al trabajo SNTP.



Referencias:



\- Dataset:

&#x20; https://www.kaggle.com/datasets/byh0007/wheat-images-with-impurity



\- Repositorio original:

&#x20; https://github.com/byh00/SNTP



\- Artículo:

&#x20; https://doi.org/10.3390/agriculture16050578



Según el artículo, el dataset contiene aproximadamente 1000 imágenes RGB de mezclas de trigo y materias extrañas, máscaras de segmentación y referencias gravimétricas.



Estas características deberán verificarse sobre los archivos reales.



\### 3.1. Auditoría obligatoria



Antes de implementar el entrenamiento:



1\. Inspeccionar la estructura real de directorios.

2\. Identificar los formatos de imágenes y máscaras.

3\. Identificar las clases de segmentación.

4\. Determinar cómo están almacenadas las etiquetas gravimétricas.

5\. Verificar la correspondencia entre imágenes, máscaras y etiquetas.

6\. Determinar si los porcentajes están expresados entre 0 y 1 o entre 0 y 100.

7\. Identificar imágenes duplicadas.

8\. Identificar fotografías correspondientes a una misma muestra física.

9\. Detectar etiquetas faltantes o inconsistentes.

10\. Analizar la distribución de porcentajes en peso.

11\. Verificar la disponibilidad de muestras cercanas a los límites comerciales argentinos.

12\. Revisar licencia y condiciones de utilización.

13\. Revisar si las imágenes contienen textos, balanzas o etiquetas que puedan revelar el peso objetivo.



No asumir nombres de archivos, clases, formatos o estructuras que no hayan sido verificados.



No generar etiquetas gravimétricas artificiales a partir de las máscaras.



Si no existen etiquetas de peso verificables, detener la implementación de la regresión y documentar el bloqueo.



\### 3.2. Variable objetivo



La variable objetivo será:



&#x20;   y = 100 \* masa\_materias\_extrañas / masa\_total



Donde:



&#x20;   masa\_total = masa\_trigo + masa\_materias\_extrañas



Trabajar internamente con porcentajes entre 0 y 100.



Los errores absolutos se expresarán en puntos porcentuales (pp).



\### 3.3. Manifiesto



Generar un manifiesto CSV con, como mínimo:



\- sample\_id

\- group\_id

\- image\_path

\- mask\_path

\- impurity\_weight\_pct

\- split

\- valid

\- exclusion\_reason



Incluir los siguientes campos únicamente cuando estén disponibles:



\- wheat\_weight\_g

\- impurity\_weight\_g

\- total\_weight\_g

\- impurity\_type

\- acquisition\_session

\- lot\_id



Utilizar rutas relativas para facilitar la portabilidad entre Windows y Colab.



Generar también:



\- dataset\_audit.json

\- dataset\_audit.md

\- class\_mapping.json

\- dataset\_manifest.csv



\## 4. Arquitecturas a implementar



Implementar dos modelos principales y un baseline.



\### 4.1. Baseline constante



Utilizar la mediana del porcentaje gravimétrico correspondiente al conjunto de entrenamiento.



&#x20;   y\_pred = median(y\_train)



Este baseline permitirá determinar si los modelos visuales aportan información predictiva real.



\### 4.2. Modelo A: U-Net + proporción de área



Implementar una red U-Net mediante PyTorch para segmentación semántica.



La arquitectura deberá distinguir:



\- Fondo.

\- Trigo.

\- Materias extrañas.



Si el dataset contiene máscaras multiclase, conservar las clases originales de materias extrañas siempre que sea viable.



No asumir que las categorías anteriores coinciden directamente con los valores de píxel de las máscaras.



La predicción gravimétrica inicial se calculará mediante:



&#x20;   y\_pred\_A = 100 \* A\_impurity / (A\_wheat + A\_impurity)



Donde:



\- A\_impurity: cantidad de píxeles clasificados como materias extrañas.

\- A\_wheat: cantidad de píxeles clasificados como trigo.



Excluir el fondo y el padding del denominador.



Si el denominador es cero, registrar un fallo técnico.



Este modelo aproxima la proporción en peso mediante la proporción de superficie proyectada.



No asumir que área y masa son físicamente equivalentes.



\### 4.3. Modelo B: U-Net + XGBoost



Utilizar la misma U-Net del Modelo A para generar máscaras predichas.



Extraer características visuales de las imágenes y de las regiones segmentadas.



Entrenar un XGBRegressor para estimar el porcentaje gravimétrico real.



La arquitectura será:



&#x20;   Imagen RGB

&#x20;       |

&#x20;       v

&#x20;   U-Net

&#x20;       |

&#x20;       v

&#x20;   Máscara de segmentación

&#x20;       |

&#x20;       v

&#x20;   Extracción de características

&#x20;       |

&#x20;       v

&#x20;   XGBRegressor

&#x20;       |

&#x20;       v

&#x20;   Porcentaje en peso estimado



No entrenar una segunda U-Net final exclusivamente para XGBoost.



El objetivo es evaluar cuánto mejora la estimación gravimétrica al incorporar un regresor sobre una segmentación común.



\## 5. Partición de datos



Generar una partición reproducible:



\- Training: 60%.

\- Validation: 20%.

\- Test: 20%.



Utilizar semilla inicial 42.



La unidad de partición será la muestra física y no necesariamente la imagen.



Todas las imágenes de una misma muestra física deberán pertenecer a una única partición.



Si existen sesiones o lotes relacionados, considerar su agrupación para evitar fuga de información.



Si es posible, mantener una distribución representativa de concentraciones mediante estratificación aproximada por intervalos.



Guardar las particiones antes del entrenamiento.



No modificar las particiones posteriormente para mejorar resultados.



No utilizar el conjunto de test para:



\- Seleccionar hiperparámetros.

\- Seleccionar épocas.

\- Seleccionar características.

\- Ajustar normalizaciones.

\- Determinar umbrales.

\- Calibrar modelos.

\- Seleccionar arquitecturas.



El conjunto de test se evaluará localmente una vez finalizado y congelado el entrenamiento.



Si no puede demostrarse la independencia de las muestras, documentar explícitamente esta limitación.



\## 6. Implementación de U-Net



\### 6.1. Framework



Utilizar:



\- Python.

\- PyTorch.

\- Torchvision.

\- OpenCV.

\- NumPy.

\- Albumentations, si resulta conveniente.



Implementar una U-Net compacta y configurable.



Configuración inicial propuesta:



&#x20;   input\_channels: 3

&#x20;   image\_size: 512

&#x20;   encoder\_channels: \[32, 64, 128, 256]

&#x20;   bottleneck\_channels: 512



La cantidad de clases deberá determinarse durante la auditoría del dataset.



No introducir arquitecturas excesivamente complejas.



\### 6.2. Preprocesamiento



Implementar:



\- Conversión a RGB.

\- Redimensionamiento conservando proporciones.

\- Padding cuando corresponda.

\- Normalización reproducible.

\- Conversión de máscaras a índices de clase.

\- Máscara de regiones válidas para excluir padding.



Utilizar interpolación nearest-neighbor para redimensionar máscaras.



Guardar todos los parámetros de preprocesamiento para reproducirlos durante la inferencia local.



\### 6.3. Data augmentation



Aplicar exclusivamente al conjunto de entrenamiento:



\- Rotaciones.

\- Reflexiones horizontales.

\- Reflexiones verticales.

\- Variaciones moderadas de brillo.

\- Variaciones moderadas de contraste.



Las transformaciones geométricas deberán aplicarse conjuntamente a imagen y máscara.



No utilizar recortes que eliminen parte de la muestra manteniendo la etiqueta gravimétrica original.



No utilizar transformaciones que alteren artificialmente la proporción de materias extrañas.



\### 6.4. Función de pérdida



Implementar una combinación configurable de:



&#x20;   Loss = CrossEntropyLoss + DiceLoss



Configuración inicial:



&#x20;   cross\_entropy\_weight: 0.5

&#x20;   dice\_weight: 0.5



Calcular los pesos de clases exclusivamente a partir del conjunto de entrenamiento.



Considerar el desbalance entre trigo, fondo y materias extrañas.



\### 6.5. Hiperparámetros iniciales



&#x20;   optimizer: AdamW

&#x20;   learning\_rate: 0.0003

&#x20;   weight\_decay: 0.0001

&#x20;   batch\_size: 8

&#x20;   max\_epochs: 50

&#x20;   early\_stopping\_patience: 8

&#x20;   seed: 42

&#x20;   mixed\_precision: true



Permitir modificar estos parámetros mediante YAML o argumentos CLI.



Adaptar batch\_size a la memoria GPU disponible en Colab.



Seleccionar el mejor checkpoint mediante una métrica de validación fijada previamente, preferentemente Dice o IoU de materias extrañas.



\### 6.6. Métricas de segmentación



Calcular:



\- IoU por clase.

\- Mean IoU.

\- Dice por clase.

\- Mean Dice.

\- Precision por clase.

\- Recall por clase.

\- Pixel Accuracy.

\- Matriz de confusión.



Prestar especial atención a las clases de materias extrañas.



Una Pixel Accuracy elevada puede ser engañosa si la mayoría de los píxeles corresponden al trigo o al fondo.



\### 6.7. Checkpoints



Guardar:



\- best\_model.pt

\- last\_model.pt

\- training\_history.csv

\- model\_config.yaml

\- preprocessing\_config.json

\- class\_mapping.json



Guardar preferentemente el state\_dict y la configuración necesaria para reconstruir la arquitectura.



El checkpoint de entrenamiento deberá permitir reanudar una sesión interrumpida.



\## 7. Extracción de características para XGBoost



Implementar un módulo independiente y reutilizable.



Extraer características exclusivamente de la imagen RGB y las máscaras predichas por U-Net.



\### 7.1. Características geométricas



\- Área total segmentada.

\- Área total de trigo.

\- Área total de materias extrañas.

\- Proporción de área de materias extrañas.

\- Proporción de área por clase.

\- Perímetro total por clase.

\- Cantidad de componentes conectados.

\- Área media de componentes.

\- Mediana de áreas.

\- Desviación estándar de áreas.

\- Área máxima.

\- Percentiles de áreas.

\- Circularidad.

\- Excentricidad.

\- Solidity.

\- Aspect ratio.



Normalizar las características dependientes de resolución cuando corresponda.



No interpretar automáticamente los componentes conectados como objetos individuales, debido al contacto y la oclusión.



\### 7.2. Características de color



Para las regiones segmentadas:



\- Media RGB.

\- Desviación estándar RGB.

\- Media HSV.

\- Desviación estándar HSV.

\- Estadísticas LAB.



\### 7.3. Características de textura



Implementar inicialmente un conjunto acotado:



\- Entropía.

\- Local Binary Patterns.

\- Contraste GLCM.

\- Homogeneidad GLCM.

\- Energía GLCM.



Permitir deshabilitar características costosas mediante configuración.



\### 7.4. Restricciones



No utilizar como predictores:



\- Pesos reales.

\- Porcentajes gravimétricos reales.

\- Nombres de archivos.

\- Identificadores de muestras.

\- Identificadores de carpetas.

\- Metadatos que revelen la etiqueta.

\- Máscaras manuales durante el entrenamiento del regresor.



Los valores faltantes deberán manejarse de forma explícita.



Guardar el orden y nombre de las características.



\## 8. Predicciones Out-of-Fold



Este apartado es obligatorio.



No entrenar XGBoost utilizando predicciones de U-Net sobre las mismas imágenes que fueron utilizadas para entrenar esa U-Net.



Esto podría producir características excesivamente optimistas y una discrepancia entre entrenamiento e inferencia.



Implementar un esquema Out-of-Fold de tres folds agrupados dentro del conjunto de entrenamiento.



Procedimiento:



1\. Dividir training en tres folds por grupo físico.

2\. Entrenar U-Net con dos folds.

3\. Generar máscaras predichas para el fold restante.

4\. Extraer características de esas máscaras.

5\. Repetir para los tres folds.

6\. Consolidar las características OOF.

7\. Entrenar XGBoost con las características OOF.

8\. Entrenar la U-Net final con todo training.

9\. Seleccionar el checkpoint final utilizando validation.

10\. Generar características de validation mediante la U-Net final.

11\. Seleccionar XGBoost utilizando validation.

12\. Congelar ambos modelos.

13\. Reservar test para evaluación local.



Los hiperparámetros de U-Net utilizados en los folds deberán estar fijados previamente.



Los folds no deberán utilizar el grupo retenido para early stopping.



Utilizar una partición interna agrupada o un número de épocas previamente fijado.



Guardar:



\- oof\_predictions.csv

\- oof\_features.parquet

\- validation\_features.parquet

\- fold\_manifest.csv



Si el presupuesto de GPU no permite tres folds, implementar como alternativa una separación agrupada entre los datos de entrenamiento del segmentador y los datos de entrenamiento del regresor.



Documentar la reducción de datos y sus consecuencias.



No reemplazar silenciosamente las predicciones OOF por predicciones in-sample.



\## 9. Entrenamiento de XGBoost



Utilizar:



&#x20;   xgboost.XGBRegressor



Configuración inicial:



&#x20;   objective: reg:squarederror

&#x20;   n\_estimators: 500

&#x20;   max\_depth: 4

&#x20;   learning\_rate: 0.03

&#x20;   subsample: 0.8

&#x20;   colsample\_bytree: 0.8

&#x20;   reg\_alpha: 0.1

&#x20;   reg\_lambda: 1.0

&#x20;   random\_state: 42

&#x20;   eval\_metric: mae

&#x20;   tree\_method: hist



Utilizar early stopping sobre validation, según la API de la versión instalada.



Permitir entrenamiento CPU.



El entrenamiento de XGBoost no deberá depender obligatoriamente de una GPU.



Realizar una búsqueda acotada de hiperparámetros, evitando sobreajuste al conjunto de validación.



Seleccionar el modelo según MAE gravimétrico de validación.



Guardar:



\- xgboost\_model.json

\- xgboost\_config.yaml

\- feature\_schema.json

\- feature\_importance.csv

\- training\_history.csv



Utilizar el formato nativo de XGBoost para guardar el modelo.



Las predicciones finales podrán limitarse al rango físico \[0, 100], aplicando la misma regla en validación y test.



Registrar cuántas predicciones requirieron clipping.



\## 10. Estructura propuesta del repositorio



Adaptar esta estructura al repositorio existente.



No crear estructuras redundantes si ya existen módulos equivalentes.



&#x20;   project/

&#x20;   ├── README.md

&#x20;   ├── TRAINING\_PLAN.md

&#x20;   ├── requirements.txt

&#x20;   ├── requirements-colab.txt

&#x20;   ├── configs/

&#x20;   │   ├── dataset.yaml

&#x20;   │   ├── unet.yaml

&#x20;   │   ├── xgboost.yaml

&#x20;   │   └── evaluation.yaml

&#x20;   ├── data/

&#x20;   │   ├── raw/

&#x20;   │   ├── processed/

&#x20;   │   └── manifests/

&#x20;   ├── src/

&#x20;   │   ├── data/

&#x20;   │   │   ├── audit.py

&#x20;   │   │   ├── dataset.py

&#x20;   │   │   ├── splits.py

&#x20;   │   │   └── transforms.py

&#x20;   │   ├── models/

&#x20;   │   │   ├── unet.py

&#x20;   │   │   └── xgb\_regressor.py

&#x20;   │   ├── features/

&#x20;   │   │   └── extractor.py

&#x20;   │   ├── training/

&#x20;   │   │   ├── losses.py

&#x20;   │   │   ├── segmentation.py

&#x20;   │   │   ├── oof.py

&#x20;   │   │   └── regression.py

&#x20;   │   ├── evaluation/

&#x20;   │   │   ├── segmentation\_metrics.py

&#x20;   │   │   ├── regression\_metrics.py

&#x20;   │   │   ├── commercial\_metrics.py

&#x20;   │   │   └── plots.py

&#x20;   │   └── inference/

&#x20;   │       └── pipeline.py

&#x20;   ├── scripts/

&#x20;   │   ├── audit\_dataset.py

&#x20;   │   ├── prepare\_dataset.py

&#x20;   │   ├── train\_unet.py

&#x20;   │   ├── generate\_oof\_features.py

&#x20;   │   ├── extract\_features.py

&#x20;   │   ├── train\_xgboost.py

&#x20;   │   ├── evaluate\_models.py

&#x20;   │   ├── predict.py

&#x20;   │   └── export\_artifacts.py

&#x20;   ├── notebooks/

&#x20;   │   ├── 01\_train\_unet.ipynb

&#x20;   │   └── 02\_train\_xgboost.ipynb

&#x20;   ├── models/

&#x20;   │   └── trained/

&#x20;   ├── outputs/

&#x20;   │   ├── metrics/

&#x20;   │   ├── predictions/

&#x20;   │   └── figures/

&#x20;   ├── tests/

&#x20;   └── docs/



Utilizar pathlib para gestionar rutas.



Evitar rutas absolutas dependientes de una computadora específica.



\## 11. Scripts de entrenamiento



Todos los scripts deberán:



\- Poder ejecutarse desde terminal.

\- Utilizar argparse o equivalente.

\- Aceptar archivos YAML de configuración.

\- Mostrar progreso.

\- Generar logs.

\- Detectar CPU o GPU automáticamente.

\- Registrar excepciones claramente.

\- Crear directorios de salida cuando corresponda.

\- Utilizar semillas reproducibles.

\- Evitar sobrescribir experimentos anteriores accidentalmente.



\### 11.1. Auditoría local



Ejemplo:



&#x20;   python scripts/audit\_dataset.py \\

&#x20;       --data-root data/raw \\

&#x20;       --output-dir data/manifests



\### 11.2. Preparación del dataset



&#x20;   python scripts/prepare\_dataset.py \\

&#x20;       --config configs/dataset.yaml



\### 11.3. Entrenamiento U-Net



&#x20;   python scripts/train\_unet.py \\

&#x20;       --config configs/unet.yaml \\

&#x20;       --device auto \\

&#x20;       --output-dir models/trained/unet



\### 11.4. Generación de características OOF



&#x20;   python scripts/generate\_oof\_features.py \\

&#x20;       --config configs/unet.yaml \\

&#x20;       --folds 3 \\

&#x20;       --output-dir outputs/features



\### 11.5. Características de validación



&#x20;   python scripts/extract\_features.py \\

&#x20;       --checkpoint models/trained/unet/best\_model.pt \\

&#x20;       --split validation \\

&#x20;       --output-dir outputs/features



\### 11.6. Entrenamiento XGBoost



&#x20;   python scripts/train\_xgboost.py \\

&#x20;       --config configs/xgboost.yaml \\

&#x20;       --train-features outputs/features/oof\_features.parquet \\

&#x20;       --validation-features outputs/features/validation\_features.parquet \\

&#x20;       --output-dir models/trained/xgboost



Los comandos anteriores son interfaces propuestas.



Ajustarlos a la estructura real del repositorio y documentar los comandos definitivos.



\## 12. Google Colab



Preparar los scripts Python para ejecutarse en Google Colab sin modificaciones manuales de su lógica.



Adicionalmente, generar dos notebooks que funcionen como orquestadores de los scripts.



Los notebooks no deberán duplicar la implementación de los modelos.



\### Notebook 01: Entrenamiento de U-Net



Incluir celdas para:



1\. Verificar GPU disponible.

2\. Montar Google Drive.

3\. Clonar o cargar el repositorio.

4\. Instalar dependencias.

5\. Configurar rutas.

6\. Cargar el manifiesto auditado.

7\. Verificar integridad de archivos.

8\. Visualizar imágenes y máscaras de entrenamiento.

9\. Generar características OOF.

10\. Entrenar la U-Net final.

11\. Visualizar curvas de entrenamiento y validación.

12\. Guardar checkpoints y características OOF en Drive.

13\. Exportar artefactos.



\### Notebook 02: Entrenamiento de XGBoost



Incluir celdas para:



1\. Montar Google Drive.

2\. Cargar el repositorio.

3\. Instalar dependencias.

4\. Cargar la U-Net entrenada.

5\. Cargar características OOF.

6\. Generar características de validation.

7\. Entrenar XGBoost.

8\. Evaluar sobre validation.

9\. Visualizar importancia de características.

10\. Exportar el modelo.

11\. Empaquetar los artefactos para descargar.



\### Consideraciones de Colab



\- No hardcodear credenciales de Kaggle o GitHub.

\- Utilizar Colab Secrets cuando sea necesario.

\- Guardar checkpoints periódicamente en Drive.

\- Permitir reanudar entrenamientos interrumpidos.

\- Copiar temporalmente el dataset al almacenamiento local de Colab cuando resulte conveniente para mejorar la velocidad.

\- No evaluar el conjunto de test desde los notebooks.

\- Mantener las particiones generadas localmente.

\- No regenerar splits en Colab.



\## 13. Exportación de modelos



Generar un paquete ZIP portable:



&#x20;   trained\_models.zip



Contenido mínimo:



&#x20;   trained\_models/

&#x20;   ├── unet/

&#x20;   │   ├── best\_model.pt

&#x20;   │   ├── model\_config.yaml

&#x20;   │   ├── preprocessing\_config.json

&#x20;   │   ├── class\_mapping.json

&#x20;   │   └── training\_history.csv

&#x20;   ├── xgboost/

&#x20;   │   ├── xgboost\_model.json

&#x20;   │   ├── xgboost\_config.yaml

&#x20;   │   ├── feature\_schema.json

&#x20;   │   └── feature\_importance.csv

&#x20;   ├── manifests/

&#x20;   │   ├── dataset\_manifest.csv

&#x20;   │   └── fold\_manifest.csv

&#x20;   ├── baseline.json

&#x20;   ├── evaluation\_config.yaml

&#x20;   ├── training\_metadata.json

&#x20;   ├── requirements-lock.txt

&#x20;   └── README.md



Registrar:



\- Fecha de entrenamiento.

\- Commit del repositorio.

\- Versiones de dependencias.

\- Semillas.

\- Hardware utilizado.

\- Tiempo de entrenamiento.

\- Hiperparámetros.

\- Hash del manifiesto.

\- Hash de los modelos.

\- Versión del dataset.



El paquete no deberá incluir el dataset completo.



\## 14. Evaluación local posterior al entrenamiento



Una vez descargados los modelos desde Colab, deberá ser posible descomprimirlos dentro del proyecto y ejecutar la evaluación sin reentrenar.



Comando propuesto:



&#x20;   python scripts/evaluate\_models.py \\

&#x20;       --models-dir models/trained \\

&#x20;       --data-root data/raw \\

&#x20;       --split test \\

&#x20;       --device auto \\

&#x20;       --output-dir outputs/evaluation



La evaluación deberá utilizar:



\- El mismo manifiesto.

\- El mismo preprocesamiento.

\- La misma arquitectura.

\- Las mismas clases.

\- El mismo orden de características.

\- Los modelos congelados.



Permitir evaluación completamente en CPU.



Comparar:



1\. Baseline constante.

2\. U-Net + proporción de área.

3\. U-Net + XGBoost.



\## 15. Métricas de regresión



Calcular para cada modelo:



\### MAE



&#x20;   MAE = mean(abs(y\_pred - y\_true))



\### RMSE



&#x20;   RMSE = sqrt(mean((y\_pred - y\_true)^2))



\### Coeficiente de determinación



&#x20;   R² = 1 - SS\_res / SS\_tot



\### Sesgo



&#x20;   Bias = mean(y\_pred - y\_true)



\### Métricas adicionales



\- Mediana del error absoluto.

\- Percentil 90 del error absoluto.

\- Percentil 95 del error absoluto.

\- Error absoluto máximo.

\- MAPE, únicamente cuando y\_true > 0.

\- MAE específico para muestras sin materias extrañas.

\- Cobertura de predicciones válidas.

\- Latencia de inferencia.

\- Tamaño del modelo.



Reportar MAE, RMSE, sesgo y percentiles en puntos porcentuales.



No utilizar 100 - MAPE como única medida de precisión.



El MAPE puede resultar inestable para concentraciones cercanas a cero.



Cuando existan múltiples fotografías de una muestra física, aplicar una regla de agregación fijada previamente y calcular las métricas principales por muestra.



Calcular intervalos de confianza del 95% mediante bootstrap agrupado, utilizando inicialmente 1000 remuestreos.



Utilizar los mismos grupos remuestreados para comparar modelos.



\## 16. Evaluación comercial y agronómica



Considerar los siguientes límites de materias extrañas para trigo, sujetos a confirmación de la normativa aplicable:



&#x20;   Grado 1: hasta 0.20%

&#x20;   Grado 2: hasta 0.80%

&#x20;   Grado 3: hasta 1.50%

&#x20;   Fuera de estándar: superior a 1.50%



Estos límites representan exclusivamente el criterio correspondiente a materias extrañas.



No implican la clasificación comercial integral del trigo, que depende también de otros parámetros.



Implementar una función:



&#x20;   classify\_impurity\_grade(weight\_pct)



Utilizar la misma función para valores reales y predichos.



\### 16.1. Concordancia comercial



Calcular:



&#x20;   concordance = 100 \* correct\_decisions / total\_decisions



Objetivos preliminares:



&#x20;   concordance\_minimum: 97%

&#x20;   concordance\_desirable: 98%



Generar:



\- Accuracy de clasificación por materias extrañas.

\- Balanced Accuracy.

\- Precision por categoría.

\- Recall por categoría.

\- F1-score por categoría.

\- Macro F1.

\- Matriz de confusión.

\- Sensibilidad para detectar muestras fuera de estándar.

\- Especificidad.

\- Falsos negativos fuera de estándar.

\- Falsos positivos fuera de estándar.



Reportar intervalos de confianza y cantidad de muestras por categoría.



\### 16.2. Objetivos gravimétricos preliminares



&#x20;   MAE <= 0.10 pp

&#x20;   P95 absolute error <= 0.20 pp

&#x20;   Sensitivity out-of-standard >= 98%



Estos objetivos deberán validarse con la acopiadora.



No presentar estos valores como requisitos normativos.



\### 16.3. Concordancia dentro de tolerancias



Calcular adicionalmente:



&#x20;   Accuracy\_at\_005pp

&#x20;   Accuracy\_at\_010pp

&#x20;   Accuracy\_at\_020pp



Definición:



&#x20;   Accuracy\_at\_tolerance =

&#x20;       100 \* count(abs(y\_pred - y\_true) <= tolerance) / N



Esto permitirá interpretar el requisito del 97-98% desde una perspectiva gravimétrica además de comercial.



\### 16.4. Análisis cercano a los límites



Evaluar específicamente el desempeño alrededor de:



\- 0.20%.

\- 0.80%.

\- 1.50%.



Utilizar ventanas configurables, inicialmente ±0.10 pp y ±0.20 pp.



Informar cuántas muestras existen dentro de cada ventana.



Si el dataset no contiene suficientes muestras cercanas a los límites, declarar que la aptitud comercial no puede determinarse adecuadamente.



\### 16.5. Zona de revisión manual



Implementar opcionalmente un mecanismo de derivación a revisión manual para predicciones cercanas a los límites.



Los márgenes deberán calibrarse exclusivamente con validation.



Reportar:



\- Porcentaje de muestras automatizadas.

\- Porcentaje derivado a revisión manual.

\- Concordancia sobre muestras automatizadas.

\- Concordancia sobre el conjunto completo cuando exista referencia.

\- Riesgo de clasificación incorrecta.



No mejorar artificialmente la concordancia excluyendo muestras difíciles sin reportar la cobertura.



\## 17. Visualizaciones



Generar automáticamente archivos PNG de alta resolución.



\### Segmentación



\- Imagen original.

\- Máscara real.

\- Máscara predicha.

\- Superposición de segmentación.

\- Comparación visual de errores.

\- Curvas de loss.

\- Curvas de Dice.

\- Curvas de IoU.



\### Regresión



\- Valores reales vs. predichos.

\- Línea de identidad y = x.

\- Histograma de errores.

\- Distribución de errores absolutos.

\- Boxplot comparativo.

\- Error vs. concentración real.

\- Gráfico de residuos.

\- Bland-Altman.

\- Comparación de MAE.

\- Comparación de RMSE.

\- Comparación de R².

\- Importancia de características de XGBoost.



\### Evaluación comercial



\- Matriz de confusión de cada modelo.

\- Concordancia comercial por modelo.

\- Recall por categoría.

\- Desempeño cercano a los límites comerciales.

\- Concordancia en función de la tolerancia gravimétrica.

\- Concordancia vs. cobertura de automatización.



Incluir títulos, unidades, leyendas y nombres de modelos.



Guardar figuras con una resolución mínima de 300 dpi.



\## 18. Archivos de resultados



Generar:



&#x20;   outputs/evaluation/

&#x20;   ├── metrics\_summary.csv

&#x20;   ├── metrics\_summary.json

&#x20;   ├── segmentation\_metrics.csv

&#x20;   ├── commercial\_metrics.csv

&#x20;   ├── metrics\_by\_concentration.csv

&#x20;   ├── metrics\_by\_impurity\_type.csv

&#x20;   ├── predictions.csv

&#x20;   ├── confidence\_intervals.csv

&#x20;   ├── technical\_failures.csv

&#x20;   ├── latency\_metrics.csv

&#x20;   ├── evaluation\_report.md

&#x20;   └── figures/



El archivo predictions.csv deberá contener:



\- sample\_id

\- group\_id

\- y\_true

\- y\_pred\_baseline

\- y\_pred\_unet\_area

\- y\_pred\_xgboost

\- absolute\_error\_baseline

\- absolute\_error\_unet

\- absolute\_error\_xgboost

\- true\_impurity\_grade

\- predicted\_grade\_baseline

\- predicted\_grade\_unet

\- predicted\_grade\_xgboost

\- prediction\_status



Incluir rutas de imágenes cuando corresponda.



No generar resultados ficticios antes de ejecutar la evaluación real.



\## 19. Inferencia sobre nuevas imágenes



Implementar:



&#x20;   python scripts/predict.py \\

&#x20;       --image path/to/image.jpg \\

&#x20;       --models-dir models/trained \\

&#x20;       --output-dir outputs/inference



La inferencia deberá producir:



\- Máscara de segmentación.

\- Imagen con overlay.

\- Porcentaje estimado por área.

\- Porcentaje estimado por XGBoost.

\- Categoría correspondiente a materias extrañas.

\- Indicación de revisión manual, si corresponde.

\- Tiempo de inferencia.

\- Archivo JSON con resultados.



Permitir posteriormente inferencia por directorio.



No utilizar máscaras reales ni etiquetas de peso durante la inferencia.



\## 20. Testing



Utilizar pytest.



Implementar pruebas para:



\- Correspondencia imagen-máscara.

\- Conversión de etiquetas.

\- Mapeo de clases.

\- Cálculo de proporciones de área.

\- Exclusión del fondo.

\- Exclusión del padding.

\- Extracción de características.

\- Orden de características.

\- Manejo de máscaras vacías.

\- Cálculo de MAE.

\- Cálculo de RMSE.

\- Clasificación por límites comerciales.

\- Casos exactamente iguales a los límites.

\- Prevención de fuga entre particiones.

\- Prevención de fuga entre folds OOF.

\- Guardado y carga de modelos.

\- Inferencia CPU.

\- Compatibilidad de rutas Windows y Linux.



Ejecutar smoke tests con datos sintéticos claramente identificados.



Los datos sintéticos se utilizarán exclusivamente para verificar el funcionamiento del código.



No utilizarlos para reportar resultados científicos.



\## 21. Reproducibilidad y Git



Configurar .gitignore para excluir:



\- Dataset original.

\- Dataset procesado de gran tamaño.

\- Checkpoints.

\- Modelos entrenados.

\- Archivos ZIP.

\- Credenciales.

\- Entornos virtuales.

\- Cachés.

\- Archivos temporales.

\- Logs voluminosos.



Versionar:



\- Código fuente.

\- Configuraciones.

\- Notebooks.

\- Tests.

\- Documentación.

\- Manifiestos cuando su licencia lo permita.

\- Resultados agregados autorizados.



No subir archivos pesados directamente a GitHub.



No realizar commits ni pushes sin autorización explícita.



Registrar las decisiones técnicas en:



&#x20;   docs/decisions.md



Registrar los experimentos en:



&#x20;   docs/experiments.md



\## 22. Alcance y limitaciones



En esta etapa no implementar:



\- ResNet18 de regresión directa.

\- Reproducción completa de SNTP.

\- Aplicación web.

\- Interfaz gráfica.

\- API REST.

\- Integración con cámaras industriales.

\- Despliegue en Jetson.

\- Base de datos de producción.



Mantener una arquitectura modular que permita incorporar estas funcionalidades posteriormente.



El desempeño sobre un dataset público no demuestra automáticamente la aptitud comercial del sistema en una acopiadora argentina.



La validación definitiva requerirá muestras locales, referencias gravimétricas verificadas y evaluación independiente.



\## 23. Orden de implementación



\### Fase 1: Auditoría



\- Inspeccionar repositorio.

\- Inspeccionar dataset.

\- Verificar etiquetas gravimétricas.

\- Verificar máscaras.

\- Generar informe de auditoría.

\- Identificar bloqueos.



\### Fase 2: Preparación



\- Generar manifiesto.

\- Generar particiones agrupadas.

\- Implementar Dataset y DataLoader.

\- Implementar transformaciones.

\- Implementar baseline.



\### Fase 3: Segmentación



\- Implementar U-Net.

\- Implementar losses.

\- Implementar métricas.

\- Implementar entrenamiento.

\- Implementar checkpoints.



\### Fase 4: Regresión



\- Implementar extracción de características.

\- Implementar predicciones OOF.

\- Implementar XGBoost.

\- Implementar exportación.



\### Fase 5: Colab



\- Preparar dependencias.

\- Generar notebooks.

\- Documentar ejecución.

\- Verificar portabilidad.



\### Fase 6: Evaluación local



\- Implementar carga de modelos.

\- Implementar métricas de regresión.

\- Implementar métricas comerciales.

\- Implementar visualizaciones.

\- Implementar generación de informes.



\### Fase 7: Verificación



\- Ejecutar tests.

\- Ejecutar smoke tests.

\- Verificar documentación.

\- Verificar comandos CLI.

\- Verificar exportación e importación.



\## 24. Criterios de aceptación del desarrollo



El desarrollo estará completo cuando:



\- El dataset haya sido auditado.

\- Las etiquetas gravimétricas hayan sido verificadas o su ausencia documentada.

\- Exista una partición reproducible.

\- U-Net pueda entrenarse en Colab.

\- Se puedan generar características OOF.

\- XGBoost pueda entrenarse en Colab.

\- Los modelos puedan exportarse.

\- Los modelos puedan importarse localmente.

\- La evaluación local no requiera reentrenamiento.

\- Las métricas y figuras puedan generarse automáticamente.

\- Los tests principales funcionen.

\- Exista documentación suficiente para reproducir todo el procedimiento.



\## 25. Entrega esperada del agente



Al finalizar la implementación, presentar:



1\. Resumen de la auditoría del dataset.

2\. Archivos creados.

3\. Archivos modificados.

4\. Arquitecturas implementadas.

5\. Dependencias necesarias.

6\. Resultado de los tests.

7\. Instrucciones exactas para entrenar en Colab.

8\. Instrucciones para descargar los modelos.

9\. Instrucciones para importar los modelos localmente.

10\. Comando exacto para evaluar el conjunto de test.

11\. Limitaciones y bloqueos pendientes.



No ejecutar entrenamientos completos.



No inventar métricas.



No modificar el alcance sin justificarlo.



Comenzar inspeccionando el repositorio y el dataset real antes de implementar.



