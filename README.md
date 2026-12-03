# Agricultura Digital: estimación de masa de defectos y materias extrañas mediante visión por computadora

Trabajo Integrador de **Agricultura Digital**, **Maestría en Inteligencia Artificial de la Facultad de Ingeniería de la Universidad de Buenos Aires (FIUBA)**.

**Autor:** Esp. Ing. Emmanuel Cardozo  
**Estado:** flujo de entrenamiento e inferencia implementado y probado con datos sintéticos; entrenamiento real en Colab y validación experimental pendientes.

## Entrenamiento e implementación actual

Leer [docs/training.md](docs/training.md) para la auditoría real, limitaciones, instalación, comandos y procedimiento de Colab. Los módulos Python están en **`src/`**, los comandos en **`scripts/`** y los notebooks son [01_train_unet.ipynb](notebooks/01_train_unet.ipynb) y [02_train_xgboost.ipynb](notebooks/02_train_xgboost.ipynb).

Se implementaron mediana, U-Net + área y U-Net + XGBoost con tres folds OOF agrupados, exportación ZIP e inferencia/evaluación CPU. El alcance vigente de `TRAINING_PLAN.md` posterga la CNN directa mencionada en la propuesta original que se describe más abajo.

La copia local contiene 800 imágenes; 797 registros pasaron la auditoría y quedaron en particiones congeladas 477/160/160. No hay referencias cerca de los límites comerciales propuestos ni metadatos que demuestren independencia física. No hay modelos entrenados reales ni métricas científicas disponibles.

## Problema

En la recepción de un camión de granos, el análisis de una muestra obtenida del calado permite estudiar la composición de la mercadería. Este proyecto propone un sistema de visión por computadora para **estimar indirectamente la masa y el porcentaje en masa de componentes de interés en muestras de 50 g o 100 g**, como granos negros, granos partidos, tierra y otros materiales.

La finalidad es explorar un instrumento de apoyo al análisis de calidad que, en una etapa posterior, pueda aportar información para calcular descuentos sobre el valor de la carga. La representatividad del calado y la relación entre la muestra analizada y el camión deben documentarse: una imagen de una muestra no demuestra por sí sola la composición de toda la carga.

El alcance inicial toma **trigo** como cultivo de estudio, en continuidad con la propuesta existente. La incorporación de otros cultivos o categorías requerirá datos y validación propios. Los granos defectuosos y las materias extrañas se registrarán por separado; su agrupación y su tratamiento comercial deben definirse para cada cultivo y criterio de evaluación.

## Objetivo general

Desarrollar y evaluar un prototipo reproducible que estime, a partir de imágenes RGB, la masa de componentes de interés y su proporción respecto de la masa total de una muestra pesada.

## Objetivos específicos

- Definir las categorías visuales y el protocolo de adquisición, separación y pesaje de referencia.
- Auditar disponibilidad, permisos de uso, etiquetas gravimétricas y correspondencia entre imágenes y muestras físicas.
- Comparar un predictor constante y tres enfoques: proporción de área segmentada, segmentación con regresión XGBoost y regresión directa con una CNN.
- Evaluar el error sobre muestras independientes y analizar el efecto de iluminación, oclusión, composición y masa total.
- Documentar código, configuración, particiones, experimentos y limitaciones para permitir la reproducción del trabajo.

## Entrada, salida y magnitudes

**Entrada prevista:** una o más imágenes RGB de toda la muestra, masa total medida con balanza e identificador de muestra. La captura debe conservar todo el material pesado dentro del campo visual, preferentemente extendido en una capa sin superposiciones.

**Salida prevista:** porcentaje en masa estimado de los componentes definidos, masa estimada en gramos y registro de fallos o condiciones de captura inválidas. Las salidas por categoría sólo se evaluarán cuando existan etiquetas gravimétricas por categoría.

Para una muestra con masa total medida `m_total_g` y masa de referencia de componentes de interés `m_objetivo_g`:

```text
porcentaje_masa = 100 * m_objetivo_g / m_total_g
masa_estimada_g = porcentaje_estimado * m_total_g / 100
```

Se usará la masa efectivamente pesada, aunque la muestra nominal sea de 50 g o 100 g. Por ejemplo, un 2 % estimado representa 1 g en una muestra de 50 g y 2 g en una muestra de 100 g. Es un ejemplo aritmético, no un resultado experimental.

La proporción de píxeles o área visible **no equivale automáticamente a proporción en masa**: influyen la densidad, el espesor y la oclusión. La conversión debe contrastarse con pesajes independientes.

## Metodología propuesta

1. **Datos y referencia:** inventariar imágenes y registrar masas de la muestra y de las fracciones separadas. Verificar que la imagen representa exactamente el material pesado.
2. **Taxonomía y depuración:** definir clases sin doble conteo, revisar anotaciones y evitar que balanzas, textos o nombres de archivo revelen la respuesta.
3. **Particiones:** separar entrenamiento, validación y prueba por muestra física; agrupar lotes o sesiones cuando exista dependencia. Mantener juntas todas las vistas y transformaciones de una misma muestra.
4. **Referencia constante:** predecir la mediana del porcentaje de entrenamiento.
5. **Modelo A:** segmentar y usar la proporción de área de los componentes de interés como aproximación inicial, excluyendo el fondo.
6. **Modelo B:** calibrar la relación entre características visuales y porcentaje gravimétrico mediante XGBoost. Generar características de entrenamiento con segmentaciones fuera de pliegue para reducir el optimismo.
7. **Modelo C:** evaluar una CNN preentrenada con salida de regresión para estimar el porcentaje directamente.
8. **Evaluación:** congelar la selección de modelos antes de abrir la prueba y comparar sobre los mismos grupos independientes.

El protocolo se desarrolla en [docs/protocolo.md](docs/protocolo.md). Las decisiones se registran en [docs/decisions.md](docs/decisions.md).

## Datos

Se contemplan dos fuentes: muestras propias de 50 g y 100 g con pesajes de referencia y un dataset público candidato mencionado en la propuesta. Su descarga, licencia, contenido y aptitud para estimar masa están pendientes de auditoría. No se presupone que el dataset público incluya las masas nominales o todas las clases planteadas aquí.

Si sólo existen máscaras de segmentación y faltan masas verificables, no se crearán etiquetas de peso a partir del área. En ese caso se revisará el alcance antes de entrenar un estimador gravimétrico.

Las imágenes, etiquetas privadas, modelos entrenados y resultados voluminosos se mantienen fuera de Git por defecto. Consultar [data/README.md](data/README.md) para su organización y [docs/referencias.md](docs/referencias.md) para las fuentes candidatas.

## Evaluación prevista

- **Principal:** MAE del porcentaje en masa, expresado en puntos porcentuales.
- **Complementarias:** RMSE y sesgo en puntos porcentuales; MAE en gramos usando la masa real de cada muestra; cobertura y fallos técnicos.
- **Segmentación:** IoU por clase y mIoU, cuando existan máscaras de referencia.
- **Desagregación:** resultados para muestras nominales de 50 g y 100 g, composición y condiciones de captura, si hay suficientes muestras.
- **Costo:** latencia, hardware y tiempo de entrenamiento.

Con varias vistas se agregan las predicciones por muestra según una regla fijada antes de evaluar. Se reporta el número de muestras independientes y, cuando sea viable, incertidumbre mediante remuestreo por grupos. No hay métricas experimentales disponibles todavía.

## Organización del repositorio

```text
.
├── README.md
├── CITATION.cff
├── CONTRIBUTING.md
├── .github/                 # Plantillas de issues y pull requests
├── configs/                 # Configuración inicial del protocolo
├── data/                    # Guía; datos locales ignorados por Git
├── docs/                    # Protocolo, decisiones y fuentes
├── models/                  # Guía; pesos locales ignorados por Git
├── notebooks/               # Exploración futura
├── reports/                 # Informes y resultados revisados
├── src/                     # Implementación futura
├── tests/                   # Verificaciones futuras
├── TF_Cardozo_V1.docx        # Propuesta original editable
└── TF_Cardozo_V1.pdf         # Propuesta original
```

## Cómo comenzar

1. Leer el protocolo y completar las decisiones pendientes de cultivo, clases, datos y captura.
2. Organizar los archivos locales según `data/README.md` y completar la auditoría antes de entrenar.
3. Revisar [configs/proyecto.json](configs/proyecto.json), que documenta parámetros iniciales; todavía no hay un programa que lo consuma.
4. Implementar el flujo indicado en `src/README.md`, seleccionar el entorno y fijar las versiones de dependencias efectivamente utilizadas.
5. Registrar cada ejecución con [docs/experiment-template.md](docs/experiment-template.md).

La implementación Python y las dependencias están disponibles; seguir [docs/training.md](docs/training.md). Las secciones de propuesta conservan el contexto histórico, mientras que `TRAINING_PLAN.md` define el alcance implementado actual.

## Subir a GitHub

Crear un repositorio vacío en GitHub, sin agregar otro README. Desde esta carpeta, con Git instalado, ejecutar los comandos que correspondan al estado local:

```powershell
# Sólo si todavía no existe un repositorio Git local:
git init -b main

git status
git add .
git diff --cached --stat
git commit -m "Estructura inicial del trabajo integrador de Agricultura Digital"
git remote add origin https://github.com/TU_USUARIO/TU_REPOSITORIO.git
git push -u origin main
```

Reemplazar la URL por la del repositorio creado y revisar los archivos preparados antes del commit, incluidos los documentos originales. La publicación requiere la cuenta y autenticación de su propietario. Si ya existe un remoto `origin`, consultar `git remote -v` antes de modificarlo.

## Plan de trabajo y entregables

- **Etapa 1:** auditoría de datos, definición de clases y protocolo de captura y pesaje.
- **Etapa 2:** particiones, referencia constante y estimación por área.
- **Etapa 3:** regresión calibrada y CNN, según disponibilidad de datos y cómputo.
- **Etapa 4:** evaluación final, análisis de errores, informe y presentación.

Los entregables serán el código reproducible, configuración del entorno, registro de datos y particiones autorizado para difusión, comparación experimental e informe académico. Las variantes no completadas se identificarán como pendientes.

## Alcance y limitaciones

El prototipo es académico. Su desempeño deberá demostrarse con mediciones y no se considera validado para liquidaciones comerciales. La aplicación de descuentos requiere definir el cultivo, las categorías, las tolerancias y las reglas comerciales aplicables, con sus fuentes y versiones; ese módulo queda pendiente. No se asume una relación lineal entre porcentaje observado y descuento monetario.

La generalización a otros camiones, lotes, cultivos, cámaras o masas requiere evaluación independiente. La trazabilidad del calado, el pesaje y la captura forma parte del problema, además del modelo visual.

## Autoría, referencias y condiciones de uso

La propuesta original se conserva en los documentos Word y PDF de la raíz. El README amplía su contexto a muestras de calado y al uso previsto indicado para este trabajo. Las fuentes candidatas están en `docs/referencias.md`; deben verificarse antes de usarlas como evidencia.

La licencia de publicación del trabajo está pendiente de elección por el autor; no se incluye una licencia de código abierto por defecto. Los datos y materiales de terceros conservan sus propias condiciones de uso. Para citar el proyecto, consultar [CITATION.cff](CITATION.cff). Documentar la asistencia de IA conforme a las pautas de la asignatura.
