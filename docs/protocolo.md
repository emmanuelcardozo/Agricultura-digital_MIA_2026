# Protocolo experimental propuesto

## Alcance y condición de continuidad

Estimar porcentaje en masa y convertirlo a gramos usando la masa total medida. El cultivo inicial es trigo. Antes de entrenar deben existir pesajes verificables asociados al material efectivamente fotografiado e identificadores que permitan separar muestras independientes.

La taxonomía debe distinguir defectos del grano y materias extrañas. Granos negros, partidos, tierra y otros componentes son categorías candidatas. Registrar criterios visuales y reglas para casos ambiguos; evitar que un mismo fragmento se cuente en dos categorías. La clasificación comercial aplicable queda pendiente de definición y fuentes.

## Captura y referencia propia

1. Identificar la muestra del calado, su lote y sesión sin publicar datos comerciales identificables.
2. Registrar procedimiento de obtención y homogeneización de la submuestra, incluyendo el vínculo con el calado. No asumir representatividad sin describir el muestreo.
3. Preparar una muestra nominal de 50 g o 100 g y registrar la masa real con balanza tarada. Documentar resolución y controles del instrumento.
4. Extender todo el material en una bandeja de fondo uniforme con iluminación y geometría estables; evitar pérdidas, superposición y objetos ajenos a la muestra.
5. Capturar la muestra completa. Registrar escala, cámara y condiciones. Una nueva disposición de la misma mezcla sigue siendo la misma muestra física.
6. Separar manualmente las categorías definidas y pesarlas. Registrar masa del grano restante y verificar balance de masas con tolerancia documentada. Revisar casos dudosos.
7. Asociar imágenes, masas y anotaciones mediante identificadores. Una etiqueta ambigua queda pendiente o excluida con motivo; no se inventa.

## Auditoría de datos públicos

Confirmar acceso, versión, permisos de uso, clases, escala de etiquetas y agrupación de vistas. Revisar si los pesos representan la mezcla fotografiada y si hay grupos independientes suficientes. Registrar hallazgos en `decisions.md`.

La existencia de máscaras no garantiza etiquetas gravimétricas. Si éstas faltan, detener la regresión de masa sobre esa fuente y proponer recolección propia o revisión del alcance. No mezclar cultivos, categorías o protocolos incompatibles sin justificarlo.

## Preparación y partición

Buscar duplicados y relaciones por lote o sesión. Mantener originales inmutables y registrar exclusiones antes de evaluar. Partir aproximadamente 60/20/20 por grupos, sujeto a disponibilidad y distribución del objetivo; fijar semilla y manifiesto.

Evitar fuga de etiquetas mediante balanzas visibles, textos, nombres de archivo y metadatos. Ajustar normalización, selección de características e hiperparámetros usando entrenamiento y validación según corresponda. Mantener la prueba reservada.

Preservar toda la muestra y la proporción geométrica al redimensionar; excluir fondo y relleno del cálculo de área. Rotaciones y reflexiones pueden conservar la etiqueta si no eliminan material. No asignar el porcentaje de toda la muestra a un recorte que cambia su composición.

## Métodos y comparación

- Referencia: mediana de porcentajes de entrenamiento.
- A: segmentador compacto y proporción de área objetivo sobre área de material, excluyendo fondo. Una máscara sin material produce un fallo registrado, no una estimación cero.
- B: mismo segmentador más descriptores visuales y regresión XGBoost. Para entrenamiento del regresor, usar predicciones fuera de pliegue agrupadas; luego congelar el segmentador ajustado con entrenamiento para procesar validación y prueba. Si no es viable, documentar una separación interna alternativa.
- C: CNN preentrenada con cabeza de regresión y salida acotada al rango físico; seleccionar el ajuste con validación.

Los pesos medidos y la masa nominal no se utilizarán como atajos para predecir la proporción. La masa total real se usa para convertir el porcentaje predicho a gramos. Cualquier cambio de entradas debe registrarse como una nueva decisión experimental.

Definir arquitectura, versiones, presupuesto de ajuste y parada antes del test. Compartir particiones y reportar costos completos. No se presupone que un método aprendido mejore al estimador por área.

## Evaluación y cierre

Congelar modelos y reglas de agregación de vistas antes de evaluar. La unidad principal es la muestra física, con igual peso por muestra. Calcular MAE, RMSE y sesgo en puntos porcentuales; MAE en gramos; cobertura y fallos. Un sesgo positivo indica sobreestimación.

Desagregar por masa nominal, composición y condiciones cuando haya soporte suficiente. Usar IoU por clase y mIoU para evaluar segmentación por separado. Si se estiman intervalos, remuestrear grupos independientes y documentar su número efectivo.

El informe incluirá datos realmente utilizados, exclusiones, particiones, métricas, incertidumbre, errores representativos y latencia en hardware identificado. La falta de datos adecuados o de evidencia de mejora es un resultado que debe documentarse. No hay un umbral de aceptación comercial establecido.

## Etapa comercial pendiente

Antes de convertir estimaciones a descuentos, definir fuentes y versiones de reglas aplicables, cultivo, categorías, tolerancias, unidades de cotización y tratamiento conjunto de defectos. La incertidumbre de medición y la representatividad de la muestra deben evaluarse. El prototipo actual no implementa descuentos ni extrapolación validada a la carga completa.
