# Registro de decisiones

## D004 - Flujo TRAINING_PLAN implementado (2026-12-02)

- Implementar mediana, U-Net + área y U-Net + XGBoost; posponer CNN directa conforme al alcance del plan actual.
- Usar la estructura existente src/, scripts/, configs/ y notebooks/; Colab consume exactamente los mismos módulos que la inferencia local.
- Referencia: tasas TXT del dataset SNTP, convertidas de fracción a porcentaje según el método gravimétrico documentado por los autores. Las masas originales individuales no están disponibles.
- Mantener clases originales y verificar colores con anotaciones; excluir 3 anotaciones con formas no poligonales para revisión.
- Congelar 477/160/160 registros válidos, semilla 42, y 3 folds agrupados internos. Ningún test participa de selección. OOF usa épocas fijas, sin validar sobre su retenido.
- Sin IDs físicos, usar hashes por imagen como grupos y declarar independencia no verificada. No confundir deduplicación exacta con independencia.
- No presentar aptitud comercial: no hay muestras cerca de los umbrales propuestos y todos los porcentajes válidos superan 1,50%.
- Licencia y versión del dataset, revisión visual completa e independencia física siguen pendientes. No redistribuir datos/manifiestos automáticamente.
- No ejecutar entrenamiento real local, commits ni pushes. Pruebas CPU sintéticas permitidas por el plan.
- Procedimiento, detalles y limitaciones: [training.md](training.md).

## D001 - Alcance inicial del repositorio

- Estado: adoptada para la estructura inicial.
- Contexto: Trabajo Integrador de Agricultura Digital, Maestría en IA de FIUBA.
- Decisión: comenzar con trigo, siguiendo la propuesta original, y explicitar muestras nominales propias de 50 g o 100 g con masa real medida.
- Consecuencia: otros cultivos, masas y condiciones requieren evaluación independiente.

## D002 - Variable objetivo

- Estado: adoptada metodológicamente, pendiente de datos.
- Decisión: estimar porcentaje en masa y convertir a gramos usando la masa total medida. Comparar área, regresión calibrada y CNN contra una mediana de entrenamiento.
- Consecuencia: no usar área como etiqueta de peso ni reportar resultados sin pesajes verificables.

## D003 - Publicación de archivos

- Estado: adoptada para la estructura inicial.
- Decisión: conservar las propuestas Word y PDF en su ubicación original; ignorar datos locales y pesos de modelos por defecto.
- Consecuencia: revisar los documentos antes de publicar y respaldar datos ignorados fuera de Git. Elegir licencia y agregar URL definitiva de GitHub a la cita cuando se disponga de ellas.

## Pendientes que deben resolverse

- Taxonomía definitiva y reglas para categorías solapadas o ambiguas.
- Dataset utilizable: acceso, versión, permisos, clases, masas e independencia.
- Disponibilidad de muestras propias, balanza y protocolo de calado y captura.
- Cantidad de muestras independientes y composición de cada partición.
- Entorno, versiones de software, hardware y presupuesto de experimentación.
- Reglas y fuentes para una eventual aplicación de descuentos comerciales.

## Plantilla para nuevas decisiones

### DXXX - Título

- Fecha:
- Estado: propuesta / adoptada / reemplazada.
- Contexto y evidencia:
- Decisión y justificación:
- Alternativas consideradas:
- Consecuencias y limitaciones:
- Archivos, experimento o commit relacionados:
