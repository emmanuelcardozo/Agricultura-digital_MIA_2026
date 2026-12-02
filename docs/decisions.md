# Registro de decisiones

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
