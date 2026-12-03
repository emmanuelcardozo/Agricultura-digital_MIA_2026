# Datos locales y trazabilidad

Git ignora el contenido de esta carpeta salvo esta guía. Crear las subcarpetas cuando se incorporen datos:

- `raw/`: originales inmutables: imágenes, máscaras y archivos provistos por la fuente.
- `interim/`: saneamiento, normalización y anotaciones en revisión.
- `processed/`: entradas preparadas para modelado.
- `metadata/`: inventario, pesajes, particiones, exclusiones y auditoría de licencia.

La copia local actual está en `Wheat_images_with_impurity/`; la auditoría y las particiones congeladas están en `manifests/`. Estas carpetas están ignoradas por Git y deben copiarse por separado a Colab. Consultar [docs/training.md](../docs/training.md) para los hallazgos reales. Los archivos locales deben contar con respaldo independiente: Git no respalda lo que está ignorado.

## Registros mínimos

Mantener registros vinculados mediante identificadores opacos. Las etiquetas de masa se almacenan separadas de las entradas visuales y no se usan como características del modelo.

### Muestras

- `sample_id`: identificador único de la muestra física.
- `lot_id`, `session_id`: lote y sesión; usar identificadores disociados de información comercial.
- `crop`: cultivo y, cuando se conozca, variedad.
- `nominal_mass_g`: 50 o 100 para el protocolo propio.
- `total_mass_g`: masa total efectivamente pesada, positiva.
- `target_mass_g`: masa de la unión de categorías objetivo, sin doble conteo.
- `target_pct`: `100 * target_mass_g / total_mass_g`.
- Masas por categoría cuando exista separación y pesaje por clase.
- Resolución de balanza, control de tara, repetición y responsable de revisión.

### Imágenes

- `image_id`, `sample_id`, ruta relativa y SHA-256.
- Fecha, cámara, resolución, iluminación, fondo y escala de captura.
- Ruta de máscara, versión de anotación y taxonomía, si corresponde.
- Estado de revisión, exclusión y motivo; evidencia de que todo el material pesado está representado.

### Particiones y procedencia

- `sample_id`, grupo de independencia y partición: entrenamiento, validación o prueba.
- Fuente, versión o fecha de descarga, condiciones de uso y comprobación de integridad.
- Relación entre duplicados, múltiples vistas, recortes y sus muestras originales.

## Validaciones antes de entrenar

Comprobar identificadores únicos, archivos presentes y correspondencia imagen-muestra-pesaje. Exigir `0 <= target_mass_g <= total_mass_g` y porcentajes entre 0 y 100. Usar tolerancias acordes con la resolución de la balanza para el balance de masas y registrar discrepancias. No reemplazar datos faltantes por ceros.

Verificar que las clases agregadas no se superponen y que ningún grupo cruza particiones. Los nombres, carpetas o elementos visibles que revelen la etiqueta deben corregirse mediante un procedimiento documentado. Auditar el dataset público con sus propias unidades; no atribuirle masas de 50 g o 100 g sin evidencia.
