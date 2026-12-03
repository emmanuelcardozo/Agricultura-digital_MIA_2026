# Registro de experimentos

## 2026-12-02 — Implementación y verificación de software

No se entrenaron modelos con el dataset real. No hay MAE, R² ni concordancia científicos para reportar.

Auditoría completa de los archivos locales y partición reproducible semilla 42. Limitaciones y comandos: [training.md](training.md). El entrenamiento real queda a cargo de Colab, con registro automático por experimento.

Pruebas sintéticas CPU: datos pequeños y referencias arbitrarias exclusivamente para probar funciones, entrenamiento de una época, tres folds OOF de una época, XGBoost de cuatro árboles, exportación, importación e inferencia/evaluación. Sus salidas viven en el directorio temporal de pytest y no se publican como evidencia agronómica.

Registrar cada entrenamiento real usando [experiment-template.md](experiment-template.md), incluyendo ruta EXP, versión del dataset, licencia, hash de manifiesto, revisión de grupos, parámetros, entorno, fecha, hardware y tiempos. El paquete exportado registra configuración, versiones y hashes.
