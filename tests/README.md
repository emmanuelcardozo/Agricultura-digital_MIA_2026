# Verificaciones previstas

Al incorporar código, verificar comportamientos que afectan la validez del trabajo:

- Conversión de porcentaje a gramos con masa total real y control de unidades.
- Rechazo de masas imposibles, etiquetas ausentes y correspondencias inválidas.
- Ausencia de grupos compartidos entre particiones.
- Exclusión del fondo y tratamiento explícito de segmentaciones vacías.
- Agregación por muestra, unidades de métricas y reporte de fallos.

Esta versión no contiene pruebas automatizadas ni declara comprobada la implementación futura.
