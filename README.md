# COVID-19 en Colombia: Machine Learning para decisiones de salud pública

Proyecto de la asignatura *Ciencia de datos y aprendizaje automático para la toma de decisiones* (UPTC).

**Problema de decisión:** cómo asignar camas UCI, personal de salud y campañas de prevención por territorio y grupo de edad.

## Datos

- **Fuente:** Instituto Nacional de Salud (INS), *Casos positivos de COVID-19 en Colombia*, portal [Datos Abiertos Colombia](https://www.datos.gov.co/), conjunto `gt2j-8ykr`.
- **Versión usada:** descargada el 28 de noviembre de 2026; 6.390.971 casos, 23 columnas, diagnósticos de marzo de 2020 a enero de 2024.
- **Licencia de los datos:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode). Se cita al INS como fuente; las versiones derivadas de los datos se comparten con la misma licencia.

El CSV original (1,4 GB) **no está en el repositorio** porque supera el límite de GitHub. Para ejecutar el proyecto, descárgalo desde el portal (botón *Exportar → CSV*) y guárdalo en la carpeta del proyecto con el nombre `Casos_positivos_de_COVID-19_en_Colombia._20261128.csv`.

## Cómo ejecutar

Dentro de un entorno virtual de Python 3.10 o superior:

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (en Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python limpieza_covid.py       # 1. EDA y limpieza  -> covid_colombia_limpio.parquet
python modelos_covid.py        # 2. Modelos         -> figuras/ y resultados/
```

La limpieza tarda menos de un minuto y necesita unos 3 GB de RAM; los modelos, unos 20 segundos.

## Contenido

| Archivo / carpeta | Qué contiene |
| --- | --- |
| `limpieza_covid.py` | Carga eficiente con pyarrow, EDA (nulos, duplicados, caracteres especiales), limpieza en 8 pasos y tabla antes/después |
| `modelos_covid.py` | Regresión logística vs. HistGradientBoosting, K-Means de municipios e Isolation Forest sobre la serie diaria |
| `figuras/` | Las 8 gráficas que generan los scripts |
| `resultados/` | Métricas del modelo, riesgo por departamento y edad, perfiles de municipios y serie diaria con anomalías |
| `tabla_antes_despues.csv` | Ejemplos reales de cada corrección de la limpieza |
| `salidas/` | Salida completa de consola de una ejecución |

## Resultados principales

- **Supervisado:** la regresión logística y HistGradientBoosting ordenan el riesgo igual de bien (ROC-AUC 0,919); se elige la regresión logística por ser interpretable. Cada 10 años de edad multiplican por 2,67 el odds de fallecer.
- **No supervisado:** K-Means (k = 5) agrupa 499 municipios en perfiles cuya letalidad va de 2,0 % a 4,2 %, aunque la letalidad no entró al modelo.
- **Anomalías:** Isolation Forest marca 29 días anómalos, concentrados en las olas de junio de 2021 y enero de 2022.

Los resultados sirven para estratificar grupos y territorios, no para decidir sobre pacientes individuales.

## Equipo

- Julian David Campos Torres
- Andres Felipe Romero Montañez
- Laura Valentina Rodriguez Mancipe

