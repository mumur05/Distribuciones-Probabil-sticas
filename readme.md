# Herramienta de Ajuste de Distribuciones Probabilísticas
## Análisis estadístico y modelado de variables mediante Python

Este proyecto implementa una herramienta computacional diseñada para el análisis inferencial y el modelado de variables aleatorias a partir de datos reales. La aplicación procesa conjuntos de datos (utilizando el dataset *Auto-MPG* como caso de estudio), ejecuta una limpieza automática de valores atípicos o nulos y genera un reporte completo de estadísticas descriptivas, incluyendo medidas de tendencia central, dispersión y percentiles.

El núcleo del sistema utiliza la librería `scipy.stats` para ajustar modelos matemáticos a los datos. Para variables continuas, aplica estimación por máxima verosimilitud (MLE), evaluando distribuciones normal, gamma, exponencial y uniforme, validando la bondad de ajuste mediante la prueba de Kolmogorov-Smirnov. Para variables discretas, implementa el método de momentos para parametrizar distribuciones poisson, binomial y geométrica.

Finalmente, la herramienta genera visualizaciones comparativas avanzadas para validar los resultados. Produce gráficos duales que muestran el histograma de densidad con las curvas teóricas superpuestas (PDF/PMF) y, simultáneamente, compara la Función de Distribución Acumulada (CDF) empírica contra las teóricas, permitiendo determinar con precisión qué modelo matemático gobierna el comportamiento de variables físicas o de ingeniería.

# Características Principales

**Carga Robusta** Lectura de CSV con limpieza automática de datos no numéricos y manejo de valores nulos (`NaN`).
**Estadística Descriptiva** Cálculo automático de Media, Varianza, Desviación Estándar, Moda, Mín/Máx y Cuartiles (Q1, Q3).
**Ajuste Continuo** Normal, Gamma, Exponencial, Uniforme (con ranking por *p-value*).
**Ajuste Discreto** Poisson, Binomial, Geométrica (cálculo manual de parámetros).
**Visualización** Gráficas generadas con `matplotlib` y `seaborn` (Histograma + Densidad y CDF).

# Requisitos

El proyecto requiere **Python** y las siguientes librerías de ciencia de datos:

* `pandas`
* `numpy`
* `matplotlib`
* `seaborn`
* `scipy`

```bash
pip install pandas numpy matplotlib seaborn scipy

# Ejecutar el programa:
python poryecto_pye.py

