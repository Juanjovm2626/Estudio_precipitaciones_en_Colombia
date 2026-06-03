# 🌦️ Predicción y Análisis de Precipitación en Colombia usando Deep Learning (PyTorch)

Este repositorio contiene el desarrollo de un pipeline completo de Ciencia de Datos enfocado en la extracción, limpieza, análisis y modelado de datos meteorológicos históricos en Colombia. El objetivo principal del proyecto es evaluar la capacidad de las arquitecturas de redes neuronales densas (MLP) para predecir el **valor observado de lluvia (en mm)** a partir de variables espaciotemporales georreferenciadas.

## 📌 Descripción del Problema
La predicción cuantitativa de la precipitación pluvial es uno de los mayores desafíos en la meteorología debido a la naturaleza física, caótica y no lineal de la atmósfera. En el contexto colombiano, la topografía y la dinámica climática (comportamientos bimodales) añaden capas adicionales de complejidad.

Este proyecto utiliza el conjunto de datos del **IDEAM** a través del portal de Datos Abiertos de Colombia para entrenar un modelo predictivo regresivo.

## 🚀 Características del Proyecto

* **Ingeniería de Datos Masiva:** Descarga automatizada y controlada a través de la API Socrata (`sodapy`), estructurando peticiones quirúrgicas mes a mes a lo largo de una década para evitar bloqueos por *throttling*.
* **Procesamiento Robusto:** Limpieza implícita de tipos de datos, control de nulos y estructuración de variables espaciales (Latitud, Longitud, Municipio, Departamento) y temporales (Año, Mes).
* **Modelado Avanzado en PyTorch:** Implementación desde cero de una Red Neuronal Densa (Multi-Layer Perceptron) optimizada con activaciones `LeakyReLU` para prevenir gradientes moribundos y regularización `Dropout`.
* **Métricas Estadísticas:** Evaluación precisa del Coeficiente de Determinación ($R^2$) y pérdidas robustas (`Huber Loss`/`L1Loss`) para lidiar con valores atípicos climáticos.

## 📊 Arquitectura del Modelo
La red neuronal está construida en **PyTorch** bajo la siguiente estructura secuencial:
1. **Capa de Entrada:** Adaptada dinámicamente al tamaño de las variables preprocesadas (tras técnicas de codificación).
2. **Capas Ocultas:** Tres capas densas (256 ➔ 128 ➔ 64 neuronas) acompañadas de funciones de activación `LeakyReLU(0.1)` y capas de desconexión aleatoria `Dropout(0.15)` para mitigar el sobreajuste.
3. **Capa de Salida:** 1 neurona con activación lineal directa dedicada a la estimación del valor cuantitativo de precipitación (Regresión).

## 🔬 Conclusiones Científicas y Hallazgos Estadísticos
Uno de los aportes más significativos de este notebook es el diagnóstico del rendimiento del modelo frente a la distribución real de los datos:

1. **Distribución de Cola Larga (Long-Tailed):** El análisis exploratorio (EDA) reveló una acumulación masiva de registros en $0.0\text{ mm}$ (días donde no llueve) y una cola extremadamente larga y esparcida para eventos de tormentas intensas.
2. **El Desafío de la Convergencia:** Debido a este sesgo extremo, los modelos matemáticos y de Deep Learning tienden a buscar la ruta óptima de menor pérdida convergiendo hacia la predicción del promedio central suavizado. 
3. **Veredicto:** El proyecto demuestra científicamente que el fenómeno de la lluvia en Colombia presenta una variabilidad estocástica muy alta, concluyendo que para alcanzar coeficientes $R^2$ elevados se requieren variables atmosféricas dinámicas adicionales (como presión, humedad y altitud) o un aislamiento explícito de los registros en cero.

## 🛠️ Tecnologías Utilizadas
* Python 3.12
* PyTorch (Modelado de Redes Neuronales)
* Pandas & NumPy (Manipulación y limpieza de datos)
* Scikit-Learn (Preprocesamiento y segmentación de datos)
* Matplotlib & Seaborn (Visualización estadística y curvas de aprendizaje)
* Sodapy (Conexión con la API de Datos Gov)

## 💻 Cómo Ejecutar el Proyecto
1. Clona este repositorio:
   ```bash
   git clone [https://github.com/TU_USUARIO/TU_REPOSITORIO.git](https://github.com/TU_USUARIO/TU_REPOSITORIO.git)