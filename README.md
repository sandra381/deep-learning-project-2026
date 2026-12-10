# Proyecto Final – Introducción a Deep Learning

Este repositorio contiene el desarrollo de tres proyectos de Deep Learning utilizando PyTorch. Cada proyecto aborda uno de los principales enfoques del aprendizaje profundo: clasificación de datos tabulares (MLP), visión por computadora (CNN) y predicción de series temporales (RNN/LSTM).

**Estudiante:** Sandra Daniela Soria Palma  
**Carné:** 20002619

---

## Descripción de los 3 Datasets Utilizados

1. **Cardiovascular Disease Dataset (MLP)**
   - **Fuente:** Kaggle (sulianova).
   - **Contenido:** 70,000 registros con 11 variables clínicas relacionadas con edad, presión arterial, colesterol y hábitos, además de una variable objetivo (`cardio`).
   - **Característica:** Es un problema de clasificación binaria con clases prácticamente balanceadas (50.03 % vs. 49.97 %). El dataset presenta anomalías en algunas mediciones fisiológicas, por lo que fue necesario realizar un proceso de limpieza, por ejemplo, identificar registros con presión sistólica menor que la diastólica.

2. **Animals-10 (CNN)**
   - **Fuente:** Kaggle (alessiocorrado99).
   - **Contenido:** Aproximadamente 26,000 imágenes correspondientes a 10 especies de animales.
   - **Característica:** Problema de clasificación con múltiples salidas. Cada imagen tiene cinco etiquetas simultáneas que representan distintos niveles de su taxonomía: clase, orden, familia, género y especie. El dataset presenta un desbalance natural, con una proporción de 3.18 veces entre la clase más y menos frecuente.

3. **Metro Interstate Traffic Volume (RNN)**
   - **Fuente:** UCI Machine Learning Repository.
   - **Contenido:** 48,204 registros horarios del volumen de tráfico en una autopista, entre 2012 y 2018, junto con variables climáticas y de festivos.
   - **Característica:** Problema de regresión con datos secuenciales. Se identificaron 2,588 interrupciones temporales (*gaps*) mayores a 1.5 horas, por lo que se implementó un filtro de continuidad temporal para construir las ventanas de entrenamiento.

---

## Descripción de los Modelos Implementados

- **01 · MLP (Multi-Layer Perceptron):** Red neuronal densa con arquitectura 64 → 32 → 16, utilizando BatchNorm, ReLU y Dropout. Se comparó contra una Regresión Logística (baseline lineal) y un Random Forest (baseline no lineal).
- **02 · CNN (Convolutional Neural Network):** Se utilizó ResNet18 preentrenada mediante *Transfer Learning*. Se implementó un modelo con cinco cabezas de clasificación independientes para predecir los diferentes niveles taxonómicos. El entrenamiento se dividió en dos fases: primero se mantuvo congelado el backbone y después se realizó *fine-tuning*.
- **03 · RNN (Recurrent Neural Network):** Se compararon dos arquitecturas recurrentes: SimpleRNN y LSTM. Ambas utilizan ventanas deslizantes de 24 horas para predecir el volumen de tráfico de la siguiente hora. Se configuraron *early stopping* y un scheduler para ajustar la tasa de aprendizaje.

---

## Resultados Principales

### 1. MLP: Predicción Cardiovascular (Test)

| Modelo | Accuracy | F1 | ROC-AUC |
| :--- | :--- | :--- | :--- |
| Regresión Logística | 72.60 % | 0.7017 | 0.7924 |
| Random Forest | 73.05 % | 0.7108 | 0.7986 |
| MLP (PyTorch) | 73.15 % | 0.7113 | 0.7990 |

*El MLP obtuvo un rendimiento ligeramente superior a los modelos de referencia. Sin embargo, se identificó una diferencia importante en el Recall entre pacientes jóvenes (0.480) y mayores (0.791), lo que muestra que el rendimiento global no refleja por completo el comportamiento del modelo en todos los grupos.*

### 2. CNN: Clasificación Taxonómica (Test - 1,309 imágenes)

| Nivel Taxonómico | Clases | Accuracy | F1 Macro |
| :--- | :--- | :--- | :--- |
| Clase (Mammalia, Aves, etc.) | 4 | 97.48 % | 0.9584 |
| Orden | 8 | 94.19 % | 0.9379 |
| Familia | 9 | 94.50 % | 0.9425 |
| Género | 10 | 94.12 % | 0.9362 |
| Especie | 10 | 94.19 % | 0.9369 |

*La mejor validación obtenida durante la Fase 2 fue de 95.6 %. Se observaron confusiones relacionadas con la similitud visual entre algunas especies (por ejemplo, vaca y oveja), así como posibles problemas de etiquetado en imágenes de gallinas y mariposas.*

### 3. RNN: Predicción de Tráfico (Test)

| Modelo | RMSE | MAE | R² | MAPE |
| :--- | :--- | :--- | :--- | :--- |
| Baseline Naïve | 825.5671 | 601.6133 | 0.8298 | — |
| Media Móvil | 1984.8475 | 1750.3669 | 0.0161 | — |
| SimpleRNN | 236.6283 | 168.4247 | 0.9860 | 8.054 % |
| LSTM | 244.8530 | 170.3138 | 0.9850 | 7.350 % |

*SimpleRNN redujo el RMSE un 71.3 % respecto al baseline naïve. En esta configuración, con ventanas de 24 horas y 10,448 muestras de entrenamiento, SimpleRNN obtuvo resultados ligeramente mejores que LSTM en RMSE, MAE y R². Sin embargo, LSTM consiguió un MAPE menor. Esto muestra que una arquitectura más sencilla puede ser suficiente para aprender los patrones presentes en secuencias de corto plazo.*

---

## Instrucciones de Instalación y Ejecución

### 1. Requisitos

Clona el repositorio y asegúrate de tener instalado Python 3.8 o superior.

```bash
git clone https://github.com/sandra381/deep-learning-project-2026.git
cd deep-learning-project-2025
```

### 2. Instalación de dependencias

Se recomienda crear un entorno virtual y después instalar las librerías necesarias:

```bash
pip install -r requirements.txt
```

Tambien puedes instalar las dependencias principales con:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision torchinfo kagglehub jupyter
```

### 3. Datos

- **Notebook 01 (MLP):** El notebook intenta descargar el dataset mediante `kagglehub`. Si la descarga falla, puedes descargar `cardio_train.csv` desde Kaggle y colocarlo en la raíz del proyecto.
- **Notebook 02 (CNN):** Requiere conexión a internet durante la primera ejecución para descargar el dataset Animals-10 mediante `kagglehub`. Se configuró `QUICK_MODE=True` para utilizar un tercio del dataset y reducir el tiempo de ejecución en CPU.
- **Notebook 03 (RNN):** Descarga `Metro_Interstate_Traffic_Volume.csv` desde UCI y colócalo dentro de una carpeta llamada `data/`, siguiendo esta estructura:

```text
data/
└── Metro_Interstate_Traffic_Volume.csv
```

### 4. Ejecución

Puedes ejecutar los notebooks utilizando Jupyter Notebook, Jupyter Lab o Visual Studio Code:

```bash
jupyter notebook
```

Los notebooks están diseñados para ejecutarse de principio a fin. Se utilizó una semilla fija (`SEED = 42`) para favorecer la reproducibilidad de los experimentos.

---

## Conclusiones y Aprendizajes

1. **El contexto clínico exige evaluar más que el Accuracy.** En el modelo MLP, un Accuracy global del 73 % ocultaba una diferencia importante en la identificación de pacientes según su edad. El Recall fue de 0.480 en pacientes jóvenes frente a 0.791 en pacientes mayores. Esto demuestra la importancia de evaluar el rendimiento por subgrupos y no depender únicamente de las métricas generales.

2. **El Transfer Learning permite aprovechar modelos preentrenados, pero requiere controlar el sobreajuste.** La ResNet18 obtuvo un Accuracy de 94.19 % en la clasificación de especie. Durante la primera fase se mantuvo congelado el backbone y se entrenaron las cabezas de clasificación. En la segunda fase, el *fine-tuning* mostró señales de sobreajuste, lo que evidencia la importancia de controlar el entrenamiento cuando se trabaja con conjuntos de datos reducidos.

3. **La calidad y estructura de los datos tienen un papel importante en el rendimiento de los modelos.** En el proyecto RNN, uno de los principales desafíos fue manejar las interrupciones temporales del dataset. El filtro de continuidad permitió construir ventanas con observaciones consecutivas, aunque redujo considerablemente la cantidad de muestras disponibles. En esta configuración, SimpleRNN superó ligeramente a LSTM en varias métricas, mostrando que una arquitectura más sencilla puede ser suficiente para esta tarea.

4. **La prevención de Data Leakage es fundamental.** En los tres proyectos se aplicaron medidas para evitar que información del conjunto de prueba influyera en el entrenamiento: `StandardScaler` se ajustó únicamente con los datos de entrenamiento en MLP, las técnicas de *data augmentation* se aplicaron al conjunto de entrenamiento en CNN y se utilizó una separación cronológica en RNN. Estas decisiones permiten obtener una evaluación más confiable del rendimiento de los modelos.