# Protocolo experimental congelado — P3 v3.0.0

**Fecha de congelamiento:** 2026-12-19 (UTC), antes de cualquier acceso al conjunto de prueba reservado.
**Archivo de máquina:** [`config/p3_config.yaml`](../../config/p3_config.yaml). `src/p3_validacion.py` lo lee, comprueba que coincide con las constantes de P1 y P2 y se detiene si hay diferencias. Con `--oficial` exige además que la configuración y el código estén confirmados en Git sin cambios locales.
**Estado:** candidato. La aprobación del protocolo por el equipo y el docente **no está registrada** (ver `auditoria_inicial.md`, A2).

Este documento no cambia la hipótesis ni el criterio de P1. Reúne en un solo lugar lo que P1 y P2 ya fijaron y añade solo dos cosas, declaradas antes de ver la prueba: la clasificación del resultado en respaldada, refutada o inconclusa, y el plan de robustez.

## 1. Hipótesis y criterio de contraste (de P1, sin cambios)

| Elemento | Valor congelado |
|---|---|
| Δ | AP<sub>MLP16</sub> − AP<sub>Lineal</sub> en la prueba reservada (885 registros) |
| Hipótesis | H0: Δ ≤ 0; H1: Δ > 0 |
| Modelo de referencia | Lineal (neurona logística, 55 parámetros) |
| Modelo propuesto | MLP16 (54 → 16 tanh → sigmoide, 897 parámetros), elegido en P1 como contraste primario y conservado en P2. **No** se sustituye por RBF16 ni por el modelo que gane en validación |
| Semilla del contraste primario | 17 |
| Inferencia | Bootstrap pareado estratificado por etiqueta binaria, 2 000 remuestreos, semilla 2027, IC percentil 2.5–97.5 |
| Criterio favorable | Δ observado ≥ 0.02 **y** límite inferior del IC 95 % > 0 |

### Clasificación del resultado (añadida en P3 antes de abrir la prueba)

| Clasificación | Condición |
|---|---|
| Respaldada | Se cumple el criterio favorable |
| Refutada | Límite superior del IC 95 % < 0: los datos favorecen a Lineal frente a cualquier mejora de MLP16 |
| Inconclusa | Ningún caso anterior. No se afirma superioridad ni equivalencia |

No rechazar H0 no prueba equivalencia. Los contrastes RBF16 − Lineal y RBF16 − MLP16 se calculan con el mismo bootstrap, pero son **exploratorios** y no se usan para decidir la hipótesis. Las cinco semillas se informan como estabilidad (media ± DE), no como contrastes adicionales.

## 2. Datos, preprocesamiento y particiones

| Elemento | Valor |
|---|---|
| Conjunto | UCI 697, CC BY 4.0, doi:10.24432/C5MC89; 4424 registros |
| SHA-256 normalizado | `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` |
| Etiqueta | Dropout = 1; Graduate o Enrolled = 0 |
| Variables | Numéricas: `Application order`, `Previous qualification (grade)`, `Admission grade` (StandardScaler). Categóricas: `Course`, `Previous qualification`, `Daytime/evening attendance`, `Application mode` (OneHotEncoder). 54 entradas |
| Particiones | `resultados/p1/particiones_congeladas.csv` (SHA-256 `55c4cf06…8523`), semilla 2026: 2654 / 885 / 885 |
| Entrenamiento final | Solo las 2654 filas de entrenamiento, en el orden de P1. No se reentrena con entrenamiento + validación, para evaluar exactamente los modelos que P2 describió |

## 3. Arquitecturas e hiperparámetros

| Modelo | Papel | Arquitectura |
|---|---|---|
| Lineal | Referencia (C0) | `MLPClassifier(hidden_layer_sizes=())`, 55 parámetros |
| MLP16 | Propuesto (C1) | 16 neuronas tanh, 897 parámetros |
| RBF16 | Exploratorio (C2) | 16 centros K-means (10 reinicios, 300 iteraciones) solo con entrenamiento; σ = mediana de distancias positivas entre centros; salida 17 parámetros + 864 coordenadas de centros |

Comunes: Adam, tasa 0.001, L2 0.001, lote 64, máximo 300 épocas, tolerancia 1e-5, paciencia 20, sin parada temprana, un hilo por ajuste. Semillas 17, 23, 41, 59, 71 (5 ejecuciones por modelo, 15 en total). No hay búsqueda de hiperparámetros.

## 4. Métricas

* **Principal:** AP (`average_precision_score`) sobre puntuaciones continuas.
* **Secundarias:** AUC-ROC, exactitud, precisión, sensibilidad, F1, VP, VN, FP, FN, tiempo de entrenamiento y tiempo de inferencia.
* **Umbral:** 0.5, fijo. Los umbrales 0.3 y 0.4 se informan solo como sensibilidad descriptiva.
* **Dispersión:** desviación estándar muestral (ddof = 1).

## 5. Análisis de robustez (separado de la evaluación principal)

Ningún resultado de esta sección se usa para elegir modelo, umbral ni hiperparámetros.

| Análisis | Diseño |
|---|---|
| Ruido en variables numéricas | Ruido gaussiano de 0.05, 0.10, 0.20 y 0.50 desviaciones estándar de entrenamiento; 10 repeticiones; modelos ya entrenados |
| Perturbación categórica | Con probabilidad 0.05, 0.10 y 0.20 se reemplaza cada categoría por una extraída de la distribución de entrenamiento; 10 repeticiones |
| Menos datos de entrenamiento | Submuestras estratificadas del 50 % y 75 % del entrenamiento; reentrenamiento con la misma configuración |
| Convergencia | Reentrenamiento con máximo 600 épocas para ver si el aviso de convergencia cambia la AP |
| Semillas | Variabilidad entre las cinco semillas de la evaluación principal |
| Umbral | Métricas a 0.3, 0.4 y 0.5 |
| Validación frente a prueba | AP de entrenamiento, validación y prueba de cada ejecución |

Semilla de las perturbaciones: 2027. Cada análisis se calcula en validación y en prueba.

## 6. Entorno computacional

Python 3.13.18; numpy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.18.1, matplotlib 3.10.8, threadpoolctl 3.8.0, pyyaml 6.0.5 (`requirements.txt`); Linux x86_64, solo CPU. Antes del congelamiento, este entorno reprodujo las 15 corridas de validación de P2 con diferencia 0.0 en métricas, puntuaciones y pérdidas.

## 7. Ensayo previo sin prueba

Antes de congelar se ejecutó el flujo completo con `--ensayo`, que sustituye la prueba por la validación (salidas en `resultados/p3/ensayo/`, ignorada por Git). El ensayo solo sirvió para depurar el código: no se cambió ninguna decisión del protocolo por sus resultados, que repiten los de P2.

## 8. Reglas para después del congelamiento

1. La prueba se puntúa una vez con `python src/p3_validacion.py --oficial --out resultados/p3`.
2. No se cambia la configuración, el modelo propuesto, el umbral ni las semillas después de ver la prueba.
3. Si aparece un error de código, se corrige, se registra en `bitacora_experimental.md` con fecha, motivo e impacto, y se informan las dos ejecuciones.
4. No se eliminan resultados desfavorables.
