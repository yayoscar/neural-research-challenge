# Detección temprana del riesgo de deserción escolar mediante redes neuronales — P1 y P2

Investigación doctoral experimental sobre detección temprana del abandono universitario con redes neuronales, usando siete variables académicas disponibles al momento de la matrícula (UCI 697).

* **P1. Protocolo y línea base** (`v1.0-rc1`): neurona logística feedforward. Sin cambios en esta versión.
* **P2. Comparación de arquitecturas** (`v2.1-rc1`, rama `p2`): la misma línea base frente a una red multicapa con 16 unidades ocultas (MLP16) y, de forma exploratoria, una red de base radial con 16 centros (RBF16).
* **P3. Contraste final en la prueba reservada**: no iniciada. La prueba reservada sigue intacta.

> **Resultado preliminar de P2.** Con la configuración fija, la neurona **Lineal obtuvo la AP más alta en las cinco semillas** (media 0.5593), por delante de MLP16 (0.5285) y RBF16 (0.4379). Son resultados de **validación**, preliminares y descriptivos: **no son la prueba definitiva de la hipótesis**, que se contrasta en P3 con la prueba reservada.

> **Origen del código y los resultados de P2.** El equipo no conservaba el notebook P2 v2.1, sus scripts ni las exportaciones de Colab. El código de P2 y todos los resultados de `resultados/p2/` fueron **generados con asistencia de IA (Claude, de Anthropic) el 2026-12-18** a partir del protocolo descrito en el manuscrito Act02 v2.1. No son la ejecución original del equipo. Detalle en [`documentacion/p2/bitacora_tecnica.md`](documentacion/p2/bitacora_tecnica.md).

**Versión:** `v2.1-rc1` (candidata). Ninguna versión del protocolo está aprobada; las versiones finales dependen de la aprobación del equipo y del docente.

## 1. Identificación institucional

| | |
|---|---|
| Institución | Universidad del Sur |
| Programa | Doctorado en Sistemas Computacionales |
| Seminario | Redes Neuronales — DSC409 |
| Docente | Dr. Alejandro Concha |
| Equipo | 007 (integrantes según los documentos entregados) |
| Actividades | P1. Protocolo y línea base experimental · P2. Comparación de arquitecturas neuronales |
| Línea de investigación | Sistemas inteligentes para crear organizaciones inteligentes |

## 2. Problema de investigación

La deserción escolar es un fenómeno multifactorial que afecta la trayectoria educativa y la capacidad de las instituciones para organizar acciones de acompañamiento. Los registros de matrícula pueden aportar información para identificar a estudiantes que requieren apoyo antes de contar con calificaciones del primer semestre. Una alerta predictiva no equivale a conocer las causas del abandono ni garantiza que una intervención lo evite.

El estudio evalúa una limitación concreta de las redes neuronales: si la representación no lineal de una capa oculta aporta una ventaja predictiva respecto de una neurona sin capas ocultas cuando la información disponible es limitada.

**Brecha operacional.** La literatura ya incluye predicción temprana con redes neuronales; no se afirma que sea inédita. La oportunidad delimitada es comprobar, en UCI 697 y con entradas exclusivamente académicas de matrícula, cuánto aporta una capa oculta cuando se controla el procedimiento de aprendizaje y se prioriza la detección de abandono.

## 3. Continuidad P1 → P2

P2 conserva todo lo que P1 fijó: pregunta, hipótesis, datos, etiqueta, siete variables, preprocesamiento, **particiones congeladas** y orden de entrenamiento, optimizador e hiperparámetros, semillas, umbral y métrica. Lo único que cambia es la arquitectura:

| Condición | Papel en P2 | Origen |
|---|---|---|
| C0 Lineal | Control | Idéntica a P1 (`src/baseline.py`); sus puntuaciones coinciden con `resultados/p1/reproduccion/` |
| C1 MLP16 | Contraste primario | Nueva en P2 |
| C2 RBF16 | Exploratoria (temas 5.3 y 5.4) | Nueva en P2 v2.0. **No sustituye** el contraste Lineal frente a MLP16 |

Registro de versiones del protocolo: [`documentacion/p2/cambios_protocolo.md`](documentacion/p2/cambios_protocolo.md).

## 4. Pregunta científica e hipótesis (sin cambios desde P1)

**Pregunta.** ¿En qué medida una red neuronal feedforward con una capa oculta de 16 neuronas supera a una neurona logística sin capas ocultas en precisión promedio (AP) para identificar abandono en educación superior a partir de siete variables académicas disponibles al matricularse?

**Hipótesis.** Sea Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> en la población representada por la prueba reservada. H0: Δ ≤ 0 frente a H1: Δ > 0. Diferencia de interés práctico: Δ ≥ 0.02. En P3 se considerará evidencia favorable si el límite inferior del intervalo bootstrap pareado del 95 % (2 000 remuestreos estratificados por etiqueta, semilla 2027, semilla de modelo 17) es mayor que cero y la diferencia observada alcanza 0.02. No rechazar H0 no prueba equivalencia. **La hipótesis se contrasta únicamente en P3**; P2 es descriptiva.

Protocolo P1 completo (transcripción, pendiente de aprobación): [`documentacion/protocolo_v1.0.md`](documentacion/protocolo_v1.0.md).

## 5. Conjunto de datos

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository, conjunto 697. DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89). Licencia **CC BY 4.0**. Registros de una institución de educación superior de Portugal (2008/09–2018/19 según sus autores).

* 4424 registros, 36 predictores y `Target` con tres estados: Dropout (1421), Graduate (2209) y Enrolled (794).
* Objetivo binario: **Dropout = 1**; Graduate o Enrolled = 0 («no abandono observado», no garantía de graduación).
* SHA-256 del CSV normalizado: `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` (verificado).
* El dataset **no se redistribuye**. Instrucciones de descarga y comprobación: [`data/README.md`](data/README.md).

## 6. Variables y preprocesamiento

| Tipo | Variables | Tratamiento |
|---|---|---|
| Numéricas (3) | `Application order`, `Previous qualification (grade)`, `Admission grade` | `StandardScaler` |
| Categóricas (4) | `Course`, `Previous qualification`, `Daytime/evening attendance`, `Application mode` | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` |
| Excluidas | Rendimiento del 1.º y 2.º semestre, variables demográficas, socioeconómicas y macroeconómicas | — |

El preprocesamiento está dentro de un `Pipeline` y se ajusta **solo con el conjunto de entrenamiento**. `Daytime/evening attendance` es el turno, no la asistencia.

## 7. Arquitecturas

Las tres condiciones reciben el mismo vector preprocesado x ∈ ℝ⁵⁴ (3 numéricas + 51 indicadores observados en entrenamiento) y producen una puntuación s(x) ∈ (0, 1) asociada a abandono. Todas usan entropía cruzada binaria con L2 y Adam, y se construyen como `Pipeline` de scikit-learn para que cada transformador se ajuste solo con entrenamiento.

| | C0 Lineal | C1 MLP16 | C2 RBF16 |
|---|---|---|---|
| Ecuación | s = σ(wᵀx + b) | h = tanh(Wx + b<sub>h</sub>), s = σ(vᵀh + b<sub>o</sub>) | φ<sub>j</sub>(x) = exp(−‖x − c<sub>j</sub>‖² / 2σ²), s = σ(aᵀφ + b) |
| Representación | ninguna (lineal) | 16 unidades tanh | 16 gaussianas |
| Salida | sigmoide | sigmoide | sigmoide |
| Parámetros supervisados | 55 | 897 (≈ 16.3 × C0) | 17 |
| Coordenadas de centros | 0 | 0 | 864 (16 × 54, por K-means, no supervisado) |
| Implementación | `MLPClassifier(hidden_layer_sizes=())` | `MLPClassifier(hidden_layer_sizes=(16,), activation="tanh")` | `RBFGaussiana` → `MLPClassifier(hidden_layer_sizes=())` |

* **C0** es el modelo de P1, no un perceptrón de activación escalón. `activation='tanh'` se declara por coherencia con C1, pero no actúa sin capa oculta.
* **C2**: los centros c<sub>j</sub> se estiman con K-means sobre el entrenamiento preprocesado; la anchura global σ es la mediana de las distancias positivas entre pares de centros (rango observado 2.3822–2.4847). Los centros no se ajustan por retropropagación.
* No se implementa una red recurrente: cada registro es una fila estática y ordenar columnas como si fueran instantes sería arbitrario.

Código: [`src/p2_experimento.py`](src/p2_experimento.py) (reutiliza `src/baseline.py`, sin duplicar el preprocesamiento ni el modelo Lineal).

## 8. Configuración experimental

| Parámetro | Valor |
|---|---|
| Particiones | 60 % entrenamiento (2654), 20 % validación (885), 20 % prueba reservada (885); estratificadas por las tres etiquetas; semilla 2026 |
| Optimizador | Adam, tasa de aprendizaje 0.001 |
| Regularización L2 (`alpha`) | 0.001 |
| Tamaño de lote | 64 |
| Máximo de épocas | 300 |
| Tolerancia / épocas sin mejora | 1e-5 / 20 |
| Parada temprana sobre validación | Desactivada |
| K-means (solo RBF16) | 16 centros, 10 reinicios, 300 iteraciones, `random_state` = semilla, ajustado solo con entrenamiento |
| Hilos | uno durante el ajuste y la predicción (`threadpoolctl`) |
| Semillas | 17, 23, 41, 59, 71 (semilla 17 = comparación primaria en P3) |
| Umbral | `score >= 0.5` |
| Métrica principal | `average_precision_score` (AP), no área trapezoidal PR |
| Métricas secundarias | F1, sensibilidad, precisión, exactitud, matriz de confusión |
| Cómputo | CPU ordinaria; sin GPU. Sin sobremuestreo ni búsqueda de hiperparámetros |

Las particiones se generan con las dos llamadas a `train_test_split` del notebook original (primero 20 % de prueba, luego 25 % del resto para validación) y están **congeladas** en [`resultados/p1/particiones_congeladas.csv`](resultados/p1/particiones_congeladas.csv). Cada ejecución reconstruye el orden de entrenamiento original y verifica fila por fila esa pertenencia; si no coincide, se detiene. La prueba reservada no se ajusta, no se predice y no se puntúa.

## 9. Instalación

Requisitos: Python 3.13 (verificado con 3.13.18) y Git.

```bash
git clone https://github.com/yayoscar/neural-research-challenge.git
cd neural-research-challenge
git checkout p2                      # P2 está en la rama p2 hasta que el equipo la integre
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
curl -L -o data/data.csv https://archive.ics.uci.edu/static/public/697/data.csv
```

En Windows sin `curl`, consulte [`data/README.md`](data/README.md).

**Versiones.** `requirements.txt` fija NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.18.1, matplotlib 3.10.8 y threadpoolctl 3.8.0. El notebook original de P1 fijaba NumPy 2.3.5, pero la bitácora de Colab registra 2.4.6; se adoptó 2.4.6. Se comprobó que las 15 corridas de P2 dan resultados idénticos con ambas versiones ([`comparacion_numpy_2.3.5.json`](resultados/p2/auditorias/comparacion_numpy_2.3.5.json)).

## 10. Ejecución local

**P1 (sin cambios).** Línea base, 5 semillas:

```bash
python src/baseline.py --exigir-particiones
```

**P2.** Las 15 corridas (unos 20 s en CPU), con verificación de hash y de particiones:

```bash
python src/p2_experimento.py --referencia resultados/p2/reconstruccion
```

Las salidas van a `resultados/p2/nueva_ejecucion/` (excluida de Git) y se comparan con la evidencia versionada en `comparacion_con_referencia.json`. La evidencia versionada no se sobrescribe: el script se niega a escribir en `originales/`, `reconstruccion/` o `reproduccion/`.

Auditoría, figuras y PoC:

```bash
python src/auditar_evidencia.py --evidencia resultados/p2/nueva_ejecucion --data data/data.csv --salida resultados/p2/nueva_ejecucion/auditoria
python src/p2_figuras.py --evidencia resultados/p2/nueva_ejecucion --salida resultados/p2/nueva_ejecucion/figuras
python src/generar_poc.py --evidencia resultados/p2/nueva_ejecucion --salida resultados/p2/nueva_ejecucion/PoC.html
```

Sin argumentos, estos tres scripts trabajan sobre `resultados/p2/reconstruccion/` y regeneran los archivos versionados de auditorías, figuras y PoC.

Notebooks:

```bash
jupyter notebook notebooks/P1_linea_base.ipynb
jupyter notebook notebooks/P2_Colab_v2.1.ipynb
```

Pruebas (P1 y P2, incluida la ejecución completa de ambos notebooks):

```bash
DSC409_RUN_NOTEBOOK=1 python -m pytest -v tests     # Windows PowerShell: $env:DSC409_RUN_NOTEBOOK="1"; python -m pytest -v tests
```

### Si el hash del dataset no coincide

La ejecución científica **se detiene** (`IntegrityError`) y no escribe resultados. No cambie el hash esperado: documente la discrepancia. Solo para practicar, `PERMITIR_PRACTICA_PROVISIONAL = True` en el notebook (o `--permitir-provisional`) envía las salidas a `resultados/p2/provisional/`, que Git ignora y que la bitácora marca como provisional. El valor por defecto es `False`.

## 11. Ejecución en Google Colab

1. Abra `https://colab.research.google.com/github/yayoscar/neural-research-challenge/blob/p2/notebooks/P2_Colab_v2.1.ipynb` (para P1: `…/blob/main/notebooks/P1_linea_base.ipynb`).
2. Ejecute la **celda 1**: clona la rama `p2` e instala `requirements.txt`.
3. Si se instalaron versiones nuevas, use *Entorno de ejecución → Reiniciar sesión* y continúe desde la **celda 2**.
4. Si Colab no puede descargar el CSV, súbalo como `/content/neural-research-challenge/data/data.csv`.
5. La celda 4 verifica el hash y se detiene si no coincide. Las celdas 5 a 9 ejecutan, auditan, comparan y dibujan. La celda 10 empaqueta y descarga los resultados.

No se requieren credenciales. Una copia ya ejecutada del notebook, con todas sus salidas, está en [`notebooks/ejecutados/P2_Colab_v2.1_ejecutado.ipynb`](notebooks/ejecutados/P2_Colab_v2.1_ejecutado.ipynb). En Colab los tiempos serán distintos y pueden aparecer diferencias numéricas mínimas en las últimas cifras decimales.

## 12. Resultados experimentales

Partición de **validación** (885 registros, 284 abandonos, prevalencia 0.3209). Umbral 0.5. Media ± desviación estándar muestral (ddof = 1) de las semillas 17, 23, 41, 59 y 71. Fuente: [`resultados/p2/reconstruccion/`](resultados/p2/reconstruccion/) (reconstrucción del 2026-12-18).

### 12.1 Comparación de arquitecturas (P2)

| Métrica | C0 Lineal | C1 MLP16 | C2 RBF16 |
|---|---|---|---|
| **AP** | **0.5593 ± 0.0002** | 0.5285 ± 0.0078 | 0.4379 ± 0.0089 |
| F1 | 0.4518 ± 0.0020 | 0.4437 ± 0.0186 | 0.2469 ± 0.0204 |
| Sensibilidad | 0.3577 ± 0.0019 | 0.3613 ± 0.0236 | 0.1620 ± 0.0165 |
| Precisión | 0.6129 ± 0.0075 | 0.5763 ± 0.0184 | 0.5212 ± 0.0185 |
| Exactitud | 0.7214 ± 0.0022 | 0.7096 ± 0.0068 | 0.6834 ± 0.0039 |
| Pérdida final de entrenamiento | 0.5420 ± 0.0001 | 0.4845 ± 0.0034 | 0.5894 ± 0.0017 |
| Tiempo de ajuste (s, este equipo) | 1.11 ± 0.02 | 1.81 ± 0.04 | 1.23 ± 0.05 |
| Parámetros supervisados | 55 | 897 | 17 (+ 864 coord. de centros) |

AP por semilla y diferencia descriptiva frente al control:

| Semilla | Lineal | MLP16 | RBF16 | Δ MLP16 − Lineal | Δ RBF16 − Lineal |
|---|---|---|---|---|---|
| 17 | **0.5594** | 0.5271 | 0.4512 | −0.0323 | −0.1082 |
| 23 | **0.5594** | 0.5327 | 0.4272 | −0.0266 | −0.1322 |
| 41 | **0.5589** | 0.5320 | 0.4411 | −0.0270 | −0.1179 |
| 59 | **0.5595** | 0.5156 | 0.4348 | −0.0438 | −0.1246 |
| 71 | **0.5593** | 0.5352 | 0.4352 | −0.0241 | −0.1241 |
| Media | **0.5593** | 0.5285 | 0.4379 | −0.0308 | −0.1214 |

Matriz de confusión con umbral 0.5, semilla 17 (las 15 están en [`validacion_p2.csv`](resultados/p2/reconstruccion/validacion_p2.csv)):

| Modelo | VN | FP | FN | VP |
|---|---|---|---|---|
| Lineal | 538 | 63 | 182 | 102 |
| MLP16 | 526 | 75 | 175 | 109 |
| RBF16 | 555 | 46 | 231 | 53 |

### 12.2 Lectura preliminar

* **La neurona Lineal tuvo la AP más alta en las cinco semillas.** El Δ medio MLP16 − Lineal es −0.0308: en validación no hay indicio a favor de la hipótesis de mejora de MLP16. Esto es descriptivo; no se rechaza formalmente H0 ni se declara equivalencia, porque el contraste corresponde a P3.
* Las tres AP superan la prevalencia (0.3209), que es la AP esperada de un clasificador sin información.
* MLP16 alcanza menor pérdida de entrenamiento que Lineal (0.4845 frente a 0.5420) pero menor AP de validación. Es compatible con sobreajuste o con diferencias de optimización; el diseño no permite distinguirlos.
* En la semilla 17, MLP16 detecta 7 abandonos más que Lineal a costa de 12 falsas alertas más.
* RBF16 omite 231 de 284 abandonos en la semilla 17. Resumir 54 entradas en 16 respuestas gaussianas puede perder información, y depende de la anchura y de la geometría de las variables one-hot. Son hipótesis, no mecanismos comprobados.
* La dispersión entre semillas de MLP16 y RBF16 es mucho mayor que la del control lineal.
* Las semillas comparten filas; no son muestras independientes y no permiten inferencia poblacional.

### 12.3 Comparación con las cifras del manuscrito

La reconstrucción coincide con **61 de 61 cifras** de las Tablas V–VII del manuscrito Act02 v2.1 al redondeo publicado (las celdas de confusión, exactamente). La única diferencia son los tiempos: el manuscrito declara 2.81 / 5.08 / 3.39 s en Colab y este equipo midió 1.11 / 1.81 / 1.23 s. Como el equipo no conservó su ejecución de Colab, esta coincidencia muestra que la configuración del manuscrito basta para obtener sus cifras, pero no sustituye a la evidencia original. Detalle: [`documentacion/p2/informe_reproducibilidad.md`](documentacion/p2/informe_reproducibilidad.md).

### 12.4 Verificación

| Comprobación | Resultado |
|---|---|
| SHA-256 normalizado del dataset | coincide con el registrado |
| Particiones | 2654 / 885 / 885, idénticas fila por fila a P1 |
| Auditoría de las 15 corridas (27 pruebas) | aprobada para la reconstrucción y la reproducción |
| Predicciones | 13 275, todas de validación; ninguna de la prueba reservada |
| Métricas recalculadas desde las predicciones | coinciden (tolerancia 1e-12) |
| Registros de pérdida | 4 500 (15 × 300) |
| Reproducción en entorno limpio, notebook y NumPy 2.3.5 | diferencia 0.0 |
| `pytest` (P1 + P2, con ambos notebooks) | 26 aprobadas |
| Línea base P1 | sin cambios; mismas cifras que `resultados/p1/reproduccion/` |

### 12.5 Evidencia de P1

El paquete que el equipo entregó como “P2 final” resultó ser una exportación de Colab de la línea base **P1**. Se conserva íntegro en [`resultados/p2/originales/paquete_recibido/`](resultados/p2/originales/) y coincide con `resultados/p1/reproduccion/` (mismas particiones, métricas y predicciones; diferencia máxima de puntuación 1.67e-16). Es la primera evidencia independiente de que la reproducción de P1 coincide con la ejecución del equipo en Colab.

## 13. Resultados de P1 (línea base, sin cambios)

### 13.1 Detalle por semilla (validación)

Generados el 2026-12-11 en Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0. Archivos en [`resultados/p1/reproduccion/`](resultados/p1/reproduccion/).

| Semilla | AP | F1 | Sensibilidad | Precisión | Exactitud | VN / FP / FN / VP | Épocas | Advertencia |
|---|---|---|---|---|---|---|---|---|
| **17** | **0.5594** | 0.4543 | 0.3592 | 0.6182 | 0.7232 | 538 / 63 / 182 / 102 | 300 | Sí |
| 23 | 0.5594 | 0.4489 | 0.3556 | 0.6084 | 0.7198 | 536 / 65 / 183 / 101 | 300 | Sí |
| 41 | 0.5589 | 0.4513 | 0.3592 | 0.6071 | 0.7198 | 535 / 66 / 182 / 102 | 300 | Sí |
| 59 | 0.5595 | 0.4513 | 0.3592 | 0.6071 | 0.7198 | 535 / 66 / 182 / 102 | 300 | Sí |
| 71 | 0.5593 | 0.4529 | 0.3556 | 0.6235 | 0.7243 | 540 / 61 / 183 / 101 | 300 | Sí |
| **Media ± DE (ddof=1)** | **0.5593 ± 0.0002** | 0.4518 ± 0.0020 | 0.3577 ± 0.0019 | 0.6129 ± 0.0075 | 0.7214 ± 0.0022 | | | |

* Las medias coinciden con las cifras declaradas dentro del redondeo a 4 decimales (|Δ| < 5·10⁻⁵), y la matriz de confusión de la semilla 17 coincide exactamente.
* Una segunda ejecución, otra con NumPy 2.3.5 y otra en un entorno virtual nuevo produjeron puntuaciones idénticas (Δ = 0.0).
* 15/15 pruebas de integridad aprobadas.

Detalle, tolerancias y discrepancias: [`documentacion/informe_reproducibilidad.md`](documentacion/informe_reproducibilidad.md).

### 13.2 Gráficas y análisis preliminar de P1

| Curva precisión–sensibilidad (semilla 17) | Pérdida de entrenamiento (semilla 17) | Matriz de confusión (semilla 17) |
|---|---|---|
| ![Curva PR](resultados/p1/reproduccion/curva_pr.png) | ![Pérdida](resultados/p1/reproduccion/perdida.png) | ![Matriz de confusión](resultados/p1/reproduccion/confusion.png) |

**Análisis preliminar (solo validación).** La AP de 0.559 supera la prevalencia de 0.321, que es la AP esperada de un clasificador sin información; las siete variables de matrícula contienen señal sobre el abandono. Con el umbral fijo de 0.5 el modelo es conservador: identifica alrededor del 36 % de los casos de abandono (sensibilidad 0.358), con una precisión cercana a 0.61. La dispersión entre semillas es muy baja (DE de AP 0.0002), coherente con un modelo lineal convexo. La pérdida se estabiliza alrededor de 0.542, pero ninguna semilla cumple el criterio de tolerancia en 300 épocas. Estos resultados describen la línea base; no permiten conclusiones sobre la hipótesis, que se contrasta en P3.

## 14. Gráficas de P2

Todas usan solo la partición de validación, identifican modelos, semillas y métrica, y llevan al pie la fuente. Se regeneran con `python src/p2_figuras.py`. Carpeta: [`resultados/p2/figuras/`](resultados/p2/figuras/).

| AP media por arquitectura | AP por semilla |
|---|---|
| ![AP media](resultados/p2/figuras/ap_media_por_arquitectura.png) | ![AP por semilla](resultados/p2/figuras/ap_por_semilla.png) |
| **Curvas precisión–sensibilidad (semilla 17)** | **Pérdida de entrenamiento por época** |
| ![Curvas PR](resultados/p2/figuras/curvas_pr_semilla_17.png) | ![Pérdida](resultados/p2/figuras/perdida_por_arquitectura.png) |
| **Tiempos de ajuste** | **Parámetros y complejidad** |
| ![Tiempos](resultados/p2/figuras/tiempos_entrenamiento.png) | ![Parámetros](resultados/p2/figuras/parametros_complejidad.png) |

Matrices de confusión de las 15 corridas (umbral 0.5):

![Matrices de confusión](resultados/p2/figuras/matrices_confusion.png)

## 15. Prueba de concepto (PoC)

[`poc/PoC_P2_Equipo007_v2.html`](poc/PoC_P2_Equipo007_v2.html) es un único archivo HTML, sin conexión a internet ni bibliotecas externas. Para usarlo, descárguelo (en GitHub: *Download raw file*) y ábralo en cualquier navegador.

* Permite elegir arquitectura, semilla y umbral, y muestra la matriz de confusión, las métricas, la curva precisión–sensibilidad con el punto de operación y una tabla comparativa de las tres arquitecturas.
* Solo usa las puntuaciones de validación ya calculadas; no entrena ni predice.
* Al abrirse comprueba que, con umbral 0.5, sus cifras coinciden con `validacion_p2.csv` en las 15 corridas.
* **No es un sistema validado** y no debe usarse para decidir sobre estudiantes. **El umbral científico oficial es 0.5**; mover el control solo ilustra el compromiso entre sensibilidad y precisión.

Se regenera con `python src/generar_poc.py`.

## 16. Advertencias de convergencia

Las **15 corridas** (y las 5 de P1) alcanzan el máximo de 300 épocas con `ConvergenceWarning` de scikit-learn: el criterio de parada (20 épocas consecutivas sin una mejora de la pérdida mayor que 1e-5) no se cumplió antes de agotar el presupuesto. Por protocolo **no** se aumentaron las épocas ni se ajustó ningún hiperparámetro. Las conclusiones se restringen al presupuesto ensayado («300 épocas de Adam con esta configuración»), no al óptimo de cada arquitectura. Las curvas de pérdida (`perdida_p2.csv` y la figura correspondiente) muestran la trayectoria completa. Los avisos quedan registrados por corrida en `bitacora.json`.

## 17. Limitaciones y amenazas a la validez

**Validez interna**

* Los resultados de P2 son una reconstrucción con IA, no la ejecución original de Colab, que no se conservó (ver el aviso al inicio).
* Presupuesto fijo de 300 épocas sin convergencia formal; los resultados dependen de él.
* Las cinco semillas comparten las mismas filas: su dispersión mide sensibilidad a la inicialización, no incertidumbre muestral.
* No se igualan FLOPs ni parámetros entre arquitecturas. RBF16 depende de la anchura σ elegida y de la geometría one-hot.

**Validez de constructo**

* Umbral fijo 0.5: baja sensibilidad (≈ 36 % en Lineal y MLP16, 16 % en RBF16). El umbral no se ajusta, por protocolo. Las puntuaciones no son riesgos calibrados.
* «No abandono» agrupa Graduate y Enrolled; no equivale a graduación futura.
* AP resume toda la curva precisión–sensibilidad; no se confunde con exactitud.

**Validez externa**

* Datos retrospectivos de una institución portuguesa (2008/09–2018/19); no generalizan a México ni a educación media superior.
* Solo siete variables de matrícula; sin validación temporal, externa, de equidad ni de calibración.
* No se evalúa ninguna intervención ni se demuestra causalidad. El uso potencial se limita a priorizar revisión humana.

**Validez de conclusión**

* P2 es descriptiva. La hipótesis solo se contrasta en P3 con la prueba reservada.
* Cuatro registros de validación tienen una categoría ausente en entrenamiento y se codifican con ceros en ese indicador.

## 18. Estructura del repositorio

```text
neural-research-challenge/
├── README.md
├── requirements.txt
├── data/README.md                          # fuente, licencia, descarga, hash (sin datos)
├── notebooks/
│   ├── P1_linea_base.ipynb                 # P1 (sin cambios)
│   ├── P2_Colab_v2.1.ipynb                 # P2: Lineal, MLP16, RBF16
│   ├── ejecutados/P2_Colab_v2.1_ejecutado.ipynb   # copia con todas las salidas
│   └── original/P1_linea_base_original.ipynb      # notebook original del equipo (P1)
├── src/
│   ├── baseline.py                         # P1: datos, particiones, modelo Lineal (reutilizado por P2)
│   ├── p2_experimento.py                   # P2: MLP16, RBF16 y las 15 corridas
│   ├── auditar_evidencia.py                # auditoría de 27 pruebas sin reentrenar
│   ├── p2_figuras.py                       # 7 figuras comparativas
│   └── generar_poc.py                      # genera la PoC HTML
├── resultados/
│   ├── p1/                                 # sin cambios
│   │   ├── particiones_congeladas.csv
│   │   ├── originales/README.md
│   │   └── reproduccion/
│   └── p2/
│       ├── originales/                     # README + paquete recibido (P1 Colab), sin modificar
│       ├── reconstruccion/                 # evidencia versionada de las 15 corridas
│       ├── reproduccion/                   # misma ejecución en entorno limpio
│       ├── auditorias/                     # auditorías, comparación con el manuscrito, pytest, NumPy 2.3.5
│       └── figuras/
├── poc/PoC_P2_Equipo007_v2.html
├── documentacion/
│   ├── protocolo_v1.0.md                   # P1 (las rutas de P1 no se movieron)
│   ├── bitacora_tecnica.md                 # P1
│   ├── informe_reproducibilidad.md         # P1
│   └── p2/
│       ├── bitacora_tecnica.md
│       ├── informe_reproducibilidad.md
│       └── cambios_protocolo.md
└── tests/
    ├── test_integridad.py                  # P1 (15 pruebas)
    └── test_p2.py                          # P2 (11 pruebas)
```

Archivos de cada ejecución de P2: `validacion_p2.csv` (métricas por corrida), `predicciones_validacion_p2.csv` (13 275 filas), `perdida_p2.csv` (4 500 filas), `resumen_p2.csv`, `particiones.csv`, `bitacora.json` (versiones, hash, avisos, origen) y `entorno_pip_freeze.txt`. No se guardan modelos serializados.

Los documentos de P1 se dejaron en `documentacion/` para no romper sus enlaces; los de P2 están en `documentacion/p2/`.

## 19. Reproducibilidad y disponibilidad de datos

* **Datos:** públicos en UCI (CC BY 4.0), con instrucciones de descarga y verificación en [`data/README.md`](data/README.md). No se redistribuyen.
* **Código y evidencia:** en este repositorio, con particiones congeladas, predicciones de validación, pérdidas, bitácoras con versiones y `pip freeze`.
* **Determinismo:** en CPU con un hilo, las 15 corridas dan exactamente las mismas cifras en ejecuciones repetidas, en un entorno nuevo y con NumPy 2.3.5 o 2.4.6.
* **Lo que falta:** la ejecución original de P2 en Colab no se conservó, y el CSV no se comparó con una descarga nueva de UCI (coincide con el hash normalizado registrado).
* No se incluyen datos personales propios ni credenciales. No se ha elegido una licencia de código: hasta que el equipo la defina, aplican los derechos de autor por defecto.

## 20. Declaración de uso de inteligencia artificial generativa

* Según el protocolo y el manuscrito, el equipo usó **ChatGPT** para apoyar el diseño del protocolo, la búsqueda y síntesis de fuentes, la redacción LaTeX, la integración, el análisis de CSV y el desarrollo de código.
* La consolidación de P1 en este repositorio se realizó con asistencia de **Claude (Anthropic)**.
* **P2:** como el equipo no conservaba los archivos de P2, **todo el código de P2** (`src/p2_experimento.py`, `src/auditar_evidencia.py`, `src/p2_figuras.py`, `src/generar_poc.py`, el notebook P2 y `tests/test_p2.py`) y **todos los resultados de `resultados/p2/`** (salvo `originales/paquete_recibido/`) se **generaron con asistencia de Claude (Anthropic) el 2026-12-18**, a partir del protocolo del manuscrito. Las cifras proceden de ejecuciones reales de ese código sobre UCI 697; no se usaron datos sintéticos ni se escribieron métricas a mano. Las cifras del manuscrito se usaron solo para compararlas después de ejecutar, sin ajustar nada para acercarse a ellas.
* Las fuentes bibliográficas no se verificaron durante la consolidación. El equipo conserva la autoría y la responsabilidad de la entrega, y debe revisar y aprobar el código generado.

## 21. Referencias

1. Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
2. Realinho, V., Martins, M. V., Machado, J. y Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. CC BY 4.0.
3. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408. https://doi.org/10.1037/h0042519
4. Rumelhart, D. E., Hinton, G. E. y Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
5. Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79, 2554–2558. https://doi.org/10.1073/pnas.79.8.2554
6. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics*, 43, 59–69. https://doi.org/10.1007/BF00337288
7. Ackley, D. H., Hinton, G. E. y Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9, 147–169. https://doi.org/10.1207/s15516709cog0901_7
8. Kirkpatrick, S., Gelatt, C. D. y Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220, 671–680. https://doi.org/10.1126/science.220.4598.671
9. Broomhead, D. S. y Lowe, D. (1988). Multivariable functional interpolation and adaptive networks. *Complex Systems*, 2, 321–355.
10. Saito, T. y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
11. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Referencias 1–10 transcritas del manuscrito Act02 v2.1, sin verificar en esta consolidación.

## 22. Estado del proyecto

| Elemento | Estado |
|---|---|
| Protocolo P1 | v1.0 candidato, **pendiente de aprobación** del equipo y del docente |
| Línea base P1 (validación) | Ejecutada y verificada (`v1.0-rc1`); sin cambios en esta versión |
| Protocolo P2 y extensión RBF16 | v2.1 candidato, **pendiente de aprobación**; la aprobación docente de RBF16 no está documentada |
| P2 — 15 corridas (validación) | Reconstruidas con IA, auditadas y reproducidas (`v2.1-rc1`, rama `p2`); **pendiente de revisión del equipo** |
| Integración de `p2` en `main` | Pendiente de decisión del equipo |
| Manuscrito | Fuera de este repositorio; su actualización corresponde al compañero responsable |
| P3 — contraste en prueba reservada | No iniciada; prueba reservada intacta |
