# Detección temprana del riesgo de deserción escolar mediante redes neuronales — P1: protocolo y línea base

Investigación doctoral experimental sobre detección temprana del abandono universitario mediante redes neuronales. Este repositorio contiene la actividad **P1. Protocolo y línea base experimental**: una neurona logística feedforward entrenada con siete variables académicas disponibles al momento de la matrícula, evaluada en un conjunto de validación de UCI 697. La comparación con una red multicapa (P2) y el contraste final en la prueba reservada (P3) no forman parte de esta entrega.

**Versión:** `v1.0-rc1` (candidata). La versión `v1.0` depende de la aprobación del protocolo por el equipo y el docente.

## 1. Identificación institucional

| | |
|---|---|
| Institución | Universidad del Sur |
| Programa | Doctorado en Sistemas Computacionales |
| Seminario | Redes Neuronales — DSC409 |
| Docente | Dr. Alejandro Concha |
| Equipo | 007 (integrantes según el PDF del protocolo entregado) |
| Actividad | P1. Protocolo y línea base experimental |
| Línea de investigación | Sistemas inteligentes para crear organizaciones inteligentes |

## 2. Problema de investigación

La deserción escolar es un fenómeno multifactorial que afecta la trayectoria educativa y la capacidad de las instituciones para organizar acciones de acompañamiento. Los registros de matrícula pueden aportar información para identificar a estudiantes que requieren apoyo antes de contar con calificaciones del primer semestre. Una alerta predictiva no equivale a conocer las causas del abandono ni garantiza que una intervención lo evite.

El estudio evalúa una limitación concreta de las redes neuronales: si la representación no lineal de una capa oculta aporta una ventaja predictiva respecto de una neurona sin capas ocultas cuando la información disponible es limitada.

**Brecha operacional.** La literatura ya incluye predicción temprana con redes neuronales; no se afirma que sea inédita. La oportunidad delimitada es comprobar, en UCI 697 y con entradas exclusivamente académicas de matrícula, cuánto aporta una capa oculta cuando se controla el procedimiento de aprendizaje y se prioriza la detección de abandono.

## 3. Pregunta científica e hipótesis (según el protocolo)

**Pregunta.** ¿En qué medida una red neuronal feedforward con una capa oculta de 16 neuronas supera a una neurona logística sin capas ocultas en precisión promedio (AP) para identificar abandono en educación superior a partir de siete variables académicas disponibles al matricularse?

**Hipótesis.** Sea Δ = AP<sub>MLP</sub> − AP<sub>lineal</sub> en la población representada por la prueba reservada. H0: Δ ≤ 0 frente a H1: Δ > 0. Diferencia de interés práctico: Δ ≥ 0.02. En P3 se considerará evidencia favorable si el límite inferior del intervalo bootstrap pareado del 95 % es mayor que cero y la diferencia observada alcanza 0.02. No rechazar H0 no prueba equivalencia. **La hipótesis se contrastará únicamente en P3**; P1 no aporta evidencia a favor ni en contra.

Protocolo completo (transcripción en Markdown, pendiente de aprobación): [`documentacion/protocolo_v1.0.md`](documentacion/protocolo_v1.0.md).

## 4. Conjunto de datos

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository, conjunto 697. DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89). Licencia **CC BY 4.0**. Registros de una institución de educación superior de Portugal (2008/09–2018/19 según sus autores).

* 4424 registros, 36 predictores y `Target` con tres estados: Dropout (1421), Graduate (2209) y Enrolled (794).
* Objetivo binario: **Dropout = 1**; Graduate o Enrolled = 0 («no abandono observado», no garantía de graduación).
* SHA-256 del CSV normalizado: `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` (verificado).
* El dataset **no se redistribuye**. Instrucciones de descarga y comprobación: [`data/README.md`](data/README.md).

## 5. Variables y preprocesamiento

| Tipo | Variables | Tratamiento |
|---|---|---|
| Numéricas (3) | `Application order`, `Previous qualification (grade)`, `Admission grade` | `StandardScaler` |
| Categóricas (4) | `Course`, `Previous qualification`, `Daytime/evening attendance`, `Application mode` | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` |
| Excluidas | Rendimiento del 1.º y 2.º semestre, variables demográficas, socioeconómicas y macroeconómicas | — |

El preprocesamiento está dentro de un `Pipeline` y se ajusta **solo con el conjunto de entrenamiento**. `Daytime/evening attendance` es el turno, no la asistencia.

## 6. Arquitectura neuronal de referencia

Neurona logística feedforward: `MLPClassifier(hidden_layer_sizes=())`, p(y = 1 | x) = σ(wᵀx + b). No es el perceptrón clásico de activación escalón: usa salida sigmoide, entropía cruzada binaria con regularización L2 y el mismo optimizador que usará la MLP de P2, para aislar el efecto de la arquitectura. Con las 54 entradas codificadas (3 numéricas + 51 indicadores observados en entrenamiento) tiene **55 parámetros**. `activation='tanh'` se declara por coherencia con P2, pero no actúa sin capa oculta.

## 7. Configuración experimental

| Parámetro | Valor |
|---|---|
| Particiones | 60 % entrenamiento (2654), 20 % validación (885), 20 % prueba reservada (885); estratificadas por las tres etiquetas; semilla 2026 |
| Optimizador | Adam, tasa de aprendizaje 0.001 |
| Regularización L2 (`alpha`) | 0.001 |
| Tamaño de lote | 64 |
| Máximo de épocas | 300 |
| Tolerancia / épocas sin mejora | 1e-5 / 20 |
| Parada temprana sobre validación | Desactivada |
| Semillas | 17, 23, 41, 59, 71 (semilla 17 = comparación primaria) |
| Umbral | `score >= 0.5` |
| Métrica principal | `average_precision_score` (AP), no área trapezoidal PR |
| Métricas secundarias | F1, sensibilidad, precisión, exactitud, matriz de confusión |
| Cómputo | CPU ordinaria; sin GPU ni servicios externos de IA |

Las particiones se generan con las dos llamadas a `train_test_split` del notebook original (primero 20 % de prueba, luego 25 % del resto para validación) y están **congeladas** en [`resultados/p1/particiones_congeladas.csv`](resultados/p1/particiones_congeladas.csv). Cada ejecución reconstruye el orden de entrenamiento original y verifica fila por fila esa pertenencia; si no coincide, se detiene. La prueba reservada no se ajusta, no se predice y no se puntúa.

## 8. Instalación

Requisitos: Python 3.13 (verificado con 3.13.18) y Git.

```bash
git clone https://github.com/yayoscar/neural-research-challenge.git
cd neural-research-challenge
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
curl -L -o data/data.csv https://archive.ics.uci.edu/static/public/697/data.csv
```

En Windows sin `curl`, consulte [`data/README.md`](data/README.md).

## 9. Ejecución local

Línea base sin interfaz gráfica (5 semillas, unos segundos en CPU):

```bash
python src/baseline.py --exigir-particiones
```

Las salidas se escriben en `resultados/p1/nueva_ejecucion/` (excluida de Git) y se comparan automáticamente con la evidencia versionada en `resultados/p1/reproduccion/` (`comparacion_con_referencia.csv`, `comparacion_predicciones.json`). La evidencia versionada no se sobrescribe.

Notebook:

```bash
jupyter notebook notebooks/P1_linea_base.ipynb
```

Pruebas de integridad (incluida la ejecución del notebook de inicio a fin):

```bash
DSC409_RUN_NOTEBOOK=1 python -m pytest -v tests     # Windows PowerShell: $env:DSC409_RUN_NOTEBOOK="1"; python -m pytest -v tests
```

## 10. Ejecución en Google Colab

1. Abra `https://colab.research.google.com/github/yayoscar/neural-research-challenge/blob/main/notebooks/P1_linea_base.ipynb`.
2. Ejecute la **celda 1**: clona el repositorio e instala `requirements.txt`.
3. Si se instalaron versiones nuevas, use *Entorno de ejecución → Reiniciar sesión* y continúe desde la **celda 2**, que muestra las versiones efectivas y señala cualquier diferencia.
4. Si Colab no puede descargar el CSV, súbalo al panel de archivos como `/content/neural-research-challenge/data/data.csv`.
5. Ejecute las celdas restantes. La celda 6 empaqueta y descarga los resultados nuevos.

No se requieren credenciales.

## 11. Resultados experimentales

### 11.1 Evidencia original del equipo

No existe evidencia previa: el equipo indicó que no había archivos de resultados (`resultados_P1.zip`) y que debían generarse en esta consolidación. El encargo citaba cifras de referencia (AP media ≈ 0.5593, exactitud 0.7214, precisión 0.6129, sensibilidad 0.3577, F1 0.4518; semilla 17: VN 538, FP 63, FN 182, VP 102); se tratan como **cifras declaradas no verificadas**. Ver [`resultados/p1/originales/README.md`](resultados/p1/originales/README.md).

### 11.2 Resultados generados y reproducidos (validación, 885 registros, prevalencia 0.3209)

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

## 12. Gráficas y análisis preliminar

| Curva precisión–sensibilidad (semilla 17) | Pérdida de entrenamiento (semilla 17) | Matriz de confusión (semilla 17) |
|---|---|---|
| ![Curva PR](resultados/p1/reproduccion/curva_pr.png) | ![Pérdida](resultados/p1/reproduccion/perdida.png) | ![Matriz de confusión](resultados/p1/reproduccion/confusion.png) |

**Análisis preliminar (solo validación).** La AP de 0.559 supera la prevalencia de 0.321, que es la AP esperada de un clasificador sin información; las siete variables de matrícula contienen señal sobre el abandono. Con el umbral fijo de 0.5 el modelo es conservador: identifica alrededor del 36 % de los casos de abandono (sensibilidad 0.358), con una precisión cercana a 0.61. La dispersión entre semillas es muy baja (DE de AP 0.0002), coherente con un modelo lineal convexo. La pérdida se estabiliza alrededor de 0.542, pero ninguna semilla cumple el criterio de tolerancia en 300 épocas. Estos resultados describen la línea base; no permiten conclusiones sobre la hipótesis, que se contrasta en P3.

## 13. Limitaciones

* **Umbral fijo 0.5:** baja sensibilidad para la clase de abandono; el umbral no se ajusta, por protocolo. Las puntuaciones no son riesgos calibrados.
* **Convergencia:** `ConvergenceWarning` en las cinco semillas al agotar las 300 épocas. No invalida por sí sola el resultado, pero la línea base debe interpretarse como «300 épocas de Adam», no como el óptimo del problema regularizado.
* **Alcance retrospectivo y observacional:** no demuestra causalidad ni evalúa intervenciones.
* **Población:** una institución portuguesa, 2008/09–2018/19; no generaliza a México ni a educación media superior.
* **Información limitada:** solo siete variables de matrícula; no hay identificadores longitudinales ni validación temporal estricta; Enrolled se agrupa con Graduate.
* **Sesgos:** no se garantiza la ausencia de sesgos indirectos; las pruebas verifican el flujo de datos del código, no las propiedades de las variables.
* **Categorías no vistas:** 4 registros de validación tienen una categoría ausente en entrenamiento y se codifican con ceros en ese indicador.

## 14. Estructura del repositorio

```text
neural-research-challenge/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── P1_linea_base.ipynb              # notebook ejecutable (reutiliza src/baseline.py)
│   └── original/P1_linea_base_original.ipynb   # copia íntegra del notebook del equipo
├── src/
│   └── baseline.py                      # línea base sin interfaz gráfica + comparación
├── data/
│   └── README.md                        # fuente, licencia, descarga y hash (sin datos)
├── resultados/
│   └── p1/
│       ├── particiones_congeladas.csv   # pertenencia de referencia (row_id, partition)
│       ├── originales/README.md         # no hubo evidencias previas del equipo
│       └── reproduccion/                # evidencia de la ejecución v1.0-rc1
│           ├── validacion.csv, predicciones_validacion.csv, particiones.csv
│           ├── bitacora.json, resultados.tex
│           ├── curva_pr.png, perdida.png, confusion.png
│           └── pruebas_pytest.txt, entorno_pip_freeze.txt
├── documentacion/
│   ├── protocolo_v1.0.md
│   ├── bitacora_tecnica.md
│   └── informe_reproducibilidad.md
└── tests/
    └── test_integridad.py
```

## 15. Disponibilidad de datos y código

Datos públicos en UCI (CC BY 4.0), descargables con las instrucciones de [`data/README.md`](data/README.md). El código, las particiones congeladas y los resultados de validación están en este repositorio. No se incluyen datos personales propios ni credenciales. No se ha elegido una licencia de código: hasta que el equipo la defina, aplican los derechos de autor por defecto.

## 16. Declaración de uso de inteligencia artificial generativa

Según el protocolo, el equipo utilizó ChatGPT para apoyar el diseño inicial del protocolo, la búsqueda y síntesis de fuentes, la redacción LaTeX y el desarrollo del código. La consolidación de este repositorio (auditoría del notebook, `src/baseline.py`, notebook adaptado, pruebas y documentación) se realizó con asistencia de Claude (Anthropic). Todas las cifras proceden de ejecuciones reales registradas en `resultados/p1/reproduccion/`; no se usaron datos sintéticos como evidencia ni se generaron métricas ficticias. Las fuentes bibliográficas no fueron verificadas durante la consolidación: su revisión corresponde al equipo, que conserva la autoría y la responsabilidad de la entrega.

## 17. Referencias y atribución del dataset

* Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2021). *Predict Students' Dropout and Academic Success* [conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. CC BY 4.0.
* Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
* Saito, T. y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Lista completa de las referencias del protocolo (transcritas, no verificadas en esta consolidación): [`documentacion/protocolo_v1.0.md`](documentacion/protocolo_v1.0.md#referencias-transcritas-del-pdf-no-verificadas-por-este-encargo).

## 18. Estado del proyecto

| Elemento | Estado |
|---|---|
| Protocolo P1 | v1.0 candidato, **pendiente de aprobación** del equipo y del docente |
| Línea base (validación) | Ejecutada y verificada (`v1.0-rc1`) |
| Particiones | Congeladas para P2 y P3 |
| P2 — MLP de 16 neuronas | No iniciada |
| P3 — contraste en prueba reservada | No iniciada; prueba reservada intacta |
| Etiqueta `v1.0` | Pendiente de aprobación |
