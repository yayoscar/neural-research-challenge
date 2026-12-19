# Detección temprana del riesgo de deserción escolar mediante redes neuronales — P1, P2 y P3

Investigación doctoral experimental sobre detección temprana del abandono universitario con redes neuronales, usando siete variables académicas disponibles al momento de la matrícula (UCI 697).

> **Resultado final de P3 (prueba reservada).** La hipótesis de que MLP16 supera a la neurona logística queda **inconclusa**: Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> = **−0.0094**, IC bootstrap pareado 95 % **[−0.0401, 0.0203]**. No se cumple el criterio fijado en P1 (Δ ≥ 0.02 y límite inferior > 0). La neurona logística tiene la AP más alta en las cinco semillas, igual que en validación.

> **Origen del código y de los resultados.** El código de P2 es una reconstrucción hecha con asistencia de IA (Claude, de Anthropic) el 2026-12-18, porque el equipo no conservó los archivos originales de Colab. El código de P3 también se escribió con asistencia de IA (2026-12-19). Todas las cifras provienen de ejecuciones reales con UCI 697. No hay revisión humana del código ni reproducción independiente registradas todavía. Ver [`documentacion/p3/declaracion_ia.md`](documentacion/p3/declaracion_ia.md).

**Versión:** `v3.0.0` (rama `p3`). Protocolo **candidato**: su aprobación por el equipo y el docente no está registrada.

## 1. Identificación institucional

| | |
|---|---|
| Institución | Universidad del Sur |
| Programa | Doctorado en Sistemas Computacionales |
| Seminario | Redes Neuronales — DSC409 |
| Docente | Dr. Alejandro Concha |
| Equipo | 007: Aarón Antero Borboa Jaimes (metodología de investigación) y Oscar Pérez Olan (ejecución del código y reproducibilidad) |
| Actividades | P1. Protocolo y línea base · P2. Comparación de arquitecturas · P3. Artefacto científico reproducible y validación final |

## 2. Descripción del proyecto

La deserción escolar es un fenómeno multifactorial. Los registros de matrícula pueden ayudar a identificar a estudiantes que requieren apoyo antes de tener calificaciones. Una alerta predictiva no explica las causas del abandono ni garantiza que una intervención lo evite.

**Pregunta.** ¿En qué medida una red feedforward con una capa oculta de 16 neuronas (MLP16) supera a una neurona logística sin capas ocultas en precisión promedio (AP) para identificar abandono con siete variables de matrícula?

**Hipótesis.** Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> en la prueba reservada. H0: Δ ≤ 0; H1: Δ > 0. Evidencia favorable si Δ ≥ 0.02 y el límite inferior del IC bootstrap pareado del 95 % (2 000 remuestreos estratificados, semilla 2027, semilla de modelo 17) es > 0. No rechazar H0 no prueba equivalencia.

## 3. Continuidad P1 → P2 → P3

| Etapa | Rama / versión | Qué aporta | Partición usada |
|---|---|---|---|
| P1 | `main`, `v1.0-rc1` | Protocolo, datos, particiones congeladas, línea base Lineal | Validación |
| P2 | `p2`, `v2.1-rc1` | MLP16 (contraste primario) y RBF16 (exploratoria); 15 corridas | Validación |
| P3 | `p3`, `v3.0.0` | Auditoría, congelamiento, evaluación única en la prueba, robustez, artefacto reproducible | **Prueba reservada** |

P3 no cambia la pregunta, la hipótesis, los datos, las particiones, las arquitecturas, los hiperparámetros, las semillas, el umbral ni la métrica. El protocolo se congeló en el commit `ca134eb` antes de puntuar la prueba; los resultados están en el commit siguiente (`7ee9254`). Documentos: [`auditoria_inicial.md`](documentacion/p3/auditoria_inicial.md), [`protocolo_congelado.md`](documentacion/p3/protocolo_congelado.md), [`config/p3_config.yaml`](config/p3_config.yaml).

## 4. Arquitecturas evaluadas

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


Configuración común: Adam (0.001), L2 0.001, lote 64, máximo 300 épocas, tolerancia 1e-5, paciencia 20, sin parada temprana, un hilo por ajuste; semillas 17, 23, 41, 59 y 71; umbral 0.5. Particiones 2654 / 885 / 885 (semilla 2026), congeladas en [`resultados/p1/particiones_congeladas.csv`](resultados/p1/particiones_congeladas.csv). En P3 cada modelo se entrena solo con las 2654 filas de entrenamiento.

## 5. Datos: obtención y licencia

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository, conjunto 697, DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), licencia **CC BY 4.0**. 4424 registros de una institución de Portugal; Dropout 1421, Graduate 2209, Enrolled 794. Etiqueta: Dropout = 1; Graduate o Enrolled = 0.

El CSV **no se redistribuye**. Descarga y verificación: [`data/README.md`](data/README.md). SHA-256 del CSV normalizado: `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376`. Si no coincide, el código se detiene.

## 6. Instalación

Requisitos: Python 3.13 (verificado con 3.13.18) y Git.

```bash
git clone -b p3 https://github.com/yayoscar/neural-research-challenge.git
cd neural-research-challenge
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
curl -L -o data/data.csv https://archive.ics.uci.edu/static/public/697/data.csv
python scripts/verificar_hashes.py
```

`requirements.txt` fija numpy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.18.1, matplotlib 3.10.8, threadpoolctl 3.8.0, pyyaml 6.0.5, Jupyter y pytest.

## 7. Ejecución local

Todo en un paso (entorno nuevo, hashes, pruebas, reproducción de P3 y comparación):

```bash
bash scripts/ejecutar_p3.sh
```

Por partes:

```bash
python src/p3_validacion.py --referencia resultados/p3      # 15 corridas en la prueba + contraste + robustez (≈ 2 min)
python src/p3_figuras.py --evidencia resultados/p3/nueva_ejecucion --out resultados/p3/nueva_ejecucion/figuras
python -m pytest -v tests                                    # DSC409_RUN_NOTEBOOK=1 para ejecutar también los notebooks
```

Las ejecuciones nuevas van a `resultados/p3/nueva_ejecucion/` (ignorada por Git). La evidencia de `resultados/p3/` no se sobrescribe. `--ensayo` repite el flujo usando validación en lugar de la prueba, solo para depurar. P1 y P2 se ejecutan como antes: `python src/baseline.py --exigir-particiones` y `python src/p2_experimento.py --referencia resultados/p2/reconstruccion`.

## 8. Ejecución en Google Colab

1. Abra `https://colab.research.google.com/github/yayoscar/neural-research-challenge/blob/p3/notebooks/P3_validacion_final_v3.0.ipynb`.
2. Ejecute la celda 1 (clona `p3` e instala `requirements.txt`). Si se instalaron versiones nuevas, reinicie la sesión y continúe en la celda 2.
3. Si Colab no descarga el CSV, súbalo a `/content/neural-research-challenge/data/data.csv`.
4. Ejecute el resto. La celda 13 compara su ejecución con la evidencia y descarga un ZIP.

Copia ejecutada con todas las salidas: [`notebooks/ejecutados/P3_validacion_final_v3.0_ejecutado.ipynb`](notebooks/ejecutados/P3_validacion_final_v3.0_ejecutado.ipynb).

## 9. Resultados experimentales finales (P3, prueba reservada)

885 registros, 284 abandonos (prevalencia 0.3209). Media ± DE muestral de 5 semillas. Fuente: [`resultados/p3/`](resultados/p3/).

| Métrica | Lineal | MLP16 | RBF16 |
|---|---|---|---|
| **AP** | **0.5417 ± 0.0003** | 0.5269 ± 0.0064 | 0.4652 ± 0.0084 |
| AUC-ROC | 0.7257 ± 0.0002 | 0.7068 ± 0.0055 | 0.6546 ± 0.0053 |
| Exactitud | 0.7130 ± 0.0011 | 0.7049 ± 0.0072 | 0.6834 ± 0.0063 |
| Precisión | 0.5880 ± 0.0032 | 0.5633 ± 0.0202 | 0.5240 ± 0.0324 |
| Sensibilidad | 0.3528 ± 0.0016 | 0.3606 ± 0.0230 | 0.1394 ± 0.0225 |
| F1 | 0.4410 ± 0.0018 | 0.4392 ± 0.0173 | 0.2198 ± 0.0296 |
| AP en validación (P2) | 0.5593 | 0.5285 | 0.4379 |
| AP en entrenamiento | 0.5918 | 0.7003 | 0.4815 |

**Contraste primario (semilla 17):** AP Lineal 0.5415, AP MLP16 0.5321, Δ = −0.0094, IC 95 % [−0.0401, 0.0203] → **hipótesis inconclusa**. Exploratorios: RBF16 − Lineal −0.0642 [−0.1070, −0.0183]; RBF16 − MLP16 −0.0548 [−0.1026, −0.0069].

**Lectura.** Lineal tiene la AP más alta en las cinco semillas y en todas las condiciones de robustez. MLP16 tiene la mayor brecha entre entrenamiento y prueba y empeora con 600 épocas, lo que es compatible con sobreajuste. Con umbral 0.5 ningún modelo detecta más del 37 % de los abandonos. Detalle: [`resultados_finales.md`](documentacion/p3/resultados_finales.md), [`discusion.md`](documentacion/p3/discusion.md), [`conclusiones.md`](documentacion/p3/conclusiones.md).

| AP en prueba | Curvas precisión–sensibilidad | Distribución bootstrap del contraste |
|---|---|---|
| ![AP](figuras/p3/fig01_ap_comparacion.png) | ![PR](figuras/p3/fig02_curvas_pr.png) | ![Bootstrap](figuras/p3/fig09_bootstrap_contraste.png) |

Las nueve figuras (PNG 300 ppp y PDF) están en [`figuras/p3/`](figuras/p3/).

### Resultados de validación de P2 y P1 (sin cambios)

**P2, validación (reconstrucción del 2026-12-18):**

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

**P1, línea base en validación:**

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

## 10. Estructura del repositorio

```text
neural-research-challenge/
├── .github/workflows/reproducibilidad.yml   # CI: hashes, pytest, reproducción de P3
├── config/p3_config.yaml                    # configuración congelada de P3
├── data/README.md                           # fuente, licencia, descarga y hash (sin datos)
├── documentacion/
│   ├── protocolo_v1.0.md, bitacora_tecnica.md, informe_reproducibilidad.md   # P1 (rutas sin mover)
│   ├── p2/                                  # bitácora, informe y cambios de protocolo de P2
│   └── p3/                                  # auditoría, protocolo, metodología, resultados, discusión, defensa…
├── figuras/p3/                              # 9 figuras en PNG y PDF
├── notebooks/
│   ├── P1_linea_base.ipynb, P2_Colab_v2.1.ipynb, P3_validacion_final_v3.0.ipynb
│   ├── ejecutados/                          # copias con salidas
│   └── original/                            # notebook original del equipo (P1)
├── poc/PoC_P2_Equipo007_v2.html             # PoC de P2 (solo validación)
├── resultados/
│   ├── p1/                                  # particiones congeladas y reproducción de P1
│   ├── p2/                                  # reconstrucción, reproducción, auditorías, figuras de P2
│   └── p3/                                  # evidencia de P3 (ver abajo)
├── scripts/ejecutar_p3.sh, verificar_hashes.py
├── src/baseline.py, p2_experimento.py, auditar_evidencia.py, p2_figuras.py, generar_poc.py,
│       p3_validacion.py, p3_figuras.py
├── tests/test_integridad.py (P1), test_p2.py (P2), test_p3.py (P3)
├── CHANGELOG.md
└── requirements.txt
```

`resultados/p3/`: `resultados_prueba.csv` (15 corridas), `resumen_metricas.csv`, `predicciones.csv` (13 275), `matrices_confusion.csv`, `tiempos_ejecucion.csv`, `sensibilidad.csv`, `casos_fallo.csv`, `contraste_hipotesis.csv`, `bootstrap_deltas.csv`, `ap_por_semilla.csv`, `bitacora.json` (commit, hash de configuración, versiones), `entorno_pip_freeze.txt`, `reproduccion_limpia/` y `auditorias/pruebas_pytest.txt`. No se guardan modelos serializados.

## 11. Reproducibilidad

* Congelamiento en Git antes de la prueba, verificado por una prueba automática.
* Hash del CSV normalizado y de las particiones; el código se detiene si no coinciden.
* Reproducción en clon y entorno virtual nuevos, notebook ejecutado y `pytest`: **diferencia 0.0**; **43 pruebas aprobadas** (P1, P2 y P3, con los tres notebooks).
* GitHub Actions repite pruebas y evaluación al publicar la rama.
* Solo cambian los tiempos, que dependen del equipo.
* **Pendiente:** la reproducción independiente por un integrante distinto del autor principal ([`registro_reproduccion_independiente.md`](documentacion/p3/registro_reproduccion_independiente.md)). La ejecución automática no la sustituye.

Informe completo: [`documentacion/p3/informe_reproducibilidad.md`](documentacion/p3/informe_reproducibilidad.md).

## 12. Limitaciones

* Una institución portuguesa, datos retrospectivos (2008/09–2018/19), partición aleatoria: sin validación externa ni temporal.
* Prueba de 885 registros: IC de ±0.03 para Δ; no hay potencia para diferencias pequeñas ni diseño de equivalencia.
* Umbral fijo 0.5 con baja sensibilidad; puntuaciones no calibradas; sin análisis de equidad.
* Enrolled cuenta como «no abandono» y genera casi la mitad de las falsas alertas.
* Presupuesto fijo de 300 épocas con avisos de convergencia.
* Código de P2 y P3 generado con IA, sin revisión humana registrada; protocolo sin aprobación registrada.
* No se evalúa ninguna intervención; el uso posible se limita a apoyar la revisión humana.

Detalle: [`documentacion/p3/amenazas_validez.md`](documentacion/p3/amenazas_validez.md).

## 13. Contribuciones

Roles declarados por el equipo: Aarón Antero Borboa Jaimes (metodología de investigación) y Oscar Pérez Olan (ejecución del código y reproducibilidad). El código, las ejecuciones y la documentación de P2 y P3 se generaron con asistencia de IA a petición del equipo. Ver [`contribuciones.md`](documentacion/p3/contribuciones.md), que no atribuye revisiones humanas sin evidencia.

## 14. Declaración de uso de IA

* El equipo declara en su protocolo y manuscrito el uso de **ChatGPT** en P1 y P2.
* La consolidación de P1, la reconstrucción de P2 y todo P3 se hicieron con asistencia de **Claude (Anthropic)**.
* No se generaron datos sintéticos ni se escribieron cifras a mano: todos los resultados salen de ejecuciones reales.
* Las verificaciones son automáticas; la revisión humana del código y la reproducción independiente están pendientes.

Declaración completa: [`documentacion/p3/declaracion_ia.md`](documentacion/p3/declaracion_ia.md).

## 15. Referencias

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

Las referencias 1–10 se transcribieron del manuscrito Act02 v2.1 con sus DOI para que puedan verificarse; no se comprobaron contra los editores en esta consolidación. La matriz bibliográfica completa está en el PDF del protocolo.

## 16. Estado del proyecto

| Elemento | Estado |
|---|---|
| Protocolo (P1 v1.0, P2 v2.1, P3 v3.0.0) | Candidato; **aprobación pendiente** del equipo y del docente |
| P1 (`main`) | Verificada; etiqueta `v1.0-rc1` pendiente de publicar en GitHub |
| P2 (`p2`) | Reconstrucción con IA auditada; revisión del equipo pendiente; etiqueta `v2.1-rc1` pendiente |
| P3 (`p3`) | Evaluación final hecha, reproducida y probada; hipótesis inconclusa |
| Reproducción independiente por un integrante | **Pendiente** |
| Fusión de `p2` o `p3` en `main` | Pendiente de decisión del equipo |
| Licencia de código | No elegida; aplican los derechos de autor por defecto |
| Artículo IEEE, póster y presentación | Insumos en [`evidencias_articulo.md`](documentacion/p3/evidencias_articulo.md) y [`guia_defensa.md`](documentacion/p3/guia_defensa.md) |
