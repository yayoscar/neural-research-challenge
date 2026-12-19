# Auditoría inicial de la rama `p2` antes de P3

Fecha: 2026-12-19 (UTC). Rama auditada: `p2`, commit `5d2f013`. Rama nueva: `p3`, creada desde ese commit. La auditoría se hizo **antes de cualquier acceso al conjunto de prueba reservado** y la realizó un asistente de IA (Claude, de Anthropic) a petición del equipo. No es una auditoría humana.

## 1. Estructura revisada

| Elemento | Ubicación en `p2` | Estado |
|---|---|---|
| Línea base P1 | `src/baseline.py`, `notebooks/P1_linea_base.ipynb`, `notebooks/original/` | Presente; el notebook original se conserva sin cambios |
| Experimento P2 | `src/p2_experimento.py`, `src/auditar_evidencia.py`, `src/p2_figuras.py`, `src/generar_poc.py`, `notebooks/P2_Colab_v2.1.ipynb` | Presente; reconstrucción con IA (ver §7) |
| Resultados P1 | `resultados/p1/reproduccion/`, `resultados/p1/particiones_congeladas.csv` | Presentes |
| Resultados P2 | `resultados/p2/reconstruccion/`, `resultados/p2/reproduccion/`, `resultados/p2/auditorias/`, `resultados/p2/originales/` | Presentes |
| Documentación | `documentacion/protocolo_v1.0.md`, `documentacion/bitacora_tecnica.md`, `documentacion/informe_reproducibilidad.md`, `documentacion/p2/*.md` | Presente |
| Pruebas | `tests/test_integridad.py` (P1), `tests/test_p2.py` (P2) | Presentes |
| Dependencias | `requirements.txt` (Python 3.13.18; NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.18.1, matplotlib 3.10.8, threadpoolctl 3.8.0) | Versiones fijadas |
| Datos | `data/` excluida de Git; `data/README.md` documenta fuente, licencia y hash | El CSV no se redistribuye |

La estructura de `p2` no usa las carpetas `documentacion/p1/`, `figuras/` ni `config/`. P3 añade `config/`, `documentacion/p3/`, `resultados/p3/`, `figuras/p3/`, `scripts/` y `.github/workflows/` sin mover archivos de P1 ni P2, para no romper rutas ni pruebas existentes.

## 2. Problema, pregunta e hipótesis recuperados

Fuente: `documentacion/protocolo_v1.0.md` (transcripción del PDF Act01), confirmada en el manuscrito Act02 v2.1 (§I-A) y en `documentacion/p2/cambios_protocolo.md`.

* **Pregunta.** ¿En qué medida una red feedforward con una capa oculta de 16 neuronas (MLP16) supera a una neurona logística sin capas ocultas en AP para identificar abandono con siete variables académicas de matrícula?
* **Hipótesis.** Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> en la población representada por la prueba reservada. H0: Δ ≤ 0; H1: Δ > 0.
* **Criterio de contraste (fijado en P1, antes de P3).** Evidencia favorable si Δ observado ≥ 0.02 **y** el límite inferior del IC bootstrap pareado del 95 % es > 0. Bootstrap: 2 000 remuestreos pareados estratificados por etiqueta, semilla 2027, intervalo percentil 2.5–97.5. Semilla de modelo 17 para la comparación primaria; las cinco semillas miden estabilidad. RBF16 es exploratoria y no sustituye el contraste.

## 3. Configuración recuperada

| Elemento | Valor | Fuente en código |
|---|---|---|
| Variables | 3 numéricas estandarizadas + 4 categóricas one-hot → 54 entradas | `baseline.NUM`, `baseline.CAT`, `baseline.build_pipeline` |
| Etiqueta | Dropout = 1; Graduate o Enrolled = 0 | `baseline` y `p2_experimento.run` |
| Particiones | 2654 / 885 / 885, semilla 2026, estratificadas por `Target` | `baseline.make_splits` |
| Lineal | `MLPClassifier(hidden_layer_sizes=())`, 55 parámetros | `baseline.MODEL_PARAMS` |
| MLP16 | 54 → 16 tanh → sigmoide, 897 parámetros | `p2_experimento.build_pipeline` |
| RBF16 | K-means 16 centros (10 reinicios, 300 iteraciones) solo con entrenamiento; σ = mediana de distancias positivas entre centros; salida 17 parámetros | `p2_experimento.RBFGaussiana` |
| Entrenamiento | Adam 0.001, L2 0.001, lote 64, máx. 300 épocas, tol 1e-5, paciencia 20, sin parada temprana | `baseline.MODEL_PARAMS` |
| Semillas | 17, 23, 41, 59, 71 | `baseline.SEEDS` |
| Umbral | 0.5 | `baseline.THRESHOLD` |
| Métrica principal | AP (`average_precision_score`) | protocolo §III |
| Hilos | 1 por ajuste | `threadpool_limits(1)` |

## 4. Integridad de datos y particiones

Comprobado el 2026-12-19 con la copia de `data.csv` que el equipo aportó en P1:

| Comprobación | Resultado |
|---|---|
| SHA-256 del archivo | `19d658aea6344d0416a5094be2af2c479d4a91750677c2203da87701289edbab`, igual al registrado en `documentacion/p2/informe_reproducibilidad.md` |
| SHA-256 normalizado esperado | `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` (el código lo recalcula y se detiene si no coincide; ver `resultados/p3/` y la bitácora de P3) |
| SHA-256 de `resultados/p1/particiones_congeladas.csv` | `55c4cf06316dc5e2ae59b3e951fc160561b903c350b850fb930362b3ec438523` |
| Tamaños de partición | train 2654, validation 885, test_reserved 885 |
| `particiones.csv` de P1 reproducción, P2 reconstrucción, P2 reproducción y paquete recibido de Colab | Las cuatro idénticas fila por fila a las particiones congeladas |

## 5. Uso previo del conjunto de prueba

| Comprobación | Resultado |
|---|---|
| Filas en `resultados/p1/reproduccion/predicciones_validacion.csv` | 885, todas de validación |
| Filas en `resultados/p2/reconstruccion/predicciones_validacion_p2.csv` | 13 275, todas de validación |
| Filas en `resultados/p2/reproduccion/predicciones_validacion_p2.csv` | 13 275, todas de validación |
| Filas en el paquete de Colab recibido (`resultados/p2/originales/paquete_recibido/`) | 885, todas de validación |
| Código de P1 y P2 | `fit` solo con entrenamiento; `predict_proba` solo con validación; ninguna selección, ajuste ni métrica usa `test` |
| Modelos serializados | No existen `.joblib` ni `.pkl` |

**Conclusión:** no hay evidencia de que la prueba reservada se haya usado para entrenar, seleccionar ni ajustar. La configuración de los tres modelos quedó fijada en P1–P2 sin información de la prueba.

## 6. Bitácora e informe de reproducibilidad de P2

* Auditoría de 27 comprobaciones aprobada para la reconstrucción y la reproducción.
* Reproducción en entorno limpio, notebook y NumPy 2.3.5: diferencia 0.0.
* 26/26 pruebas `pytest`.
* Las 15 corridas terminan en 300 épocas con `ConvergenceWarning`; no se cambiaron épocas.
* Resultados de validación (media ± DE, 5 semillas): AP Lineal 0.5593 ± 0.0002, MLP16 0.5285 ± 0.0078, RBF16 0.4379 ± 0.0089. Lineal tiene la AP más alta en las cinco semillas.

## 7. Resultados originales de Colab frente a la reconstrucción

| Origen | Qué contiene | Cómo se trata en P3 |
|---|---|---|
| Ejecución del equipo en Colab, P1 (paquete recibido) | Línea base Lineal, 5 semillas, validación | Evidencia original; coincide con la reproducción de P1 |
| Ejecución del equipo en Colab, P2 | **No se conservó.** Solo existen las cifras declaradas en el manuscrito Act02 v2.1 | No hay archivos que auditar |
| Reconstrucción con IA de P2 (2026-12-18) | Código y 15 corridas | Coincide con 61/61 cifras del manuscrito; es la implementación que P3 usa |

## 8. Inconsistencias encontradas y su clasificación

| Id | Hallazgo | ¿Compromete la validación final? | Decisión |
|---|---|---|---|
| A1 | El código y los resultados de P2 son una reconstrucción con IA, no la ejecución original de Colab | No, por tres motivos: la configuración se fijó con el texto del protocolo antes de ver métricas; la reconstrucción reproduce exactamente las 61 cifras del manuscrito; y la prueba no se usó. El riesgo que queda es que la implementación difiera de la del equipo en algún detalle no reflejado en esas cifras | **No crítica.** Se declara en todos los documentos de P3 y como amenaza a la validez (`amenazas_validez.md`) |
| A2 | El protocolo P1 v1.0, la extensión RBF y P2 no tienen aprobación del equipo ni del docente registrada | No es una inconsistencia técnica: el criterio de contraste y la configuración están escritos desde P1 y no cambian. Es una brecha de gobierno: si el docente modificara el protocolo después de abrir la prueba, la prueba ya no sería independiente para esa nueva versión | **No crítica, con advertencia.** Los resultados de P3 se etiquetan como candidatos hasta que se registre la aprobación |
| A3 | El código de P2 generado con IA no tiene revisión humana registrada | Igual que A1 | Pendiente humano; procedimiento en `registro_reproduccion_independiente.md` |
| A4 | Las 15 corridas alcanzan 300 épocas con aviso de convergencia | No; es parte del presupuesto fijado | Se conserva; se analiza en robustez |
| A5 | El CSV no se comparó con una descarga nueva de UCI | No; el hash normalizado coincide con el registrado | Se documenta |
| A6 | El manuscrito Act02 dice que los resultados de P2 vienen de Colab; el repositorio no tiene esos archivos | No afecta a P3, pero el texto del artículo debe corregirse | Pendiente del equipo |
| A7 | Etiquetas `v1.0-rc1` y `v2.1-rc1` no existen en GitHub (el entorno rechazó su envío) | No | Pendiente del equipo |

**Resultado de la auditoría:** no se encontró una inconsistencia crítica que obligue a detener la evaluación final. A1 y A2 se mantienen visibles como limitaciones. La decisión de evaluar la prueba reservada sin aprobación formal del protocolo la tomó el equipo al pedir P3 (encargo del 2026-12-19) y queda registrada aquí.
