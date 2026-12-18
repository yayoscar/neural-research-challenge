# Bitácora técnica — P2 v2.1-rc1

Registro cronológico de la integración de P2 en el repositorio. Fechas en UTC salvo indicación. Las cifras citadas provienen de archivos versionados en `resultados/p2/`.

## Aviso de origen (leer primero)

El 2026-12-18 el equipo pidió integrar en el repositorio el notebook P2 v2.1, `p2_experimento.py`, `auditar_evidencia.py`, la PoC y los resultados de las 15 corridas. Al revisar el paquete entregado se comprobó que **no contenía nada de P2**, y el equipo confirmó que no conservaba esos archivos (“No los tenemos, puedes generarlos”).

Por tanto:

* **No existen evidencias originales de P2.** No hay notebook v2.1, scripts, auditorías ni exportaciones de Colab del equipo.
* Todo el código de P2 de este repositorio (`src/p2_experimento.py`, `src/auditar_evidencia.py`, `src/p2_figuras.py`, `src/generar_poc.py`, `notebooks/P2_Colab_v2.1.ipynb`, `tests/test_p2.py`) y todos los resultados de `resultados/p2/` fueron **generados con asistencia de IA (Claude, de Anthropic) el 2026-12-18**, a partir de la descripción del protocolo en el manuscrito Act02 v2.1 y del código de P1.
* La “tabla de referencia” del encargo y las Tablas V–VII del manuscrito se usaron **solo como comparación posterior**. No se copiaron como resultados ni se ajustó nada para acercarse a ellas: la configuración se fijó a partir del texto del protocolo antes de ejecutar, y las diferencias se informan tal como salieron.

## 2026-12-18 — Revisión de insumos

| Insumo | Hallazgo |
|---|---|
| `DSC409_P2_Equipo007_Final.zip` (SHA-256 `7466195…283a`) | 8 archivos de la línea base **P1 Lineal** exportados de Colab. Sin MLP16 ni RBF16. Se conserva íntegro en `resultados/p2/originales/paquete_recibido/`. |
| Comparación del zip con `resultados/p1/reproduccion/` | `particiones.csv` idéntico byte a byte; métricas y matrices de las 5 semillas idénticas; diferencia máxima de puntuación 1.67e-16; mismas predicciones. Solo cambian tiempos y plataforma. Es evidencia independiente de que la reproducción de P1 coincide con Colab. |
| Manuscrito Act02 v2.1 (PDF) | Describe la configuración de C0, C1 y C2 (Tablas III–IV, Sección IV) y reporta resultados (Tablas V–VII). No se modifica: su actualización corresponde al compañero responsable. |
| Correo y Drive del usuario | Búsqueda de un paquete P2: sin resultados relevantes. |
| `data/data.csv` | Copia aportada por el equipo en P1 (SHA-256 del archivo `19d658ae…dbab`). SHA-256 normalizado coincide con el registrado; 4424 filas; Graduate 2209, Dropout 1421, Enrolled 794. |

## 2026-12-18 — Decisiones de implementación

Todas se tomaron leyendo el protocolo, antes de ver métricas de P2.

| Decisión | Fuente en el manuscrito | Implementación |
|---|---|---|
| Reutilizar el preprocesamiento y el pipeline Lineal de P1 | “Se conserva la pregunta de P1”, Tabla I | `P2.build_pipeline("Lineal", s)` devuelve exactamente `baseline.build_pipeline(s)` |
| MLP16 = 54 → 16 tanh → sigmoide | Ec. (2), Tabla III | `MLPClassifier(hidden_layer_sizes=(16,), activation="tanh", …)` con los mismos parámetros de P1 |
| RBF16 con centros K-means solo en entrenamiento | Ec. (3), Sección III-C | Transformador `RBFGaussiana` dentro del `Pipeline`; `KMeans(16, n_init=10, max_iter=300, random_state=semilla)` |
| Anchura σ global | “mediana de las distancias positivas entre pares de centros” | `np.median(pdist(centros)[>0])` |
| Salida de RBF16 = 17 parámetros supervisados | Tabla III | `MLPClassifier(hidden_layer_sizes=())` sobre las 16 activaciones |
| Un hilo durante el ajuste | “CPU con un hilo durante ajuste” | `threadpoolctl.threadpool_limits(1)` |
| Tiempo incluye la etapa RBF | Sección IV | se mide `pipeline.fit` completo |
| DE muestral | Sección IV | `ddof=1` |
| Sin prueba reservada | Tabla IV | el código solo llama `fit` con entrenamiento y `predict_proba` con validación |
| `PERMITIR_PRACTICA_PROVISIONAL = False` | Encargo, 4.6 | si el hash no coincide, `IntegrityError`; lo provisional solo en `resultados/p2/provisional/` (ignorada por Git) |
| No serializar modelos | Encargo, 8 | no se guardan ni se cargan `.joblib`/`.pkl`; la auditoría lo verifica |

## 2026-12-18 — Ejecuciones

| Ejecución | Carpeta | Entorno | Resultado |
|---|---|---|---|
| Reconstrucción (evidencia versionada) | `resultados/p2/reconstruccion/` | Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.18.1, threadpoolctl 3.8.0, Linux x86_64 | 15 corridas, 13 275 predicciones, 4 500 registros de pérdida, 20.7 s en total |
| Reproducción en entorno limpio | `resultados/p2/reproduccion/` | clon nuevo del repositorio y entorno virtual nuevo con `requirements.txt` | diferencia 0.0 en métricas, puntuaciones y pérdidas; 0 predicciones distintas |
| Notebook ejecutado | `notebooks/ejecutados/P2_Colab_v2.1_ejecutado.ipynb` | mismo entorno; salida temporal en `resultados/p2/nueva_ejecucion/` (ignorada) | sin errores; auditoría aprobada; diferencia 0.0 con la reconstrucción |

Las 15 corridas terminaron en 300 épocas con `ConvergenceWarning`. Por protocolo no se aumentaron las épocas ni se cambió ningún hiperparámetro.

## 2026-12-18 — Verificación

* Auditoría de la reconstrucción y de la reproducción: **27/27 pruebas aprobadas** cada una (`resultados/p2/auditorias/`).
* Comparación informativa con el manuscrito: **61/61 cifras coinciden** al redondeo publicado (máx. |Δ| = 4.67e-05; las celdas enteras de las matrices de confusión coinciden exactamente).
* `pytest`: 26 pruebas aprobadas, incluidas las 15 de P1 y la ejecución completa de ambos notebooks (`resultados/p2/auditorias/pruebas_pytest.txt`).
* PoC: las métricas que calcula el JavaScript al umbral 0.5 coinciden con el CSV en las 15 corridas (diferencia máxima 3.9e-16, comprobado con Node 22).

## Problemas encontrados y soluciones

| Problema | Solución |
|---|---|
| El paquete “P2 final” contenía solo P1 | Se informó al equipo; con su autorización se generó P2 y se documentó el origen en todos los artefactos |
| El contenedor no tenía bibliotecas científicas | Se instalaron las versiones de `requirements.txt` con autorización del usuario |
| Pie de figura cortado y etiquetas superpuestas en el primer render | Pie en dos líneas, márgenes inferiores mayores, etiqueta de prevalencia reubicada; figuras regeneradas |
| Prueba de “sin joblib” daba falso positivo porque el auditor menciona `.joblib` en su documentación | La prueba busca importaciones y llamadas (`import joblib`, `joblib.load`, `pickle.load`), no la palabra |

## Pendientes humanos

Ver la sección “Estado” del README y `cambios_protocolo.md`.
