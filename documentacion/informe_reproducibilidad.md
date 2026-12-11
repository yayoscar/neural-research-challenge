# Informe de reproducibilidad — DSC409 P1 (v1.0-rc1)

Fecha de ejecución: 2026-12-11. Alcance: línea base de P1 (neurona logística) evaluada **solo en validación**. La prueba reservada no se ajustó, no se predijo y no se puntuó.

## 1. Resumen

* El conjunto de datos usado reproduce el **SHA-256 normalizado registrado** en el protocolo (`4b15c8e0…7fd6376`).
* Las particiones generadas con el procedimiento del notebook (semilla 2026) tienen 2654 / 885 / 885 filas, son disjuntas y exhaustivas, y quedaron congeladas en `resultados/p1/particiones_congeladas.csv`.
* Las cinco semillas producen **AP media = 0.5593** (desviación estándar muestral 0.0002) en validación.
* Las cifras coinciden, al redondeo de 4 decimales, con las cifras de referencia declaradas en el encargo. **No hubo archivos originales del equipo** con los cuales comparar fila por fila (ver §5).
* Las cinco ejecuciones agotaron las 300 épocas con `ConvergenceWarning`.
* La ejecución es determinista en este entorno: una segunda ejecución y una ejecución con NumPy 2.3.5 (versión fijada por el notebook original) produjeron puntuaciones idénticas (diferencia absoluta máxima 0.0).

## 2. Datos

| Comprobación | Resultado |
|---|---|
| Fuente | Copia del CSV de UCI 697 aportada por el equipo (`data.csv`, separador `,`, SHA-256 del archivo `19d658aea6344d0416a5094be2af2c479d4a91750677c2203da87701289edbab`). La descarga directa desde UCI estaba bloqueada en el entorno de ejecución, por lo que no se comparó con el archivo publicado hoy por UCI. |
| Registros / columnas | 4424 / 37 (36 predictores + `Target`) |
| Etiquetas | Dropout 1421, Graduate 2209, Enrolled 794 |
| Valores faltantes (7 variables + `Target`) | 0 |
| SHA-256 normalizado | `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376`: **coincide** con el registrado |
| Lectores probados | Lector del repositorio (`;`/`,` explícito), `sep=None` con motor Python (rama local del original) y motor C por defecto (rama URL del original): los tres dan el mismo hash con este archivo |
| Prevalencia de abandono en validación | 284 / 885 = 0.320904 |

## 3. Configuración ejecutada

`MLPClassifier(hidden_layer_sizes=(), activation='tanh', solver='adam', alpha=0.001, batch_size=64, learning_rate_init=0.001, max_iter=300, tol=1e-5, n_iter_no_change=20, early_stopping=False, random_state=semilla)` dentro de un `Pipeline` con `StandardScaler` (3 numéricas) y `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (4 categóricas). Umbral `score >= 0.5`. Semillas 17, 23, 41, 59, 71. Semilla primaria: 17.

Entradas codificadas: 3 numéricas + 51 indicadores one-hot (Course 17, Previous qualification 16, Daytime/evening attendance 2, Application mode 16 categorías observadas en entrenamiento) = 54; parámetros = 54 + 1 = **55**. En validación, 4 registros tienen alguna categoría no vista en entrenamiento; `handle_unknown='ignore'` les asigna ceros en esos indicadores.

Entorno: Linux x86_64, 4 CPU, sin GPU; Python 3.13.18; NumPy 2.4.6; pandas 2.2.3; scikit-learn 1.8.0; SciPy 1.18.1; matplotlib 3.10.8. Lista completa en `resultados/p1/reproduccion/entorno_pip_freeze.txt`.

## 4. Resultados en validación (evidencia de `resultados/p1/reproduccion/`)

| Semilla | AP | F1 | Sensibilidad | Precisión | Exactitud | VN | FP | FN | VP | Épocas | Parámetros | Tiempo (s) | ConvergenceWarning |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **17** | **0.5594** | 0.4543 | 0.3592 | 0.6182 | 0.7232 | 538 | 63 | 182 | 102 | 300 | 55 | 1.12 | Sí |
| 23 | 0.5594 | 0.4489 | 0.3556 | 0.6084 | 0.7198 | 536 | 65 | 183 | 101 | 300 | 55 | 1.10 | Sí |
| 41 | 0.5589 | 0.4513 | 0.3592 | 0.6071 | 0.7198 | 535 | 66 | 182 | 102 | 300 | 55 | 1.08 | Sí |
| 59 | 0.5595 | 0.4513 | 0.3592 | 0.6071 | 0.7198 | 535 | 66 | 182 | 102 | 300 | 55 | 1.11 | Sí |
| 71 | 0.5593 | 0.4529 | 0.3556 | 0.6235 | 0.7243 | 540 | 61 | 183 | 101 | 300 | 55 | 1.15 | Sí |
| **Media** | **0.5593** | 0.4518 | 0.3577 | 0.6129 | 0.7214 | | | | | | | | |
| **DE (ddof=1)** | 0.0002 | 0.0020 | 0.0019 | 0.0075 | 0.0022 | | | | | | | | |

Valores completos (sin redondeo) en `validacion.csv`. Los tiempos dependen del equipo.

**Consistencia interna verificada** (pruebas automatizadas):

* `predicciones_validacion.csv` tiene 885 filas, solo identificadores de validación, en el orden de predicción; las etiquetas coinciden con el dataset.
* Al recalcular las métricas de la semilla 17 desde `predicciones_validacion.csv` se obtienen exactamente (tolerancia 1e-12) los valores de `validacion.csv`; `prediction` equivale a `score >= 0.5` en las 885 filas.
* VN+FP+FN+VP = 885 y VP+FN = 284 en todas las semillas.
* La curva PR, la pérdida y la matriz de confusión se generan con las mismas puntuaciones y el mismo registro de la semilla 17 que `validacion.csv` y `resultados.tex`.

## 5. Comparación con las cifras de referencia del encargo

No se recibieron archivos originales (`resultados_P1.zip` no existe, según el equipo). La comparación es contra las cifras **declaradas** en el texto del encargo, redondeadas a 4 decimales; no se pudo verificar su origen.

| Indicador | Declarado | Reproducido (media, 4 dec.) | Reproducido (sin redondeo) | Diferencia |
|---|---|---|---|---|
| AP media | 0.5593 | 0.5593 | 0.559288 | dentro del redondeo (|Δ| < 5·10⁻⁵) |
| Exactitud media | 0.7214 | 0.7214 | 0.721356 | dentro del redondeo |
| Precisión media | 0.6129 | 0.6129 | 0.612872 | dentro del redondeo |
| Sensibilidad media | 0.3577 | 0.3577 | 0.357746 | dentro del redondeo |
| F1 medio | 0.4518 | 0.4518 | 0.451760 | dentro del redondeo |
| Prevalencia de validación | 0.320904 | 0.320904 | 284/885 | 0 |
| Semilla 17: VN / FP / FN / VP | 538 / 63 / 182 / 102 | 538 / 63 / 182 / 102 | — | 0 |
| Parámetros / épocas / advertencia | 55 / 300 / Sí (5 semillas) | 55 / 300 / Sí (5 semillas) | — | 0 |

**Tolerancia aplicada.** Para cifras declaradas con 4 decimales, la coincidencia se acepta si |Δ| ≤ 5·10⁻⁵ (medio dígito del último decimal). Para comparaciones entre ejecuciones de este repositorio (`src/baseline.py --solo-comparar`) se exige igualdad exacta de identificadores, predicciones y métricas; las puntuaciones coincidieron con diferencia 0.0.

**Particiones.** No hubo `particiones.csv` original. Las particiones se generaron con las dos llamadas a `train_test_split` del notebook (semilla 2026, estratificación por las tres etiquetas) y se congelaron. Toda ejecución posterior verifica fila por fila esa pertenencia y se detiene si no coincide (`--exigir-particiones`). La coincidencia exacta de la matriz de confusión de la semilla 17 con la declarada es compatible con que las particiones sean las mismas que usó el equipo, pero **no lo demuestra**.

## 6. Advertencias de convergencia

Las cinco semillas emitieron: «Stochastic Optimizer: Maximum iterations (300) reached and the optimization hasn't converged yet.» (texto en `bitacora.json`). En la semilla 17 la pérdida de entrenamiento baja de 0.6329 (época 1) a 0.5419 (época 300) y desde la época 150 (0.5431) solo desciende 0.0011 más (ver `perdida.png`); entre las épocas 280 y 300 oscila en un rango de 1.6·10⁻⁴, propio del entrenamiento por minilotes. El criterio `tol=1e-5` con 20 épocas sin mejora no se cumplió dentro del presupuesto fijado.

La advertencia no invalida por sí sola el resultado: indica que el optimizador no alcanzó el criterio de parada dentro de las 300 épocas fijadas por el protocolo, no que el modelo sea incorrecto. Limita su interpretación: la línea base es «neurona logística con 300 épocas de Adam», no necesariamente el óptimo del problema regularizado. Conforme al protocolo, **no** se aumentaron las épocas ni se cambiaron hiperparámetros; P2 debe usar el mismo presupuesto.

## 7. Verificaciones de integridad (pytest)

15 pruebas, 15 aprobadas (salida completa en `resultados/p1/reproduccion/pruebas_pytest.txt`), repetidas en un entorno virtual nuevo creado solo con `requirements.txt`:

| Verificación solicitada | Prueba |
|---|---|
| 4424 registros, esquema y etiquetas | `test_tamano_y_esquema` |
| Siete variables seleccionadas | `test_tamano_y_esquema`, `test_configuracion_del_protocolo` |
| Hash SHA-256 normalizado | `test_hash_sha256_normalizado` |
| 2654 / 885 / 885, sin duplicados entre particiones, exhaustivas | `test_particiones_tamanos_disjuntas_exhaustivas`, `test_estratificacion_por_tres_etiquetas` |
| Correspondencia exacta con las particiones congeladas; la discrepancia detiene el entrenamiento | `test_correspondencia_exacta_con_particiones_congeladas`, `test_discrepancia_de_particiones_detiene_el_entrenamiento` |
| Ausencia de fuga: ajuste solo con entrenamiento, predicción solo con validación, ninguna fila de prueba | `test_ajuste_solo_entrenamiento_y_prediccion_solo_validacion`, `test_preprocesamiento_ajustado_solo_con_entrenamiento`, `test_el_codigo_no_puntua_la_prueba_reservada` |
| Correspondencia entre predicciones y registros de validación | `test_predicciones_corresponden_a_validacion`, `test_ids_y_etiquetas_coinciden_con_el_dataset` |
| Umbral y consistencia de métricas | `test_umbral_y_recalculo_de_metricas`, `test_consistencia_de_validacion_csv` |
| Ejecución del notebook de inicio a fin | `test_notebook_se_ejecuta_de_inicio_a_fin` (con `DSC409_RUN_NOTEBOOK=1`) |

Alcance de estas pruebas: comprueban el flujo de datos del código de este repositorio. No demuestran ausencia de sesgos ni de fugas indirectas presentes en las propias variables (por ejemplo, información posterior a la matrícula codificada en una variable seleccionada), que no se evaluaron.

## 8. Pendientes que requieren decisión humana

1. Aprobación del protocolo y de las decisiones D01–D05 por el equipo y el docente (antes de la etiqueta `v1.0`).
2. Incorporación de estas cifras al PDF académico (responsabilidad del equipo).
3. Revisión de las fuentes bibliográficas (no verificadas en este encargo).
4. Confirmar que el `data.csv` aportado procede de UCI 697; su hash normalizado coincide con el registrado, pero no se pudo comparar con la descarga oficial desde este entorno.
