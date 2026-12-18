# Informe de reproducibilidad — P2 v2.1-rc1

Fecha: 2026-12-18. Alcance: 15 corridas de validación (Lineal, MLP16 y RBF16 × semillas 17, 23, 41, 59, 71). La prueba reservada no se usa.

## 1. Resumen

* **No hubo evidencia original de P2 que reproducir.** El equipo no conservaba el notebook v2.1, los scripts ni las exportaciones de Colab. El código y los resultados de este repositorio son una **reconstrucción generada con asistencia de IA el 2026-12-18** a partir del protocolo del manuscrito Act02 v2.1.
* La reconstrucción, ejecutada una sola vez con la configuración fija, coincide con **61 de 61 cifras** que el manuscrito declara en las Tablas V–VII (máx. |Δ| = 4.67e-05 al redondeo de 4 decimales; matrices de confusión exactas). Esa coincidencia es una comprobación posterior: no se ajustó ningún parámetro para obtenerla.
* La ejecución es determinista en CPU: una reproducción en un clon y entorno virtual nuevos, la ejecución del notebook y una reejecución con NumPy 2.3.5 dieron diferencia **0.0** en métricas, puntuaciones y pérdidas.
* Lo único que no coincide son los **tiempos de entrenamiento**, que dependen del equipo de cómputo.

## 2. Datos e integridad

| Elemento | Valor |
|---|---|
| Fuente | `data/data.csv`, copia de UCI 697 aportada por el equipo en P1 (SHA-256 del archivo `19d658aea6344d0416a5094be2af2c479d4a91750677c2203da87701289edbab`, separador `,`) |
| SHA-256 normalizado | `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` (coincide con el registrado) |
| Registros | 4424; Dropout 1421, Graduate 2209, Enrolled 794 |
| Particiones | entrenamiento 2654, validación 885 (284 positivos), prueba reservada 885; idénticas fila por fila a `resultados/p1/particiones_congeladas.csv` |
| Orden de entrenamiento | el de P1 (reconstruido con las dos llamadas a `train_test_split`, semilla 2026) |

El procedimiento de normalización y el comportamiento ante un hash distinto están en [`data/README.md`](../../data/README.md).

## 3. Ejecuciones

| Id | Descripción | Carpeta | NumPy | Tiempo total |
|---|---|---|---|---|
| R0 | Reconstrucción (evidencia versionada) | `resultados/p2/reconstruccion/` | 2.4.6 | 20.74 s |
| R1 | Reproducción en clon y entorno virtual nuevos | `resultados/p2/reproduccion/` | 2.4.6 | 20.37 s |
| R2 | Notebook `P2_Colab_v2.1.ipynb` ejecutado de inicio a fin | `notebooks/ejecutados/` (resultados en carpeta ignorada) | 2.4.6 | ≈ 21 s |
| R3 | Reejecución con la versión del notebook original de P1 | solo comparación: `resultados/p2/auditorias/comparacion_numpy_2.3.5.json` | 2.3.5 | 20.59 s |

Entorno común: Python 3.13.18, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.18.1, threadpoolctl 3.8.0, matplotlib 3.10.8, Linux x86_64, CPU con un hilo por ajuste. `pip freeze` completo en `resultados/p2/*/entorno_pip_freeze.txt`.

| Comparación con R0 | Métricas | Puntuaciones | Pérdidas | Predicciones distintas |
|---|---|---|---|---|
| R1 | 0.0 | 0.0 | 0.0 | 0 de 13 275 |
| R2 | 0.0 | 0.0 | 0.0 | 0 de 13 275 |
| R3 (NumPy 2.3.5) | 0.0 | 0.0 | 0.0 | 0 de 13 275 |

### Discrepancia NumPy 2.3.5 frente a 2.4.6

El notebook original de P1 fijaba NumPy 2.3.5; la bitácora de Colab del equipo (y el paquete recibido para P2) registran 2.4.6. **Resolución:** `requirements.txt` fija 2.4.6, la versión efectivamente usada en Colab. R3 muestra que, para este experimento, ambas versiones producen resultados idénticos, de modo que la discrepancia no afecta a ninguna cifra.

## 4. Resultados de la reconstrucción frente al manuscrito

Media ± DE muestral (ddof = 1) de cinco semillas en validación. «Manuscrito» son las cifras declaradas en la Tabla V; «Reconstrucción» es lo observado en R0.

| Métrica | Lineal manuscrito | Lineal reconstrucción | MLP16 manuscrito | MLP16 reconstrucción | RBF16 manuscrito | RBF16 reconstrucción |
|---|---|---|---|---|---|---|
| AP | 0.5593 ± 0.0002 | 0.5593 ± 0.0002 | 0.5285 ± 0.0078 | 0.5285 ± 0.0078 | 0.4379 ± 0.0089 | 0.4379 ± 0.0089 |
| F1 | 0.4518 ± 0.0020 | 0.4518 ± 0.0020 | 0.4437 ± 0.0186 | 0.4437 ± 0.0186 | 0.2469 ± 0.0204 | 0.2469 ± 0.0204 |
| Sensibilidad | 0.3577 ± 0.0019 | 0.3577 ± 0.0019 | 0.3613 ± 0.0236 | 0.3613 ± 0.0236 | 0.1620 ± 0.0165 | 0.1620 ± 0.0165 |
| Precisión | 0.6129 ± 0.0075 | 0.6129 ± 0.0075 | 0.5763 ± 0.0184 | 0.5763 ± 0.0184 | 0.5212 ± 0.0185 | 0.5212 ± 0.0185 |
| Exactitud | 0.7214 ± 0.0022 | 0.7214 ± 0.0022 | 0.7096 ± 0.0068 | 0.7096 ± 0.0068 | 0.6834 ± 0.0039 | 0.6834 ± 0.0039 |
| **Tiempo (s)** | **2.81 ± 0.81** | **1.11 ± 0.02** | **5.08 ± 0.65** | **1.81 ± 0.04** | **3.39 ± 0.92** | **1.23 ± 0.05** |
| Pérdida final de entrenamiento | 0.5420 | 0.5420 ± 0.0001 | 0.4845 | 0.4845 ± 0.0034 | — | 0.5894 ± 0.0017 |

Además coinciden: la AP de cada semilla y las diferencias Δ frente al control (Tabla VI; Δ medio MLP − Lineal = −0.0308 y RBF − Lineal = −0.1214), las matrices de confusión de la semilla 17 (Tabla VII), el rango de σ de RBF16 (2.3822–2.4847) y el número de parámetros (55, 897 y 17 + 864 coordenadas de centros). Detalle cifra por cifra: `resultados/p2/auditorias/reconstruccion/comparacion_manuscrito.csv`.

**Diferencias.** Solo los tiempos: la reconstrucción tarda alrededor de un tercio de lo que declara el manuscrito para Colab. Es esperable por el distinto procesador y la carga del entorno; los tiempos no se usan para ninguna conclusión y la figura `tiempos_entrenamiento.png` lo advierte.

**Cómo leer esta coincidencia.** Indica que la configuración descrita en el manuscrito es suficiente para obtener exactamente sus resultados con estas versiones de bibliotecas. No sustituye a la evidencia original de Colab que el equipo no conservó, y no prueba que la ejecución de Colab se hiciera así; solo que es compatible con ello.

## 5. Auditoría de las 15 corridas

`src/auditar_evidencia.py` revisa la evidencia sin reentrenar ni deserializar modelos. Resultado para R0 y R1: **27/27 pruebas aprobadas**.

| Grupo | Comprobaciones |
|---|---|
| Archivos | presentes; sin `.joblib`/`.pkl` |
| Datos | hash registrado y recalculado coinciden; ejecución no provisional; 4424 registros y etiquetas |
| Particiones | tamaños 2654/885/885; idénticas a P1; reconstruibles desde los datos |
| Predicciones | 15 corridas; 13 275 predicciones; ninguna de la prueba reservada ni del entrenamiento; cubren las 885 filas de validación; mismo orden en las 15; etiquetas coherentes con el CSV; umbral 0.5 coherente; puntuaciones en [0, 1] |
| Métricas | AP, F1, sensibilidad, precisión y exactitud recalculadas desde las predicciones (tolerancia 1e-12); matrices de confusión consistentes |
| Pérdida | 4 500 registros (15 × 300); coherentes con las épocas; finitas y positivas; última pérdida igual a la registrada |
| Convergencia | aviso registrado en las 15 corridas |
| Arquitectura | parámetros 55 / 897 / 17 y 864 coordenadas de centros |
| Continuidad con P1 | las puntuaciones Lineal coinciden con `resultados/p1/reproduccion/` |

## 6. Pruebas automáticas

`DSC409_RUN_NOTEBOOK=1 python -m pytest -v tests` → **26 aprobadas** (15 de P1, 11 de P2), incluidas la ejecución completa del notebook de P1 y la del de P2. Salida: `resultados/p2/auditorias/pruebas_pytest.txt`. La línea base de P1 sigue produciendo exactamente `resultados/p1/reproduccion/validacion.csv`.

## 7. Limitaciones de este informe

1. No se pudo comparar con la ejecución original de Colab porque no existe.
2. El CSV no se comparó con una descarga nueva de UCI (la descarga directa estaba bloqueada en el entorno de ejecución de P1); coincide con el hash normalizado registrado.
3. La reproducibilidad exacta se comprobó en Linux x86_64. En otros procesadores o en Colab pueden aparecer diferencias numéricas mínimas en las últimas cifras decimales.
