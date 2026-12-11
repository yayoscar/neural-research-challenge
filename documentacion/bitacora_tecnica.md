# Bitácora técnica — DSC409 P1

Registro de la consolidación del repositorio de la actividad P1. Cada entrada indica fecha (UTC), acción, motivo e impacto. Ninguna entrada modifica decisiones científicas del protocolo (variables, objetivo, particiones, arquitectura, hiperparámetros, semillas, umbral ni métricas).

## 1. Insumos recibidos (2026-12-11)

| Insumo | SHA-256 | Estado |
|---|---|---|
| `Act01_RedesNeuronales (1).pdf` (protocolo, 7 páginas) | `bb3807700b96fe823e12af6affe192560f586c42adfb569f2200476799b2fd5a` | Leído completo; transcrito en `protocolo_v1.0.md`. No se publica el PDF. |
| `P1_linea_base.ipynb` (notebook original, 5 celdas) | `357b19832133b1cdef427a6bd95e063a850266c820d393d0e3439e62e92899c7` | Auditado celda por celda; copia íntegra en `notebooks/original/P1_linea_base_original.ipynb`. |
| `resultados_P1.zip` | — | **No existe.** El equipo indicó que no hay evidencias previas y que los resultados debían generarse en este encargo. |

Consecuencia: no hay archivos originales del equipo (`validacion.csv`, `particiones.csv`, etc.) contra los cuales verificar. La carpeta `resultados/p1/originales/` contiene solo una nota. Las cifras de referencia que aparecen en el encargo (AP media ≈ 0.5593, etc.) se tratan como **cifras declaradas, no verificadas**, y se comparan como tales en `informe_reproducibilidad.md`.

## 2. Auditoría del notebook original

| # | Celda | Hallazgo | Tipo | Acción |
|---|---|---|---|---|
| A1 | 1 | `%pip install` fija NumPy 2.3.5, pero la bitácora de ejecución citada en el encargo registra NumPy 2.4.6. En Colab, instalar dentro de una sesión ya iniciada puede no surtir efecto hasta reiniciar, lo que explicaría la diferencia. | Entorno | `requirements.txt` único; el notebook nuevo instala solo en Colab y verifica las versiones efectivas. |
| A2 | 2 (`load_data`) | La rama URL usa `pd.read_csv(URL)` con separador por defecto `,`; la rama local usa `sep=None`. Con datos sintéticos de prueba se comprobó que `sep=None` (motor Python) puede elegir el tabulador si un encabezado termina en `\t`. El separador real del CSV de UCI no pudo comprobarse aquí (ver §4). | Técnico | Lector único que prueba `;` y `,` y conserva el que produce `Target`, con `float_precision='round_trip'` (misma conversión numérica que el motor Python del original). No altera los datos. |
| A3 | 2 (`run`) | `particiones.csv` se guarda ordenado por `row_id`; no conserva el orden de entrenamiento que recibe Adam. | Reproducibilidad | `make_splits` reconstruye el orden con las dos llamadas originales; el entrenamiento usa ese orden, no el del CSV. |
| A4 | 2 (`run`) | Los resultados se escriben siempre en `resultados/`, lo que sobrescribe ejecuciones previas. | Trazabilidad | Salida por defecto `resultados/p1/nueva_ejecucion/` (ignorada por Git); la evidencia versionada `resultados/p1/reproduccion/` está protegida contra sobrescritura. |
| A5 | 2 | `activation='tanh'` no tiene efecto sin capa oculta (la salida binaria es logística). Coincide con lo declarado en el encargo. | Documentación | Se conserva el parámetro tal cual. |
| A6 | 2 | Solo se registraba si hubo `ConvergenceWarning`, no su texto. | Trazabilidad | `bitacora.json` guarda el texto de cada advertencia por semilla. |
| A7 | 2 | `resultados.tex` se omite en modo `smoke`. | Comportamiento | Se conserva. |
| A8 | 2 | La desviación estándar usa `ddof=1` (muestral). | Convención | Se declara en `bitacora.json` (`std_convention`). |
| A9 | 3–4 | Dependencia de `IPython.display` y `google.colab` solo en el notebook. | Portabilidad | `src/baseline.py` usa backend `Agg` y no requiere Jupyter. |
| A10 | 2 | Preprocesamiento dentro de `Pipeline`, ajustado con `X.iloc[tr]`; predicción solo con `X.iloc[va]`; la prueba reservada solo genera identificadores. | Fuga | Correcto. Confirmado por inspección y por la prueba de flujo `test_ajuste_solo_entrenamiento_y_prediccion_solo_validacion`. |
| A11 | — | Importaciones sin uso: ninguna relevante; `sys` no se usaba. | Limpieza | Sin impacto. |

## 3. Contradicciones o diferencias entre insumos

1. El PDF (sección V) indica «Pendiente de ejecución con datos UCI. La descarga fue inaccesible en el entorno de preparación», mientras que el encargo menciona resultados originales con cifras concretas. Al no existir el zip, no hay evidencia de esa ejecución.
2. Versiones: notebook (NumPy 2.3.5) frente a bitácora citada (NumPy 2.4.6, Python 3.13.18, sin versión de matplotlib). Ambas combinaciones se instalaron y se importaron sin errores en Python 3.13.18 (ver §4). Se adoptó la combinación de la bitácora para `requirements.txt`.
3. El Apéndice B del PDF cita la URL de datos truncada (`…/dataset/697/predict`); se usa la URL oficial completa.
4. El PDF declara 2008/09–2018/19 como periodo de los registros; no se verificó en este encargo.

## 4. Entorno de consolidación

| Elemento | Valor |
|---|---|
| Plataforma | Linux x86_64 (contenedor en la nube, 4 CPU, sin GPU) |
| Python | 3.13.18 |
| Entorno A (notebook) | NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, matplotlib 3.10.8, SciPy 1.18.1: instalación correcta |
| Entorno B (bitácora, adoptado) | NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, matplotlib 3.10.8, SciPy 1.18.1, joblib 1.6.0, threadpoolctl 3.8.0, Jupyter 1.1.1, nbclient 0.11.0, pytest 9.2.0: instalación correcta |
| Descarga UCI | Bloqueada por la red del entorno de consolidación (HTTP 403 del proxy hacia `archive.ics.uci.edu`). No se usaron espejos ni fuentes alternativas; el equipo aportó el CSV. |

## 5. Ejecuciones (2026-12-11)

| # | Acción | Resultado |
|---|---|---|
| E1 | Prueba técnica del script y del notebook con datos sintéticos (fuera del repositorio, sin valor como evidencia), mientras no había acceso al CSV | Código ejecutable de inicio a fin; detectado el problema del separador (A2) |
| E2 | El equipo aportó `data.csv` (copia de UCI 697) | 4424 × 37; hash normalizado coincide con el registrado |
| E3 | `python src/baseline.py --data data/data.csv --out resultados/p1/reproduccion` | Evidencia versionada: 5 semillas, AP media 0.5593 |
| E4 | Congelación de particiones: `resultados/p1/particiones_congeladas.csv` (copia de `reproduccion/particiones.csv`) | Referencia para toda ejecución posterior |
| E5 | Segunda ejecución con `--exigir-particiones` (NumPy 2.4.6) | Pertenencia idéntica en 4424 filas; puntuaciones idénticas (Δ = 0.0) |
| E6 | Ejecución con NumPy 2.3.5 (versión del notebook original) | Puntuaciones idénticas (Δ = 0.0) |
| E7 | `pytest` con `DSC409_RUN_NOTEBOOK=1` | 15/15 aprobadas |
| E8 | Entorno virtual nuevo solo con `requirements.txt`: script, comparación y `pytest` | Sin errores; 15/15; resultados idénticos |

No se modificaron épocas, hiperparámetros, umbral, variables ni particiones. Ninguna ejecución ajustó, predijo ni puntuó la prueba reservada.

Resultados, comparación con las cifras declaradas y análisis de convergencia: `informe_reproducibilidad.md`.

## 6. Uso de IA generativa en la consolidación

La auditoría, la refactorización mínima (`src/baseline.py`), el notebook adaptado, las pruebas y esta documentación fueron elaborados con asistencia de Claude (Anthropic), un asistente de IA generativa, a partir de los insumos del equipo. Las cifras provienen exclusivamente de ejecuciones reales registradas en `resultados/p1/reproduccion/`. El equipo conserva la autoría y la responsabilidad de revisar y aprobar el contenido.
