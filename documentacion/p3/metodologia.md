# Metodología — P3 v3.0.0

Este documento describe cómo se hizo la validación final. Los valores exactos están en `protocolo_congelado.md` y `config/p3_config.yaml`.

## 1. Diseño

Investigación aplicada, cuantitativa, experimental computacional y comparativa. Variable independiente: arquitectura (Lineal, MLP16, RBF16). Variable dependiente principal: AP de la clase abandono en la prueba reservada. Controles: mismas filas, variables, preprocesamiento, particiones, orden de entrenamiento, optimizador, regularización, lote, tasa de aprendizaje, épocas y semillas.

## 2. Secuencia

| Paso | Qué se hizo | Evidencia |
|---|---|---|
| 1 | Auditoría de la rama `p2` sin acceder a la prueba | `auditoria_inicial.md` |
| 2 | Reproducción de las 15 corridas de validación de P2 en el entorno de P3: diferencia 0.0 | `bitacora_experimental.md` |
| 3 | Ensayo del flujo completo usando la validación en lugar de la prueba (`--ensayo`), solo para depurar | `resultados/p3/ensayo/` (no versionada) |
| 4 | Commit de congelamiento `ca134eb` (configuración, protocolo, código) | historial Git de `p3` |
| 5 | Evaluación única con `--oficial`: exige configuración y código confirmados sin cambios | `resultados/p3/bitacora.json` |
| 6 | Commit de resultados `7ee9254` | historial Git |
| 7 | Reproducción en clon y entorno virtual nuevos | `resultados/p3/reproduccion_limpia/` |
| 8 | Notebook ejecutado de inicio a fin | `notebooks/ejecutados/P3_validacion_final_v3.0_ejecutado.ipynb` |

## 3. Entrenamiento y evaluación

Para cada arquitectura y semilla (17, 23, 41, 59, 71):

1. Se ajusta el `Pipeline` (preprocesamiento + modelo) **solo con las 2654 filas de entrenamiento**, en el orden de P1, con un hilo de CPU. Son los mismos modelos de P2: sus puntuaciones de validación coinciden con `resultados/p2/reconstruccion/` (diferencia máxima 1.1e-16).
2. Se puntúan entrenamiento, validación y prueba. Las puntuaciones de entrenamiento y validación solo sirven para estudiar sobreajuste y la diferencia entre particiones.
3. En la prueba se calculan AP, AUC-ROC, exactitud, precisión, sensibilidad, F1 y la matriz de confusión con umbral 0.5. Se miden el tiempo de ajuste y el de inferencia.

No se reentrenó con entrenamiento + validación. Así se evalúan exactamente los modelos que P2 describió y no aparece una decisión nueva después de P2.

## 4. Contraste de la hipótesis

* Semilla 17, Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> sobre las mismas 885 filas.
* Bootstrap pareado: en cada uno de los 2000 remuestreos (generador `numpy.random.default_rng(2027)`) se remuestrean con reemplazo, por separado, los 284 positivos y los 601 negativos; ambos modelos se evalúan sobre el mismo remuestreo.
* IC percentil 2.5–97.5. La regla de decisión y la clasificación respaldada/refutada/inconclusa se fijaron antes de abrir la prueba.
* RBF16 − Lineal y RBF16 − MLP16 se calculan igual y se informan como exploratorios, sin corrección por comparaciones múltiples porque no deciden la hipótesis.
* Las cinco semillas se resumen con media y DE muestral, sin contraste adicional.

## 5. Robustez

Descriptiva y separada: ruido gaussiano en las tres variables numéricas (0.05 a 0.50 DE de entrenamiento, 10 repeticiones), perturbación categórica (5 %, 10 %, 20 %, 10 repeticiones), entrenamiento con 50 % y 75 % de los datos, máximo de 600 épocas y umbrales 0.3, 0.4 y 0.5. Se informa en validación y en prueba. Nada de esto modifica el modelo evaluado ni la conclusión principal.

## 6. Análisis de errores

Para la semilla 17 se registran los 10 falsos negativos con menor puntuación y los 10 falsos positivos con mayor puntuación de cada modelo, con sus siete variables y la clase original (Dropout, Graduate o Enrolled). También se cuenta cuántos registros fallan los tres modelos a la vez.

## 7. Herramientas

Python 3.13.18, scikit-learn 1.8.0 (`MLPClassifier`, `KMeans`, métricas), NumPy 2.4.6, pandas 2.2.3, SciPy 1.18.1, matplotlib 3.10.8, threadpoolctl 3.8.0 y PyYAML 6.0.5, en Linux x86_64 sin GPU.
