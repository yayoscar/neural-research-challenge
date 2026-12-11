# Protocolo P1 v1.0 (candidato) — Sistema inteligente para la detección temprana del riesgo de deserción escolar mediante redes neuronales

> **Estado: pendiente de aprobación del equipo y del docente.** Este archivo transcribe en Markdown el protocolo científico entregado por el Equipo 007 en el PDF `Act01_RedesNeuronales (1).pdf` (SHA-256 `bb3807700b96fe823e12af6affe192560f586c42adfb569f2200476799b2fd5a`). No modifica ninguna decisión científica. El PDF académico es la versión de referencia; su revisión y actualización corresponden al equipo. Las diferencias entre este protocolo y la implementación se registran en `bitacora_tecnica.md`.

*Comparación controlada de una neurona logística y una red multicapa con datos de matrícula.*

Doctorado en Sistemas Computacionales, Universidad del Sur · Seminario de Redes Neuronales – DSC409 · Equipo 007 · P1. Protocolo y línea base experimental · Dr. Alejandro Concha.

Palabras clave: redes neuronales artificiales, deserción escolar, detección temprana, neurona logística, perceptrón multicapa, precisión promedio.

## Resumen

El propósito del estudio es evaluar una limitación concreta de las redes neuronales: si la representación no lineal de una capa oculta aporta una ventaja predictiva respecto de una neurona sin capas ocultas cuando la información disponible es limitada. Se realizará una investigación aplicada, cuantitativa, experimental computacional y comparativa sobre registros públicos de educación superior de Portugal. La predicción se sitúa en el momento de matrícula; la etiqueta corresponde al estado al final de la duración ordinaria del programa. El protocolo delimita una comparación replicable de capacidad lineal y no lineal.

## I. Problema y alcance

La deserción escolar es un fenómeno multifactorial que afecta la trayectoria educativa y la capacidad de las instituciones para organizar acciones de acompañamiento. Los registros de matrícula pueden aportar información para identificar estudiantes que requieren apoyo antes de contar con calificaciones del primer semestre. Una alerta predictiva no equivale a conocer las causas del abandono ni garantiza que una intervención lo evite.

* **Contexto y delimitación.** Investigación aplicada, cuantitativa, experimental computacional y comparativa sobre registros públicos de educación superior de Portugal. No se utilizarán variables de rendimiento del primer o segundo semestre, datos de asistencia (no disponibles) ni información de estudiantes propios. El estudio no estima el momento exacto del abandono ni generaliza directamente a instituciones mexicanas o a educación media superior. El alcance es retrospectivo: no contempla una intervención real ni demuestra causalidad.
* **Vinculación institucional.** La línea «Sistemas inteligentes para crear organizaciones inteligentes» se concreta en el uso de información de matrícula para priorizar la revisión de casos por tutores. El artefacto futuro mostrará estimaciones y explicará sus límites, sin decidir admisión, sanciones, becas ni exclusiones.
* **Contribución esperada.** Una comparación reproducible de dos arquitecturas bajo idénticas entradas, particiones, pérdida y presupuesto de entrenamiento, con una métrica orientada al abandono y un criterio de contraste fijado antes de observar la prueba final. Un resultado nulo también es informativo.
* **Entregable de P1.** Protocolo, matriz bibliográfica, código de la línea base, configuración fija y resultados de validación al ejecutar el notebook. P2 conservará las particiones y entrenará la arquitectura multicapa. P3 realizará el contraste final y la defensa del artefacto reproducible.

## II. Estado del arte y brecha

* **Fundamento conexionista.** Perceptrón de Rosenblatt [1]; retropropagación [2]; aproximación universal [3], que no garantiza generalización con muestras finitas ni superioridad empírica de un modelo específico.
* **Evidencia educativa.** Martins et al. [4]; Realinho et al. [5] (datos de matrícula y de los dos primeros semestres, desequilibrio de categorías); Carballo-Mendívil et al. [6] (predicción desde la matrícula en México, con árboles potenciados y otra población: sus métricas no se comparan directamente); Quimiz-Moreira et al. [7]; Duro et al. [8]; Saito y Rehmsmeier [9] (precisión–sensibilidad ante desequilibrio).
* **Estrategia de revisión.** Nueve trabajos y un conjunto de datos con DOI [10]; búsqueda dirigida en inglés. No constituye una revisión sistemática exhaustiva; el equipo deberá revisar los textos y confirmar la síntesis.
* **Brecha operacional.** No se afirma que la predicción temprana con redes neuronales sea inédita. La oportunidad es comprobar, en UCI 697 y con entradas exclusivamente académicas de matrícula, cuánto aporta una capa oculta cuando se controla el procedimiento de aprendizaje y se prioriza la detección de abandono.

## III. Pregunta, hipótesis y objetivos

**Pregunta científica.** ¿En qué medida una red neuronal feedforward con una capa oculta de 16 neuronas supera a una neurona logística sin capas ocultas en precisión promedio (AP) para identificar abandono en educación superior a partir de siete variables académicas disponibles al matricularse?

**Hipótesis.** Sea Δ = AP<sub>MLP</sub> − AP<sub>lineal</sub> en la población representada por la prueba reservada. H0: Δ ≤ 0 frente a H1: Δ > 0. No se presupone una mejora. Diferencia de interés práctico: Δ ≥ 0.02. En P3 se considerará evidencia favorable si el límite inferior del intervalo bootstrap pareado del 95 % es mayor que cero y la diferencia observada alcanza 0.02; en otro caso no se afirmará superioridad práctica demostrada. No rechazar H0 no prueba equivalencia.

**Objetivo general.** Evaluar si una arquitectura neuronal no lineal aporta una mejora predictiva relevante respecto de una neurona logística en la detección temprana del abandono universitario, mediante un protocolo reproducible.

**Objetivos específicos.** (1) Documentar y preparar los datos públicos con corte de matrícula. (2) Implementar y medir la línea base en validación. (3) Entrenar la MLP en P2 bajo los mismos controles. (4) Contrastar ambos modelos en P3 con una prueba reservada y documentar sus límites y utilidad.

### Cuadro I. Operacionalización de variables y controles

| Elemento | Operacionalización |
|---|---|
| Variable independiente | Arquitectura: cero capas ocultas vs. una capa de 16 neuronas con activación tanh |
| Variable dependiente | AP de la clase abandono (principal); F1, sensibilidad, precisión, exactitud, matriz de confusión (secundarias) |
| Controles | Mismas filas, variables, preprocesamiento, semillas, Adam, regularización, tamaño de lote, tasa de aprendizaje y máximo de épocas |
| Criterio de contraste | Diferencia de AP, intervalo bootstrap pareado al 95 % y umbral práctico de 0.02, establecidos antes de P3 |
| Unidad de análisis | Registro individual anónimo de estudiante en UCI 697 |

### Cuadro II. Variables de entrada y tratamiento

| Variables | Tratamiento |
|---|---|
| Numéricas (3) | `Application order`, `Previous qualification (grade)`, `Admission grade`: estandarización |
| Categóricas (4) | `Course`, `Previous qualification`, `Daytime/evening attendance`, `Application mode`: codificación one-hot. La variable de turno no mide asistencia |
| Excluidas | Rendimiento de ambos semestres, variables demográficas y socioeconómicas, y demás atributos no seleccionados. No se garantiza ausencia de sesgos indirectos |

**Métrica principal.** AP = Σ<sub>k</sub> (R<sub>k</sub> − R<sub>k−1</sub>) P<sub>k</sub>, con `average_precision_score` (no el área trapezoidal PR), calculada sobre puntuaciones continuas. F1, sensibilidad y precisión con umbral fijo 0.5, que no se ajustará con la prueba final. Los puntajes no se interpretarán como riesgos calibrados sin validación adicional.

## IV. Protocolo experimental

* **Datos.** UCI 697 [5], [10], licencia CC BY 4.0, 4424 registros y 36 predictores, con tres categorías: Dropout (1421), Graduate (2209) y Enrolled (794). y = 1 para Dropout; y = 0 para Graduate o Enrolled (no implica necesariamente graduación futura). Se conservan todas las filas y se reporta la prevalencia. Los autores describen registros de 2008/09 a 2018/19. Se documentará el hash SHA-256 del CSV normalizado y el identificador posicional de cada fila.
* **Particiones y prevención de fuga.** División aleatoria estratificada por la etiqueta original de tres clases, semilla 2026: 60 % entrenamiento (2654), 20 % validación (885) y 20 % prueba reservada (885). Escalado y codificador ajustados solo con entrenamiento mediante `Pipeline`. Se guardan los índices, se verifica que no se superpongan y se excluye `Target` de las entradas. No se calcula desempeño en prueba en P1 ni P2. Si se detectan anomalías, se documentan y el protocolo se modifica formalmente antes de P3. La ausencia de identificadores longitudinales limita el control de dependencias y no permite una validación temporal estricta.
* **Diseño y repetición.** Entropía cruzada binaria, Adam, tasa 0.001, L2 α = 0.001, lote 64, máximo 300 épocas, tolerancia 10⁻⁵, 20 épocas sin mejora y sin parada temprana basada en validación. Cinco semillas (17, 23, 41, 59, 71) para medir estabilidad en validación (media y desviación estándar de AP). Semilla 17 fijada para la comparación primaria final. En P3: 2000 remuestreos pareados estratificados por etiqueta, semilla 2027, intervalo percentil 2.5–97.5. Se registran parámetros, épocas, advertencias y tiempo de ajuste. CPU ordinaria, sin GPU ni búsqueda masiva de hiperparámetros. Sin sobremuestreo.

## V. Línea base experimental

RNA feedforward sin capa oculta (neurona logística), `MLPClassifier(hidden_layer_sizes=())`. No es el perceptrón clásico de activación escalón: salida sigmoide y mismo optimizador que la MLP para aislar el efecto de la arquitectura. Para d entradas codificadas, p(y = 1 | x) = σ(wᵀx + b), con d + 1 parámetros. P2 añade h = tanh(Wx + b<sub>h</sub>), p = σ(vᵀh + b<sub>o</sub>), con 16d + 33 parámetros. Pérdida común: entropía cruzada binaria con regularización L2. Frontera del modelo lineal a umbral 0.5: wᵀx + b = 0.

**Resultados preliminares de validación.** En el PDF esta sección figura como «Pendiente de ejecución con datos UCI». Los resultados generados por este repositorio están en `resultados/p1/reproduccion/` y en `informe_reproducibilidad.md`; su incorporación al PDF corresponde al equipo. La hipótesis se contrastará únicamente en P3.

## VI. Conclusiones (del protocolo)

Principales riesgos: sesgo de selección, insuficiencia de información temprana, falta de validación externa y errores de alerta. La herramienta tendrá supervisión humana y no se usará para decisiones adversas. Se requiere aprobar el protocolo, congelar las particiones y ejecutar la línea base antes de la entrega.

## Bitácora de decisiones (Apéndice B del PDF)

| Id | Decisión | Estado |
|---|---|---|
| D01 | Corte de matrícula y siete variables | Propuesta, pendiente de aprobación |
| D02 | Objetivo binario con la clase Enrolled incluida en «no abandono observado» | Propuesta, pendiente de aprobación |
| D03 | Arquitecturas de 0 y 16 neuronas ocultas, mismo entrenamiento | Propuesta, pendiente de aprobación |
| D04 | AP primaria, semilla 17 para el contraste final y cinco semillas para estabilidad | Propuesta, pendiente de aprobación |
| D05 | Partición estratificada 60/20/20 | Propuesta, pendiente de aprobación |

Después de congelar v1.0, anotar fecha, motivo, autor, modificación e impacto de cada cambio; no consultar la prueba para elegir cambios.

## Referencias (transcritas del PDF; no verificadas por este encargo)

1. F. Rosenblatt, «The perceptron: A probabilistic model for information storage and organization in the brain», *Psychological Review*, 65(6), 386–408, 1958. doi:10.1037/h0042519.
2. D. E. Rumelhart, G. E. Hinton y R. J. Williams, «Learning representations by back-propagating errors», *Nature*, 323, 533–536, 1986. doi:10.1038/323533a0.
3. K. Hornik, M. Stinchcombe y H. White, «Multilayer feedforward networks are universal approximators», *Neural Networks*, 2(5), 359–366, 1989. doi:10.1016/0893-6080(89)90020-8.
4. M. V. Martins, D. Tolledo, J. Machado, L. M. T. Baptista y V. Realinho, «Early prediction of student's performance in higher education: A case study», en *WorldCIST 2021*, pp. 166–175, 2021. doi:10.1007/978-3-030-72657-7_16.
5. V. Realinho, J. Machado, L. Baptista y M. V. Martins, «Predicting student dropout and academic success», *Data*, 7(11), 146, 2022. doi:10.3390/data7110146.
6. B. Carballo-Mendívil, A. Arellano-González, N. J. Ríos-Vázquez y M. P. Lizardi-Duarte, «Predicting student dropout from day one: XGBoost-based early warning system using pre-enrollment data», *Applied Sciences*, 15(16), 9202, 2025. doi:10.3390/app15169202.
7. M. Quimiz-Moreira, R. Delgadillo, J. Parraga-Alava, N. Maculan y D. Mauricio, «Factors, prediction, explainability, and simulating university dropout through machine learning: A systematic review, 2012–2024», *Computation*, 13(8), 198, 2025. doi:10.3390/computation13080198.
8. B. Duro, A. Gomes, F. B. Correia, A. R. Borges y J. Bernardino, «Machine learning and deep learning for dropout prediction in higher education: A review», *Computers*, 15(3), 164, 2026. doi:10.3390/computers15030164.
9. T. Saito y M. Rehmsmeier, «The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets», *PLOS ONE*, 10(3), e0118432, 2015. doi:10.1371/journal.pone.0118432.
10. V. Realinho, J. Machado, L. Baptista y M. V. Martins, *Predict Students' Dropout and Academic Success* [conjunto de datos], UCI Machine Learning Repository, 2021. doi:10.24432/C5MC89. CC BY 4.0.

La matriz bibliográfica completa (Apéndice A) está en el PDF del protocolo.
