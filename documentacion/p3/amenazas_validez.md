# Amenazas a la validez — P3 v3.0.0

## Validez interna

| Amenaza | Situación | Mitigación |
|---|---|---|
| Origen del código de P2 | Reconstruido con IA el 2026-12-18; no es el código original de Colab, que no se conservó | Reproduce las 61 cifras del manuscrito; código abierto y pruebas automáticas. Falta la revisión humana del equipo |
| Código de P3 generado con IA | Escrito con asistencia de IA el 2026-12-19 | Pruebas automáticas, recálculo de métricas y contraste desde las predicciones, reproducción limpia. Falta la revisión humana |
| Protocolo sin aprobación registrada | P1 v1.0, la extensión RBF y P2 no tienen aprobación del equipo ni del docente documentada | Configuración congelada en Git antes de la prueba (`ca134eb`); si el protocolo cambiara, la prueba ya no sería independiente para la nueva versión |
| Fuga de información | La prueba podría haberse usado antes | Auditoría: ninguna predicción previa sobre la prueba; escalador ajustado solo con entrenamiento; comprobación automática |
| Selección de modelo con la prueba | Riesgo de elegir el modelo ganador | El modelo propuesto (MLP16) estaba fijado desde P1 y no se cambió |
| Convergencia | Las 15 corridas llegan a 300 épocas con aviso | Presupuesto fijado; el análisis con 600 épocas muestra que Lineal no cambia y MLP16 empeora |
| Una sola semilla en el contraste | El contraste primario usa la semilla 17 | Las cinco semillas dan la misma dirección |
| Determinismo | Resultados idénticos en este entorno | En otros procesadores o versiones pueden variar las últimas cifras |

## Validez de constructo

| Amenaza | Situación |
|---|---|
| Etiqueta binaria | Enrolled cuenta como «no abandono observado»; no implica graduación |
| Umbral 0.5 | No se optimizó; la sensibilidad es baja. F1, precisión y sensibilidad dependen de él; AP no |
| AP como métrica | Resume la curva PR y no equivale a utilidad para tutoría |
| Puntuaciones | No están calibradas; no son probabilidades de riesgo |

## Validez de conclusión estadística

| Amenaza | Situación |
|---|---|
| Tamaño de la prueba | 885 registros dan un IC de ±0.03 para Δ; no hay potencia para detectar diferencias pequeñas |
| Resultado inconcluso | No rechazar H0 no prueba equivalencia |
| Comparaciones múltiples | Solo hay un contraste confirmatorio; los de RBF16 son exploratorios y no se corrigen |
| Bootstrap | Supone que la prueba representa a la población de interés y que los registros son independientes; no hay identificadores longitudinales para comprobarlo |

## Validez externa

| Amenaza | Situación |
|---|---|
| Una institución de Portugal, 2008/09–2018/19 | No se generaliza a México ni a educación media superior |
| Sin validación temporal | La partición es aleatoria, no por cohorte |
| Sin evaluación de equidad | No se analizaron grupos; las variables excluidas no garantizan ausencia de sesgos indirectos |
| Sin intervención | No se evalúa el efecto de tutorías ni de alertas |

## Integridad del proceso

| Amenaza | Situación |
|---|---|
| Reproducción independiente | Solo hay reproducciones automáticas hechas por el mismo asistente de IA. La reproducción por un integrante distinto del autor principal **no se ha realizado** |
| Manuscrito Act02 | Atribuye los resultados de P2 a Colab; los archivos de esa ejecución no existen |
| Etiquetas de versión | `v1.0-rc1` y `v2.1-rc1` no están publicadas en GitHub |
