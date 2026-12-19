# Guía para la defensa científica — P3 v3.0.0

## 1. Problema de investigación

Identificar a estudiantes con riesgo de abandono al momento de la matrícula, antes de tener calificaciones, para priorizar tutoría. La pregunta no es si las redes neuronales predicen el abandono, sino si una capa oculta aporta algo frente a una neurona logística cuando la información es limitada.

## 2. Hipótesis

Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub>. H0: Δ ≤ 0; H1: Δ > 0. Favorable si Δ ≥ 0.02 y el límite inferior del IC bootstrap pareado del 95 % es > 0. Fijado en P1, antes de cualquier resultado.

## 3. Justificación de los modelos

* **Lineal:** el control más simple con la misma pérdida y el mismo optimizador; aísla el efecto de la arquitectura.
* **MLP16:** la arquitectura no lineal más pequeña con capacidad real; 16 neuronas con tanh.
* **RBF16:** mecanismo distinto (prototipos locales), exploratorio, para los temas 5.3–5.4 del seminario.
* **Sin RNN:** cada registro es una fila estática; inventar una secuencia sería arbitrario.

## 4. Metodología

UCI 697 (4424 registros, CC BY 4.0); siete variables de matrícula; partición estratificada 60/20/20 (semilla 2026) congelada en P1; mismo entrenamiento para todos; cinco semillas; prueba reservada usada una sola vez en P3 tras un commit de congelamiento.

## 5. Principales hallazgos

1. Hipótesis **inconclusa**: Δ = −0.0094, IC [−0.0401, 0.0203].
2. Lineal no fue superada en ninguna semilla ni condición de robustez.
3. MLP16 sobreajusta más (brecha de 0.17 en AP).
4. Todos detectan pocos abandonos con umbral 0.5.

## 6. Interpretación

La información de matrícula limita el desempeño más que la arquitectura. Un resultado nulo bien diseñado es informativo: evita adoptar un modelo más complejo sin beneficio.

## 7. Contribución

Comparación controlada, preregistrada en Git y reproducible, con resultado nulo y documentación de amenazas a la validez.

## 8. Limitaciones

Una institución, datos retrospectivos, sin validación temporal ni externa, sin calibración ni equidad, etiqueta Enrolled ambigua, prueba de 885 registros. Código generado con IA y protocolo sin aprobación registrada.

## 9. Posibles preguntas del docente y respuestas fundamentadas

| Pregunta | Respuesta | Evidencia |
|---|---|---|
| ¿Cómo garantizan que no usaron la prueba antes? | Ninguna predicción de P1 ni P2 es de la prueba; el commit de congelamiento precede a los resultados y una prueba automática lo comprueba | `auditoria_inicial.md` §5; `tests/test_p3.py` |
| ¿Por qué semilla 17 y no la media? | Se fijó en P1 para el contraste primario; las cinco semillas se informan como estabilidad y van en la misma dirección | `protocolo_v1.0.md` §IV; `ap_por_semilla.csv` |
| ¿El resultado prueba que MLP16 es peor? | No. El IC incluye 0. Tampoco prueba equivalencia | `contraste_hipotesis.csv` |
| ¿Por qué no ajustaron el umbral? | Se fijó antes; ajustarlo con la prueba sería sesgo. Los umbrales 0.3 y 0.4 solo se muestran como sensibilidad | `sensibilidad.csv` |
| ¿Por qué no más épocas, si hay avisos de convergencia? | El presupuesto se fijó en P1. Con 600 épocas Lineal no cambia y MLP16 empeora | `resultados_finales.md` §6 |
| ¿Por qué la AP de Lineal bajó en la prueba? | La diferencia (0.018) es del orden de la variabilidad entre muestras de 885 registros; el orden de los modelos se mantuvo | `resultados_finales.md` §5 |
| ¿Quién escribió el código? | Asistencia de IA a petición del equipo; resultados de ejecuciones reales; verificaciones automáticas. La revisión humana y la reproducción independiente se registran en los archivos correspondientes | `declaracion_ia.md`, `registro_reproduccion_independiente.md` |
| ¿Por qué no se usan las calificaciones del primer semestre? | El corte es la matrícula; usar calificaciones cambiaría la pregunta | protocolo §I |
| ¿Qué recomiendan a una institución? | No automatizar decisiones; usar un modelo simple como apoyo a revisión humana después de validar externamente y calibrar | `conclusiones.md` |
| ¿Por qué Enrolled cuenta como no abandono? | Decisión D02 del protocolo; el análisis de errores muestra que genera casi la mitad de las falsas alertas | `discusion.md` §6 |

## 10. Procedimiento de demostración del artefacto

1. Mostrar el commit de congelamiento: `git log --oneline p3` (`ca134eb` antes de `7ee9254`).
2. Verificar hashes: `python scripts/verificar_hashes.py`.
3. Ejecutar `python -m pytest -q tests` (≈ 30 s sin notebooks).
4. Abrir el notebook P3 en Colab con `EJECUTAR_EVALUACION = False` para mostrar la evidencia, o en `True` para reproducir (≈ 2 min).
5. Mostrar las figuras 1, 5 y 9 y la tabla del contraste.
6. Cerrar con las limitaciones y lo que falta para un uso real.
