# Discusión — P3 v3.0.0

Cada apartado separa lo **observado** (cifras de `resultados/p3/`) de la **interpretación**, que son hipótesis explicativas no comprobadas por el diseño.

## 1. La hipótesis principal

**Observado.** Δ = −0.0094 con IC 95 % [−0.0401, 0.0203]. El criterio favorable no se cumple. MLP16 no supera a Lineal en ninguna de las cinco semillas (Δ medio −0.0148).

**Interpretación.** Con siete variables de matrícula y este presupuesto de entrenamiento, la capa oculta de 16 neuronas no aportó una mejora detectable en AP. El resultado formal es **inconcluso**: el intervalo incluye valores positivos pequeños (hasta 0.020), de modo que no se puede descartar una ventaja mínima de MLP16, y tampoco se puede afirmar que MLP16 sea peor. Lo que sí se puede decir es que una mejora del tamaño que el protocolo consideró relevante (0.02) queda en el borde del intervalo y que la estimación puntual apunta en contra.

No rechazar H0 no prueba equivalencia. El intervalo es ancho (±0.03) porque la prueba tiene 885 registros; un estudio de equivalencia necesitaría más datos y un margen definido antes.

## 2. El modelo lineal se mantuvo

**Observado.** En P2 (validación) Lineal tuvo la AP más alta en las cinco semillas; en P3 (prueba independiente) también. La AP de Lineal bajó 0.018 de validación a prueba; la de MLP16 casi no cambió y la de RBF16 subió 0.027.

**Interpretación.** La ventaja de Lineal en validación no parece un artefacto de esa partición: se repite en datos no vistos. La caída de Lineal y la subida de RBF16 son del orden de lo que puede variar la AP entre dos muestras de 885 registros, así que no se interpretan como cambios del modelo. El orden de las arquitecturas se conservó.

## 3. Sobreajuste y complejidad

**Observado.** AP de entrenamiento − AP de prueba: Lineal 0.050, MLP16 0.173, RBF16 0.016. MLP16 termina con menor pérdida de entrenamiento (0.4845 frente a 0.5420). Con 600 épocas, MLP16 baja a AP 0.5088 en prueba, mientras Lineal converge entre 365 y 414 épocas y no cambia.

**Interpretación.** Es compatible con que MLP16 use su capacidad adicional para ajustar particularidades del entrenamiento que no generalizan. Más épocas empeoran a MLP16, lo que también es compatible con sobreajuste. El diseño no permite separar esto de otras causas (optimización, regularización L2 fija, codificación one-hot dispersa). Lo observado no apoya la idea de que más capacidad lleve a mejor detección con esta información.

## 4. RBF16 (exploratoria)

**Observado.** AP 0.4652, la más baja; sensibilidad 0.14 con umbral 0.5. Los contrastes exploratorios la sitúan por debajo de Lineal y de MLP16 con IC que no incluyen 0.

**Interpretación.** Resumir 54 entradas (en su mayoría indicadores one-hot) en 16 respuestas gaussianas con una anchura global probablemente pierde información útil. Es una hipótesis: no se probaron otras anchuras ni números de centros, y no se debe hacer, porque sería ajustar con la prueba.

## 5. Robustez

**Observado.** El ruido en las variables numéricas casi no cambia la AP hasta 0.2 DE. Reemplazar categorías al azar reduce la AP de Lineal de 0.542 a 0.500 con 20 % de perturbación. Con la mitad de los datos de entrenamiento, Lineal pierde 0.003 y MLP16 0.006. Lineal sigue arriba en todas las condiciones.

**Interpretación.** Las variables categóricas (curso, modalidad de ingreso, cualificación previa, turno) aportan la mayor parte de la señal. La conclusión de que Lineal no es superado no depende de una condición frágil.

## 6. Errores

**Observado.** Con umbral 0.5 los modelos dejan sin alerta a casi dos tercios de los abandonos. Casi la mitad de las falsas alertas de Lineal y MLP16 son estudiantes Enrolled, que son solo el 26 % de la clase negativa. 170 registros fallan con los tres modelos.

**Interpretación.** Los estudiantes que siguen inscritos al final del periodo se parecen en la matrícula a los que abandonan. Esto es coherente con la decisión D02 del protocolo (Enrolled cuenta como «no abandono observado»), que mezcla en la clase negativa casos todavía abiertos. Los 170 errores comunes sugieren que parte del abandono no es predecible con información de matrícula.

## 7. Contribución

Una comparación controlada y reproducible en la que una neurona logística no es superada por redes más complejas con datos de matrícula. Es un resultado nulo informativo: indica que, con esta información, el límite está en los datos más que en la arquitectura, y que un modelo simple e interpretable es una referencia razonable.

## 8. Recomendaciones futuras (no evaluadas aquí)

* Validación externa o temporal con otra cohorte o institución.
* Calibración de las puntuaciones antes de cualquier uso.
* Estudiar la etiqueta: tratar Enrolled aparte o usar un horizonte de seguimiento mayor.
* Un umbral elegido con criterios de costo y capacidad de tutoría, fijado con datos distintos de esta prueba.
* Revisar equidad por grupos antes de cualquier uso institucional.
