# Conclusiones — P3 v3.0.0

## Resultados observados

1. **Hipótesis: inconclusa.** En la prueba reservada, con la semilla 17, Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> = −0.0094, IC bootstrap pareado 95 % [−0.0401, 0.0203]. No se cumple el criterio favorable (Δ ≥ 0.02 y límite inferior > 0). El intervalo incluye 0, por lo que tampoco se concluye que MLP16 sea peor.
2. **La neurona logística no fue superada.** AP en prueba: Lineal 0.5417 ± 0.0003, MLP16 0.5269 ± 0.0064, RBF16 0.4652 ± 0.0084. Lineal tiene la AP más alta en las cinco semillas, igual que en validación.
3. **El resultado favorable al modelo lineal en P2 se mantuvo** en la validación independiente.
4. **MLP16 muestra la mayor brecha entre entrenamiento y prueba** (0.70 frente a 0.53) y empeora con más épocas.
5. **RBF16 (exploratoria)** queda por debajo de las otras dos arquitecturas.
6. **Con umbral 0.5 todos los modelos detectan pocos abandonos** (sensibilidad ≤ 0.37).
7. Los resultados se reprodujeron con diferencia 0.0 en un entorno limpio.

## Interpretación

Con siete variables académicas de matrícula, añadir una capa oculta no mejoró la identificación del abandono. La limitación parece estar en la información disponible al matricularse más que en la capacidad del modelo. Es una interpretación, no un mecanismo demostrado.

## Alcance

Los resultados corresponden a una institución portuguesa, datos retrospectivos, partición aleatoria y un presupuesto de entrenamiento fijo. No justifican decisiones automáticas sobre estudiantes. Las puntuaciones no están calibradas.

## Recomendaciones futuras

* Usar la neurona logística como referencia en trabajos posteriores con estas variables.
* Validación externa y temporal; calibración; análisis de equidad.
* Reconsiderar la etiqueta para los estudiantes Enrolled.
* Elegir el umbral con datos distintos de esta prueba y según la capacidad de tutoría.

## Estado

Resultados candidatos: el protocolo no tiene aprobación registrada, el código fue generado con IA sin revisión humana documentada y falta la reproducción independiente por un integrante.
