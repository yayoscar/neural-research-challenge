# Notas de publicación — v3.0.0 (rama `p3`)

**DSC409 P3 — Artefacto científico reproducible y validación final.** Equipo 007, Universidad del Sur.

## Resultado principal

En la prueba reservada (885 registros), con la semilla 17, Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> = −0.0094, IC bootstrap pareado 95 % [−0.0401, 0.0203]. El criterio fijado en P1 no se cumple: la hipótesis queda **inconclusa**. La neurona logística tiene la AP más alta en las cinco semillas (0.5417 ± 0.0003 frente a 0.5269 ± 0.0064 de MLP16 y 0.4652 ± 0.0084 de RBF16).

## Qué incluye

- Protocolo congelado en Git antes de la prueba (`ca134eb`).
- 15 corridas evaluadas una sola vez, contraste bootstrap y análisis de robustez.
- Notebook para Colab y local, 9 figuras para el artículo IEEE, 43 pruebas automáticas, GitHub Actions.
- Documentación para el artículo, la defensa y la reproducción independiente.

## Verificación

Reproducción en entorno limpio y notebook con diferencia 0.0; 43 pruebas aprobadas.

## Advertencias

- Código de P2 y P3 generado con asistencia de IA; sin revisión humana registrada.
- Protocolo sin aprobación registrada del equipo ni del docente.
- Reproducción independiente por un integrante: pendiente.
- Versión candidata del equipo; no es un sistema para decidir sobre estudiantes.
