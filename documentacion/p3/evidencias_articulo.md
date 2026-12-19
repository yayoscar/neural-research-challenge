# Evidencias para el artículo IEEE, el póster y la presentación — P3 v3.0.0

Mapa de cada elemento sugerido con el archivo que lo respalda. Todas las cifras salen de `resultados/p3/`; las figuras se regeneran con `python src/p3_figuras.py`.

## Tablas sugeridas para el artículo (6–8 páginas)

| Tabla | Contenido | Fuente |
|---|---|---|
| I | Registro de versiones del protocolo P1 → P2 → P3 | `documentacion/p2/cambios_protocolo.md`, `protocolo_congelado.md` |
| II | Configuración congelada (arquitecturas, hiperparámetros, semillas) | `config/p3_config.yaml` |
| III | Métricas en prueba, media ± DE de 5 semillas | `resultados/p3/resumen_metricas.csv` (tabla en `resultados_finales.md` §2) |
| IV | Contraste primario y exploratorios con IC 95 % | `resultados/p3/contraste_hipotesis.csv` |
| V | AP por semilla y Δ | `resultados/p3/ap_por_semilla.csv` |
| VI | Matrices de confusión, semilla 17 | `resultados/p3/matrices_confusion.csv` |
| VII | Entrenamiento, validación y prueba | `resultados/p3/resultados_prueba.csv` (columnas `AP_entrenamiento`, `AP_validacion`, `AP`) |
| VIII | Robustez | `resultados/p3/sensibilidad.csv` (tabla en `resultados_finales.md` §6) |

## Figuras (PNG 300 ppp y PDF vectorial en `figuras/p3/`)

| Figura | Archivo | Ancho |
|---|---|---|
| Comparación de AP | `fig01_ap_comparacion` | 1 columna |
| Curvas precisión–sensibilidad | `fig02_curvas_pr` | 1 columna |
| Curvas ROC | `fig03_curvas_roc` | 1 columna |
| Matrices de confusión | `fig04_matrices_confusion` | 2 columnas |
| Validación frente a prueba | `fig05_validacion_vs_prueba` | 1 columna |
| Variabilidad entre semillas | `fig06_variabilidad_semillas` | 1 columna |
| Tiempos | `fig07_tiempos` | 2 columnas |
| Sensibilidad | `fig08_sensibilidad` | 2 columnas |
| Distribución bootstrap del contraste | `fig09_bootstrap_contraste` | 1 columna |

Para el póster bastan las figuras 1, 2, 5 y 9 y la tabla IV. Para la presentación, el guion está en `guia_defensa.md`.

## Frases que los datos sostienen

* «En la prueba reservada (n = 885), Δ = −0.0094 (IC 95 % [−0.0401, 0.0203]); no se cumplió el criterio de superioridad práctica fijado en P1.»
* «La neurona logística obtuvo la AP más alta en las cinco semillas en validación y en prueba.»
* «La brecha entre la AP de entrenamiento y de prueba fue de 0.17 para MLP16 y de 0.05 para la neurona logística.»

## Frases que los datos no sostienen

* «MLP16 es significativamente peor que la neurona logística» (el IC incluye 0).
* «Ambos modelos son equivalentes» (no hay diseño de equivalencia).
* «El modelo predice el riesgo de abandono» (puntuaciones no calibradas).
* «Los resultados de P2 provienen de Colab» (son una reconstrucción con IA).

## Texto obligatorio sobre procedencia

El artículo debería indicar que el código de P2 y P3 se generó con asistencia de IA, que las verificaciones fueron automáticas y qué validaciones humanas se hicieron realmente (ver `declaracion_ia.md` y `contribuciones.md`).
