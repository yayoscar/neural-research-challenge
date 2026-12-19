# Bitácora experimental — P3 v3.0.0

Registro cronológico. Horas en UTC del 2026-12-19. Trabajo realizado por un asistente de IA (Claude, de Anthropic) a petición del equipo; ninguna entrada describe una acción humana salvo donde se indica.

| Hora | Acción | Resultado |
|---|---|---|
| 14:28 | El equipo entrega el encargo P3 | — |
| 14:30 | Clon del repositorio; rama `p3` creada desde `p2` (`5d2f013`) | `main` y `p2` sin cambios |
| 14:30 | Auditoría de `p2` sin acceder a la prueba | Sin inconsistencias críticas; A1 (P2 reconstruido con IA) y A2 (protocolo sin aprobación) documentadas como limitaciones (`auditoria_inicial.md`) |
| 14:30 | Se pregunta al equipo si se instala `requirements.txt` y se evalúa la prueba pese a A2 | El equipo responde «Sí, adelante» (14:31) |
| 14:31 | Entorno virtual nuevo con `requirements.txt`; PyYAML 6.0.5 llega con Jupyter y se fija | — |
| 14:32 | Reejecución de las 15 corridas de validación de P2 | Diferencia 0.0 en métricas, puntuaciones y pérdidas |
| 14:32–14:34 | `config/p3_config.yaml` y `src/p3_validacion.py` | — |
| 14:36 | Ensayo `--ensayo` con validación en lugar de prueba | Sin errores; repite los resultados de P2. No cambió ninguna decisión |
| 14:37 | **Commit de congelamiento `ca134eb`** | Configuración, protocolo y código confirmados |
| 14:37–14:39 | **Evaluación única en la prueba** (`--oficial --out resultados/p3`) | Δ = −0.0094, IC [−0.0401, 0.0203]; hipótesis inconclusa |
| 14:39 | Commit de resultados `7ee9254` | — |
| 14:40 | Figuras (`src/p3_figuras.py`); se corrigen dos superposiciones de texto y se regeneran | Solo cambia la presentación |
| 14:42 | Reproducción en clon y entorno virtual nuevos | Diferencia 0.0 (`resultados/p3/reproduccion_limpia/`) |
| 14:44 | Notebook P3 ejecutado de inicio a fin | Sin errores; diferencia 0.0 con la evidencia |
| 14:47 | `pytest` con los tres notebooks | 43 pruebas aprobadas |

## Decisiones técnicas

| Decisión | Motivo |
|---|---|
| Entrenar solo con entrenamiento, sin sumar validación | Evaluar exactamente los modelos de P2 y no introducir una decisión nueva después de ver resultados |
| Clasificación respaldada/refutada/inconclusa | Pedida por el equipo en el encargo P3; fijada antes de abrir la prueba; no altera el criterio de P1 |
| Bootstrap estratificado por la etiqueta binaria | El protocolo dice «estratificado por etiqueta»; la etiqueta del modelo es binaria |
| Contrastes de RBF16 sin corrección múltiple | Son exploratorios y no deciden la hipótesis |
| AUC-ROC añadida como secundaria | Pedida en el encargo P3; no interviene en la decisión |
| Robustez en validación y en prueba | Permite comparar ambas particiones; ningún resultado se usó para modificar modelos |
| Nuevas carpetas `config/`, `scripts/`, `figuras/p3/`, `documentacion/p3/`, `resultados/p3/` | Sin mover archivos de P1/P2 para no romper sus rutas ni pruebas. No se creó `documentacion/p1/`: la documentación de P1 sigue en `documentacion/` |

## Incidencias

| Incidencia | Tratamiento |
|---|---|
| Diferencia de 1.1e-16 entre las puntuaciones de validación de P3 y las de P2 | Error de redondeo de coma flotante; las métricas coinciden exactamente |
| Las figuras PDF no se subieron en la primera publicación porque `.gitignore` de P1 excluye `*.pdf`; la prueba de figuras falló en GitHub Actions | Se añadió la excepción `!figuras/p3/*.pdf` y se subieron los nueve PDF |

No hubo cambios de código entre el commit de congelamiento y la evaluación oficial. Las únicas modificaciones posteriores a `src/` son `p3_figuras.py` (presentación) y nuevas pruebas.
