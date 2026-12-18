# Evidencias originales de P2

**No existen evidencias originales de P2.** El 2026-12-18 el equipo confirmó que no tenía el notebook P2 v2.1, `p2_experimento.py`, `auditar_evidencia.py`, la PoC ni los resultados de las 15 corridas, y pidió generarlos. Todo lo que hay en `../reconstruccion/` y `../reproduccion/` fue generado con asistencia de IA (Claude, de Anthropic) el 2026-12-18 a partir del protocolo descrito en el manuscrito Act02. No es la ejecución original del equipo en Colab.

## `paquete_recibido/`

Contenido íntegro, sin modificar, del archivo `DSC409_P2_Equipo007_Final.zip` que el equipo entregó junto con el encargo de P2.

- SHA-256 del zip: `746619576aa44dc4be0ad756ecaaeca65284cdd615bee8e2cb2c57252318283a`
- Contiene 8 archivos de la **línea base de P1 (solo el modelo Lineal)** exportados desde Colab: `bitacora.json`, `validacion.csv`, `predicciones_validacion.csv`, `particiones.csv`, `resultados.tex` y tres figuras.
- **No contiene resultados de MLP16 ni de RBF16**, por lo que no sirve como evidencia original de P2.

Comparación con `resultados/p1/reproduccion/` (hecha el 2026-12-18):

| Aspecto | Resultado |
|---|---|
| `particiones.csv` | idéntico byte a byte |
| Métricas y matrices de confusión de las 5 semillas | idénticas |
| Puntuaciones de validación | diferencia máxima 1.67e-16 |
| Predicciones con umbral 0.5 | iguales en las 885 × 5 filas |
| Diferencias | solo tiempos de entrenamiento y plataforma (Colab frente a contenedor Linux) |

Por tanto, este paquete es evidencia independiente de que la línea base de P1 publicada en el repositorio coincide con la ejecución del equipo en Colab. Se conserva aquí sin mover nada de `resultados/p1/`. Decidir si se incorpora formalmente como evidencia original de P1 queda pendiente del equipo.

Ningún archivo de esta carpeta debe sobrescribirse. Los scripts de P2 se niegan a escribir en cualquier ruta que contenga `originales`.
