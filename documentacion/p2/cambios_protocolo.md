# Registro de cambios del protocolo — P1 → P2

Este registro resume las versiones del protocolo tal como las describe el manuscrito Act02 v2.1 (Tabla I) y añade lo ocurrido al integrar P2 en el repositorio. **Ninguna versión está aprobada por el equipo ni por el docente**; las etiquetas `-rc` son candidatas.

| Versión | Fecha | Decisión | Impacto | Estado |
|---|---|---|---|---|
| P1 v1.0-rc1 | 2026-12-11 | Pregunta, etiqueta, siete entradas, particiones congeladas, semillas, AP como métrica y criterio de contraste en P3 | Línea base Lineal: AP media 0.5593 | Candidata, pendiente de aprobación |
| P2 v2.0-rc1 | según el manuscrito | Añadir **RBF16** como exploración (temas 5.3 y 5.4) | No modifica la hipótesis primaria (MLP16 frente a Lineal) ni la regla de P3. RBF16 no sustituye a MLP16 aunque su resultado fuera favorable | Candidata. El manuscrito señala que la aprobación docente de la extensión RBF **no está documentada** |
| P2 v2.1 | según el manuscrito | Resolver una discrepancia de integridad: una copia manual del CSV daba otro hash y se usó una copia normalizada coincidente. **No se cambia el hash esperado** | Sin cambios en datos, particiones ni configuración | Candidata |
| P2 v2.1-rc1 (repositorio) | 2026-12-18 | Integración en Git. Como el equipo no conservaba los archivos de P2, el código y los resultados se **reconstruyeron con asistencia de IA** desde el protocolo | Sin cambios de protocolo. Se añaden: verificación de hash que detiene la ejecución, `PERMITIR_PRACTICA_PROVISIONAL = False`, auditoría de 27 pruebas, PoC y figuras | Candidata en la rama `p2`, pendiente de revisión del equipo |

## Qué no cambió de P1 a P2

* Pregunta, hipótesis (H0: Δ ≤ 0; H1: Δ > 0; Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub>) y criterio de P3 (Δ ≥ 0.02 y límite inferior del IC bootstrap pareado del 95 % > 0; 2 000 remuestreos estratificados, semilla 2027).
* Datos, etiqueta, siete variables, preprocesamiento, particiones congeladas y orden de entrenamiento.
* Optimizador Adam, tasa 0.001, L2 0.001, lote 64, máximo 300 épocas, tolerancia 1e-5, paciencia 20, sin parada temprana por validación.
* Semillas 17, 23, 41, 59 y 71; umbral 0.5; AP como métrica principal.
* La prueba reservada sigue sin usarse.

## Qué se añadió

| Elemento | Detalle |
|---|---|
| C1 MLP16 | 54 → 16 tanh → sigmoide; 897 parámetros (contraste primario) |
| C2 RBF16 | 54 → 16 gaussianas → sigmoide; centros K-means (10 reinicios, 300 iteraciones) solo con entrenamiento; σ = mediana de distancias positivas entre centros; 17 parámetros supervisados y 864 coordenadas de centros (exploratoria) |
| Un hilo por ajuste | para medir tiempos de forma comparable entre arquitecturas |

## Decisiones que corresponden al equipo

1. Aprobar o corregir el protocolo P2 y registrar la aprobación docente de la extensión RBF con su fecha real.
2. Revisar y aceptar (o rehacer en Colab) el código y los resultados reconstruidos con IA.
3. Decidir si `resultados/p2/originales/paquete_recibido/` se incorpora como evidencia original de P1.
4. Confirmar la excepción de integración del equipo con dos personas que menciona el manuscrito.
5. Actualizar el manuscrito (responsabilidad del compañero a cargo; este repositorio no lo modifica).
