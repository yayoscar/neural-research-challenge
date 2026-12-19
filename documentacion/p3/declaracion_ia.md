# Declaración de uso de inteligencia artificial generativa — P3 v3.0.0

## Herramienta

Claude, de Anthropic, usado como asistente de programación y redacción, el 2026-12-18 (P2) y el 2026-12-19 (P3), a petición del equipo 007. El manuscrito Act02 declara además el uso de ChatGPT en P2 para integración, análisis de CSV y redacción; ese uso no se refleja en este repositorio.

## Qué generó la IA

| Artefacto | Generado con IA |
|---|---|
| `src/p2_experimento.py`, `src/auditar_evidencia.py`, `src/p2_figuras.py`, `src/generar_poc.py`, notebook P2, `tests/test_p2.py` y resultados de `resultados/p2/reconstruccion` y `reproduccion` | Sí (reconstrucción del 2026-12-18) |
| `src/p3_validacion.py`, `src/p3_figuras.py`, `scripts/`, `config/p3_config.yaml`, notebook P3, `tests/test_p3.py`, flujo de GitHub Actions | Sí |
| Toda la documentación de `documentacion/p3/`, la actualización del README y el CHANGELOG | Sí |
| Resultados de `resultados/p3/` y figuras de `figuras/p3/` | Producidos al ejecutar ese código con los datos reales de UCI 697. La IA no escribió ninguna cifra a mano |

No se generaron datos sintéticos ni resultados ficticios. Las cifras de las tablas de los documentos se copiaron de los CSV producidos por la ejecución.

## Qué no hizo la IA

* No eligió la pregunta, la hipótesis, el criterio de contraste ni las arquitecturas: vienen del protocolo P1 y del manuscrito P2 del equipo.
* No eligió el modelo propuesto a partir de resultados; MLP16 estaba fijado desde P1.
* No usó la prueba reservada para ajustar nada.
* No revisó ni validó como persona: sus comprobaciones son automáticas.

## Mecanismos de verificación

1. Congelamiento de la configuración y del código en Git antes de puntuar la prueba (`ca134eb`), verificado por una prueba automática.
2. Verificación del hash del CSV normalizado y de la pertenencia fila por fila a las particiones de P1.
3. Recálculo de todas las métricas, matrices y del contraste bootstrap desde las predicciones exportadas.
4. Reproducción en clon y entorno virtual nuevos, ejecución del notebook y 43 pruebas automáticas, con diferencia 0.0.
5. Continuidad con P2: las puntuaciones de validación de P3 coinciden con las de la reconstrucción de P2.

## Verificación humana pendiente

Ninguna de estas verificaciones es humana. Antes de la entrega, el equipo debería: revisar el código de P2 y P3, aprobar el protocolo, realizar la reproducción independiente y revisar los textos. Hasta que eso conste, los resultados deben presentarse como producidos con asistencia de IA y verificados solo de forma automática.
