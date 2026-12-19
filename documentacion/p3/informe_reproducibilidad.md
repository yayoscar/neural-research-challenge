# Informe de reproducibilidad — P3 v3.0.0

## 1. Ejecuciones

| Id | Descripción | Carpeta | Resultado frente a R0 |
|---|---|---|---|
| R0 | Evaluación oficial (commit de congelamiento `ca134eb`) | `resultados/p3/` | referencia |
| R1 | Clon nuevo de la rama `p3` + entorno virtual nuevo creado con `requirements.txt` sin caché | `resultados/p3/reproduccion_limpia/` | 0.0 en métricas, puntuaciones, contraste bootstrap y sensibilidad; 0 predicciones distintas |
| R2 | Notebook `P3_validacion_final_v3.0.ipynb` de inicio a fin | `notebooks/ejecutados/` | 0.0 |
| R3 | Prueba automática del notebook dentro de `pytest` | temporal | 0.0 |
| R4 | GitHub Actions (run 50501439998, commit `ec604e0`): máquina de GitHub, CSV descargado de nuevo de UCI, entorno nuevo | artefacto `comparacion-p3` del run | hash del CSV coincide; métricas, contraste y sensibilidad 0.0; puntuaciones máx. 8.9e-16; 0 predicciones distintas; 40 pruebas aprobadas (notebooks omitidos) |

Las comparaciones las calcula `p3_validacion.comparar_ejecuciones` y quedan en `resultados/p3/reproduccion_limpia/comparacion_con_referencia.json` y en la salida del notebook ejecutado.

## 2. Entorno

Python 3.13.18; numpy 2.4.6, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.18.1, matplotlib 3.10.8, threadpoolctl 3.8.0, pyyaml 6.0.5; Linux x86_64, CPU, un hilo por ajuste. `pip freeze` completo: `resultados/p3/entorno_pip_freeze.txt` (R0) y `resultados/p3/reproduccion_limpia/entorno_pip_freeze.txt` (R1), idénticos.

## 3. Discrepancias

| Elemento | Diferencia | Causa |
|---|---|---|
| Tiempos de entrenamiento | 16.53 s (R0) frente a 16.23 s (R1) en total | Carga del procesador; no se usan para conclusiones |
| Puntuaciones de validación P3 frente a P2 | máx. 1.1e-16 | Redondeo de coma flotante |
| Otra máquina (GitHub Actions, R4) | Puntuaciones hasta 8.9e-16; métricas iguales | Redondeo de coma flotante |
| Colab | No comprobado | Pueden aparecer diferencias en las últimas cifras decimales por bibliotecas BLAS distintas. En P2 no cambió nada entre NumPy 2.3.5 y 2.4.6 |

## 4. Verificaciones automáticas

* `python -m pytest -v tests` con `DSC409_RUN_NOTEBOOK=1`: **43 aprobadas** (15 de P1, 11 de P2, 17 de P3), incluida la ejecución de los notebooks P1, P2 y P3. Salida: `resultados/p3/auditorias/pruebas_pytest.txt`.
* Pruebas de P3: configuración congelada igual al código; configuración alterada detiene la evaluación; regla de clasificación; evidencias de P1 y P2 sin cambios (SHA-256); congelamiento anterior a los resultados en Git; hash distinto detiene P3; escalador ajustado solo con entrenamiento; 13 275 predicciones, todas de la prueba; métricas y matrices recalculadas; contraste bootstrap recalculado desde las predicciones; bitácora; casos de fallo; sensibilidad; figuras PNG y PDF; sin modelos serializados; notebook.
* `scripts/verificar_hashes.py`: CSV normalizado y particiones coinciden con lo registrado.
* GitHub Actions (`.github/workflows/reproducibilidad.yml`): instala dependencias, descarga UCI 697 de la fuente oficial, verifica hashes, ejecuta las pruebas y repite P3. La primera ejecución falló porque las figuras PDF no estaban versionadas (ver bitácora); tras corregirlo, el run 50501439998 terminó con éxito.

## 5. Qué no cubre este informe

Todas las reproducciones son automáticas y las preparó el mismo asistente de IA (R4 en una máquina distinta, la de GitHub Actions). **No sustituyen la reproducción independiente por un integrante del equipo**, que exige el docente. El procedimiento está en `registro_reproduccion_independiente.md`.
