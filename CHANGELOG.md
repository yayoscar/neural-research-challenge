# Registro de cambios

Formato basado en *Keep a Changelog*. Las versiones `-rc` son candidatas: ninguna versión del protocolo tiene aprobación registrada del equipo ni del docente.

## [3.0.0] — 2026-12-19 · rama `p3`

P3: artefacto científico reproducible y validación final en la prueba reservada. Código y documentación generados con asistencia de IA (Claude) a petición del equipo.

### Añadido
- Auditoría inicial de `p2` antes de acceder a la prueba (`documentacion/p3/auditoria_inicial.md`).
- Configuración congelada (`config/p3_config.yaml`) y protocolo congelado; commit de congelamiento `ca134eb` anterior a los resultados.
- `src/p3_validacion.py`: verificación de configuración, hash y particiones; 15 corridas evaluadas una vez en la prueba; contraste bootstrap pareado; robustez; casos de fallo; modo `--ensayo` con validación; modo `--oficial`.
- `src/p3_figuras.py`: 9 figuras en PNG 300 ppp y PDF.
- Evidencia en `resultados/p3/` (CSV, bitácora, `pip freeze`) y reproducción limpia en `resultados/p3/reproduccion_limpia/`.
- Notebook `notebooks/P3_validacion_final_v3.0.ipynb` (Colab y local) y su copia ejecutada.
- `tests/test_p3.py` (17 pruebas), `scripts/ejecutar_p3.sh`, `scripts/verificar_hashes.py`.
- GitHub Actions: `.github/workflows/reproducibilidad.yml`.
- Documentación de P3: metodología, resultados, discusión, amenazas a la validez, bitácora, informe de reproducibilidad, registro de reproducción independiente (plantilla), contribuciones, declaración de IA, conclusiones, evidencias para el artículo y guía de defensa.

### Cambiado
- `requirements.txt`: se fija `pyyaml==6.0.5` (lectura de la configuración de P3).
- `.gitignore`: excluye `resultados/p3/nueva_ejecucion/` y `resultados/p3/ensayo/`.
- `README.md`: reescrito para P1–P3.

### Resultado
- Contraste primario (semilla 17): Δ AP MLP16 − Lineal = −0.0094, IC 95 % [−0.0401, 0.0203]. Hipótesis **inconclusa**. Lineal con la AP más alta en las cinco semillas.

### Sin cambios
- Código, notebooks y evidencias de P1 y P2; pregunta, hipótesis, datos, particiones, arquitecturas, hiperparámetros, semillas, umbral y métrica.

## [2.1-rc1] — 2026-12-18 · rama `p2`

- MLP16 y RBF16 (exploratoria) junto a la línea base; 15 corridas en validación.
- Código y resultados reconstruidos con asistencia de IA porque no se conservaron los originales de Colab; 61/61 cifras del manuscrito coinciden.
- Auditoría de 27 comprobaciones, PoC HTML, figuras y 11 pruebas.
- Etiqueta creada localmente; su publicación en GitHub fue rechazada por el entorno.

## [1.0-rc1] — 2026-12-11 · rama `main`

- Línea base (neurona logística), particiones congeladas, 5 semillas en validación (AP 0.5593 ± 0.0002), 15 pruebas.
- Etiqueta creada localmente; su publicación en GitHub fue rechazada por el entorno.
