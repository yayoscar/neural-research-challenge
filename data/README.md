# Datos — UCI 697: Predict Students' Dropout and Academic Success

Este repositorio **no redistribuye** el conjunto de datos. Descárguelo de la fuente oficial y colóquelo como `data/data.csv` (la carpeta está excluida de Git, salvo este archivo).

| Elemento | Valor |
|---|---|
| Nombre | Predict Students' Dropout and Academic Success |
| Repositorio | UCI Machine Learning Repository, conjunto 697 |
| Página oficial | https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success |
| Archivo CSV usado por el notebook | https://archive.ics.uci.edu/static/public/697/data.csv |
| DOI | [10.24432/C5MC89](https://doi.org/10.24432/C5MC89) |
| Licencia | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Descriptor | Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). *Predicting student dropout and academic success*. Data, 7(11), 146. doi:10.3390/data7110146 |

**Atribución.** Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2021). *Predict Students' Dropout and Academic Success* [conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Licencia CC BY 4.0. Este proyecto no modifica los registros; solo selecciona siete variables y construye una etiqueta binaria derivada (`Dropout` = 1; `Graduate` o `Enrolled` = 0).

## Descarga

Linux/macOS:

```bash
curl -L -o data/data.csv https://archive.ics.uci.edu/static/public/697/data.csv
```

Windows (PowerShell):

```powershell
Invoke-WebRequest -Uri https://archive.ics.uci.edu/static/public/697/data.csv -OutFile data/data.csv
```

Si la descarga directa falla, descargue el ZIP desde la página oficial, extraiga `data.csv` y cópielo en `data/`. Como alternativa, `src/baseline.py --data RUTA/AL/ARCHIVO.csv` acepta cualquier ruta local. Si no existe archivo local, el código intenta la URL oficial; si también falla, se detiene sin generar resultados.

El lector acepta separador `;` o `,` y elimina espacios y tabuladores en los extremos de los nombres de columna (el procedimiento del notebook original).

## Comprobaciones esperadas

* 4424 registros, 36 predictores y la columna `Target`.
* `Target`: Dropout = 1421, Graduate = 2209, Enrolled = 794.
* Sin valores faltantes en las siete variables seleccionadas ni en `Target`.
* SHA-256 del CSV **normalizado** registrado en el protocolo: `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376`.

El hash se calcula sobre el contenido normalizado, no sobre el archivo descargado: después de leer el CSV y limpiar los nombres de columna se aplica `hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()`.

```bash
python -c "import sys; sys.path.insert(0, 'src'); import baseline as B; d = B.load_data('data/data.csv'); print(B.fingerprint(d), B.fingerprint(d) == B.EXPECTED_SHA256)"
```

El resultado de esta comprobación en la ejecución de referencia está en `resultados/p1/reproduccion/bitacora.json` (`sha256_matches_registered`) y en `documentacion/informe_reproducibilidad.md`.

Los identificadores de fila (`row_id`) son posiciones 0…4423 en el orden del CSV; no se agregan identificadores personales.

## Uso en P2 (v2.1-rc1)

P2 usa exactamente el mismo archivo, las mismas siete variables, la misma etiqueta y las particiones congeladas de P1 (`resultados/p1/particiones_congeladas.csv`). `src/p2_experimento.py` recalcula el SHA-256 normalizado antes de entrenar:

* si coincide, ejecuta las 15 corridas;
* si no coincide, **se detiene** con `IntegrityError` y no escribe resultados. El hash esperado no se modifica.

Solo con `PERMITIR_PRACTICA_PROVISIONAL = True` en el notebook (o `--permitir-provisional` en la línea de comandos) se permite practicar con un CSV distinto. En ese caso las salidas van a `resultados/p2/provisional/`, que Git ignora, y la bitácora las marca como `"provisional": true`. Esos resultados nunca son evidencia.

Copia usada en la reconstrucción de P2 (2026-12-18): el mismo `data.csv` que el equipo aportó para P1, con SHA-256 normalizado coincidente (`sha256_matches_registered: true` en `resultados/p2/reconstruccion/bitacora.json`).
