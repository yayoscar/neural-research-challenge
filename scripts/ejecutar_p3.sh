#!/usr/bin/env bash
# DSC409 P3 — ejecución automatizada desde un entorno limpio.
# Uso: bash scripts/ejecutar_p3.sh [RUTA_AL_CSV]
# Crea .venv, instala requirements.txt, verifica hashes, ejecuta las pruebas,
# reproduce P3 en resultados/p3/nueva_ejecucion y la compara con la evidencia versionada.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:-data/data.csv}"
PY="${PYTHON:-python3.13}"
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -m pip install -q -r requirements.txt
python scripts/verificar_hashes.py --data "$DATA"
DSC409_DATA="$DATA" python -m pytest -q tests
python src/p3_validacion.py --data "$DATA" --out resultados/p3/nueva_ejecucion --referencia resultados/p3
python src/p3_figuras.py --evidencia resultados/p3/nueva_ejecucion --out resultados/p3/nueva_ejecucion/figuras
echo "Listo. Compare resultados/p3/nueva_ejecucion/comparacion_con_referencia.json con la evidencia."
