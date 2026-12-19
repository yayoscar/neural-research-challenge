"""Verifica el SHA-256 del CSV normalizado y del archivo de particiones congeladas.

Uso: python scripts/verificar_hashes.py [--data RUTA]. Sale con código 1 si algo no coincide.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baseline as B  # noqa: E402
import p3_validacion as P3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
a = ap.parse_args()
cfg = P3.cargar_config()
d = B.load_data(a.data)
checks = {
    "csv_normalizado": (B.fingerprint(d), cfg["datos"]["sha256_normalizado"]),
    "particiones_congeladas": (P3.sha256_archivo(B.DEFAULT_PARTITIONS), cfg["particiones"]["sha256_archivo"]),
    "config_p3": (P3.sha256_archivo(P3.CONFIG), None),
}
ok = True
for k, (obtenido, esperado) in checks.items():
    estado = "registro" if esperado is None else ("OK" if obtenido == esperado else "DIFERENTE")
    ok &= estado != "DIFERENTE"
    print(f"{k:24s} {estado:9s} {obtenido}")
sys.exit(0 if ok else 1)
