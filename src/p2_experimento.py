"""DSC409 P2 — Laboratorio experimental: neurona logística, MLP16 y RBF16.

ORIGEN DE ESTE CÓDIGO. El equipo no conservó el código ni las evidencias
originales de P2 (notebook v2.1, ``p2_experimento.py``, predicciones). Este
módulo es una **reconstrucción generada con asistencia de IA el 2026-12-18** a
partir de la descripción metodológica del manuscrito P2 v2.1
(``Act02_RedesNeuronales``, secciones III y IV) y del código verificado de P1
(``src/baseline.py``). Sus resultados son de esta ejecución; no son la
ejecución original del equipo en Google Colab.

Diseño experimental (fijo; no modificar sin aprobación del protocolo):

* C0 ``Lineal``: el modelo de P1 sin cambios (54 → 1, sigmoide, 55 parámetros).
* C1 ``MLP16``: 54 → 16 tanh → 1 sigmoide (897 parámetros).
* C2 ``RBF16``: 16 centros gaussianos estimados con K-means (10 reinicios,
  300 iteraciones) solo con entrenamiento; anchura global σ = mediana de las
  distancias positivas entre pares de centros; salida sigmoide 16 → 1
  (17 parámetros supervisados; 864 coordenadas de centros no supervisadas).
* Mismo preprocesamiento, particiones congeladas de P1, orden de
  entrenamiento, semillas (17, 23, 41, 59, 71), Adam (0.001), L2 0.001, lote
  64, máximo 300 épocas, tolerancia 1e-5, paciencia 20, sin parada temprana.
* Umbral 0.5; métrica principal ``average_precision_score``.
* Ajuste con un hilo de CPU (``threadpool_limits(1)``).

Integridad: si el hash SHA-256 normalizado no coincide con el registrado, la
ejecución científica se detiene. ``permitir_provisional=True`` permite una
práctica provisional que escribe solo en ``resultados/p2/provisional/`` y queda
marcada como no válida como evidencia. No se ajusta, predice ni puntúa la
prueba reservada; no se serializan modelos.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.spatial.distance import pdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline as B  # noqa: E402  (lógica verificada de P1: datos, hash, particiones)

VERSION = "2.1-rc1"
MODELOS = ["Lineal", "MLP16", "RBF16"]
N_OCULTAS = 16
N_CENTROS = 16
KMEANS_PARAMS = dict(n_init=10, max_iter=300)
# Mismos hiperparámetros que P1; solo cambia la arquitectura.
MLP_PARAMS = {k: v for k, v in B.MODEL_PARAMS.items() if k != "hidden_layer_sizes"}
PARAMETROS_ESPERADOS = {"Lineal": 55, "MLP16": 897, "RBF16": 17}
COORDENADAS_CENTROS_ESPERADAS = {"Lineal": 0, "MLP16": 0, "RBF16": 864}
ORIGEN = ("Reconstrucción generada con asistencia de IA el 2026-12-18 a partir del manuscrito P2 v2.1 "
          "y del código de P1. No es la ejecución original del equipo en Google Colab, cuyos archivos "
          "no se conservaron.")

ROOT = B.ROOT
P2 = ROOT / "resultados" / "p2"
EVIDENCIA = P2 / "reconstruccion"          # evidencia versionada de la primera ejecución completa
DEFAULT_OUT = P2 / "nueva_ejecucion"        # ejecuciones nuevas (ignorada por Git)
PROVISIONAL = P2 / "provisional"            # solo práctica provisional (ignorada por Git)


class IntegrityError(B.IntegrityError):
    """Discrepancia de integridad que detiene la ejecución científica."""


# --- Arquitecturas ---------------------------------------------------------------
class RBFGaussiana(BaseEstimator, TransformerMixin):
    """Capa de 16 funciones de base radial gaussianas.

    Los centros se estiman con K-means sobre los datos que recibe ``fit``
    (dentro del pipeline: solo entrenamiento ya preprocesado). La anchura σ es
    global: mediana de las distancias euclidianas positivas entre pares de
    centros. φ_j(x) = exp(−‖x − c_j‖² / (2σ²)).
    """

    def __init__(self, n_centros: int = N_CENTROS, random_state: int | None = None,
                 n_init: int = KMEANS_PARAMS["n_init"], max_iter: int = KMEANS_PARAMS["max_iter"]):
        self.n_centros = n_centros
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        km = KMeans(n_clusters=self.n_centros, n_init=self.n_init, max_iter=self.max_iter,
                    random_state=self.random_state).fit(X)
        self.centros_ = km.cluster_centers_
        self.kmeans_iter_ = int(km.n_iter_)
        self.kmeans_inercia_ = float(km.inertia_)
        d = pdist(self.centros_)
        self.sigma_ = float(np.median(d[d > 0]))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ self.centros_.T + (self.centros_ ** 2).sum(1)[None, :]
        return np.exp(-np.maximum(d2, 0.0) / (2 * self.sigma_ ** 2))


def _prep():
    # Mismo ColumnTransformer que P1 (StandardScaler + OneHotEncoder).
    return B.build_pipeline(0).named_steps["prep"]


def build_pipeline(modelo: str, seed: int) -> Pipeline:
    if modelo == "Lineal":
        return B.build_pipeline(seed)  # idéntico a P1
    if modelo == "MLP16":
        return Pipeline([("prep", _prep()),
                         ("rna", MLPClassifier(hidden_layer_sizes=(N_OCULTAS,), random_state=seed, **MLP_PARAMS))])
    if modelo == "RBF16":
        return Pipeline([("prep", _prep()), ("rbf", RBFGaussiana(random_state=seed)),
                         ("rna", MLPClassifier(hidden_layer_sizes=(), random_state=seed, **MLP_PARAMS))])
    raise ValueError(f"Modelo desconocido: {modelo}")


# --- Ejecución -------------------------------------------------------------------
def _check_out(out: Path, provisional: bool):
    parts = out.resolve().parts
    if "originales" in parts:
        raise ValueError("No se escribe en carpetas de evidencias originales.")
    protegidas = [EVIDENCIA.resolve(), (P2 / "reproduccion").resolve()]
    if out.resolve() in protegidas and (out / "validacion_p2.csv").exists() \
            and os.environ.get("DSC409_SOBRESCRIBIR_EVIDENCIA") != "1":
        raise ValueError("La evidencia versionada ya existe; use otra carpeta de salida.")
    if provisional and PROVISIONAL.resolve() not in (out.resolve(), *out.resolve().parents):
        raise ValueError("La práctica provisional solo puede escribir en resultados/p2/provisional/.")


def run(d: pd.DataFrame, out: str | Path = DEFAULT_OUT,
        particiones: str | Path = B.DEFAULT_PARTITIONS,
        permitir_provisional: bool = False, modelos=None, seeds=None) -> pd.DataFrame:
    """Ejecuta las 15 corridas (3 arquitecturas × 5 semillas) solo en validación."""
    out = Path(out)
    modelos = list(modelos or MODELOS)
    seeds = list(seeds or B.SEEDS)
    fp = B.fingerprint(d)
    hash_ok = fp == B.EXPECTED_SHA256
    provisional = False
    if not hash_ok:
        if not permitir_provisional:
            raise IntegrityError(
                f"El SHA-256 normalizado ({fp}) no coincide con el registrado ({B.EXPECTED_SHA256}). "
                "Ejecución científica detenida; documente la discrepancia. No modifique el hash esperado.")
        provisional = True
        if out.resolve() == DEFAULT_OUT.resolve():
            out = PROVISIONAL
        print("AVISO: PRÁCTICA PROVISIONAL. Los resultados no son evidencia científica.", file=sys.stderr)
    _check_out(out, provisional)
    out.mkdir(parents=True, exist_ok=True)

    X = d[B.FEATURES]
    y = (d.Target == "Dropout").astype(int).to_numpy()
    tr, va, test = B.make_splits(d)
    if not Path(particiones).exists():
        raise IntegrityError(f"Falta el archivo de particiones congeladas de P1: {particiones}")
    split_check = B.check_against_original(tr, va, test, particiones)  # detiene si no coincide
    B.splits_frame(tr, va, test).to_csv(out / "particiones.csv", index=False)

    filas, preds, perdidas, avisos = [], [], [], {}
    for modelo in modelos:
        for seed in seeds:
            p = build_pipeline(modelo, seed)
            rna = p.named_steps["rna"]
            t0 = time.perf_counter()
            with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                p.fit(X.iloc[tr], y[tr])  # solo entrenamiento, orden original de P1
            secs = time.perf_counter() - t0
            with threadpool_limits(limits=1):
                s = p.predict_proba(X.iloc[va])[:, 1]  # solo validación
            pred = (s >= B.THRESHOLD).astype(int)
            tn, fp_, fn, tp = confusion_matrix(y[va], pred, labels=[0, 1]).ravel()
            conv = [str(z.message) for z in w if issubclass(z.category, ConvergenceWarning)]
            avisos[f"{modelo}-{seed}"] = conv
            rbf = p.named_steps.get("rbf")
            filas.append(dict(
                modelo=modelo, seed=seed, AP=average_precision_score(y[va], s),
                F1=f1_score(y[va], pred, zero_division=0), recall=recall_score(y[va], pred, zero_division=0),
                precision=precision_score(y[va], pred, zero_division=0), accuracy=accuracy_score(y[va], pred),
                TN=int(tn), FP=int(fp_), FN=int(fn), TP=int(tp), epochs=int(rna.n_iter_), seconds=secs,
                parameters=int(sum(a.size for a in rna.coefs_ + rna.intercepts_)),
                center_coordinates=int(rbf.centros_.size) if rbf is not None else 0,
                sigma=rbf.sigma_ if rbf is not None else np.nan,
                n_inputs=int(p.named_steps["prep"].transform(X.iloc[tr[:1]]).shape[1]),
                final_train_loss=float(rna.loss_curve_[-1]), convergence_warning=bool(conv)))
            preds.append(pd.DataFrame({"modelo": modelo, "seed": seed, "row_id": va, "target": y[va],
                                       "score": s, "prediction": pred}))
            perdidas.append(pd.DataFrame({"modelo": modelo, "seed": seed,
                                          "epoch": np.arange(1, len(rna.loss_curve_) + 1),
                                          "loss": rna.loss_curve_}))
            print(f"{modelo:6s} semilla {seed}: AP={filas[-1]['AP']:.4f} épocas={rna.n_iter_} "
                  f"t={secs:.2f}s aviso={bool(conv)}", flush=True)

    df = pd.DataFrame(filas)
    df.to_csv(out / "validacion_p2.csv", index=False)
    pd.concat(preds).to_csv(out / "predicciones_validacion_p2.csv", index=False)
    pd.concat(perdidas).to_csv(out / "perdida_p2.csv", index=False)
    resumen(df).to_csv(out / "resumen_p2.csv", index=False)
    meta = dict(
        actividad="DSC409 P2", version=VERSION, origen=ORIGEN, provisional=provisional,
        fecha_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source=d.attrs.get("source", B.URL), sha256_normalized_csv=fp, sha256_matches_registered=hash_ok,
        n_train=len(tr), n_validation=len(va), n_test_reserved=len(test),
        prevalence_validation=float(y[va].mean()), positives_validation=int(y[va].sum()),
        features=B.FEATURES, modelos=modelos, seeds=seeds, split_seed=B.SPLIT_SEED, threshold=B.THRESHOLD,
        mlp_params={k: (list(v) if isinstance(v, tuple) else v) for k, v in MLP_PARAMS.items()},
        n_ocultas=N_OCULTAS, n_centros=N_CENTROS, kmeans_params=KMEANS_PARAMS,
        rbf_sigma="mediana de distancias positivas entre pares de centros",
        hilos_ajuste=1, std_convention="ddof=1 (muestral)",
        python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
        pandas=pd.__version__, scipy=__import__("scipy").__version__,
        threadpoolctl=__import__("threadpoolctl").__version__, platform=platform.platform(),
        split_check=split_check, convergence_warnings=avisos,
        prueba_reservada="sin ajuste, sin predicción y sin evaluación", modelos_serializados=False)
    (out / "bitacora.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(resumen(df).to_string(index=False))
    return df


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    cols = B.METRICS + ["seconds", "final_train_loss"]
    g = df.groupby("modelo", sort=False)[cols]
    m, s = g.mean(), g.std(ddof=1)
    rows = [dict(modelo=k, metrica=c, media=m.at[k, c], de=s.at[k, c]) for k in m.index for c in cols]
    return pd.DataFrame(rows)


def comparar_ejecuciones(a: str | Path, b: str | Path) -> dict:
    """Diferencias entre dos ejecuciones de P2 (mismas corridas y filas)."""
    va, vb = pd.read_csv(Path(a) / "validacion_p2.csv"), pd.read_csv(Path(b) / "validacion_p2.csv")
    pa, pb = (pd.read_csv(Path(x) / "predicciones_validacion_p2.csv") for x in (a, b))
    la, lb = (pd.read_csv(Path(x) / "perdida_p2.csv") for x in (a, b))
    key = ["modelo", "seed"]
    m = va.merge(vb, on=key, suffixes=("_a", "_b"))
    cols = B.METRICS + ["TN", "FP", "FN", "TP", "epochs", "parameters", "final_train_loss"]
    same_rows = len(pa) == len(pb) and (pa[key + ["row_id"]].to_numpy() == pb[key + ["row_id"]].to_numpy()).all()
    return dict(
        corridas_comparadas=int(len(m)),
        max_abs_diff_metricas=float(max((m[f"{c}_a"] - m[f"{c}_b"]).abs().max() for c in cols)),
        mismas_filas_y_orden=bool(same_rows),
        max_abs_diff_score=float((pa.score - pb.score).abs().max()) if same_rows else None,
        predicciones_distintas=int((pa.prediction != pb.prediction).sum()) if same_rows else None,
        max_abs_diff_perdida=float((la.loss - lb.loss).abs().max()) if len(la) == len(lb) else None,
        tiempos_s=dict(a=float(va.seconds.sum()), b=float(vb.seconds.sum())))


def main(argv=None):
    ap = argparse.ArgumentParser(description="DSC409 P2: Lineal vs MLP16 vs RBF16 (solo validación).")
    ap.add_argument("--data", default=None, help="CSV de UCI 697 (por defecto data/data.csv o la URL oficial).")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Carpeta de salida (no sobrescribe evidencias).")
    ap.add_argument("--particiones", default=str(B.DEFAULT_PARTITIONS), help="Particiones congeladas de P1.")
    ap.add_argument("--referencia", default=str(EVIDENCIA), help="Ejecución versionada con la cual comparar.")
    ap.add_argument("--permitir-provisional", action="store_true",
                    help="Práctica provisional si el hash no coincide (no es evidencia científica).")
    a = ap.parse_args(argv)
    d = B.load_data(a.data)
    run(d, a.out, a.particiones, permitir_provisional=a.permitir_provisional)
    ref, out = Path(a.referencia), Path(a.out)
    if (ref / "validacion_p2.csv").exists() and ref.resolve() != out.resolve():
        comp = comparar_ejecuciones(ref, out)
        (out / "comparacion_con_referencia.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
