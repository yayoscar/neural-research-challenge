"""DSC409 P1 — Línea base experimental (neurona logística feedforward).

Versión ejecutable sin interfaz gráfica del notebook original
``P1_linea_base.ipynb`` (v1.0 candidata). La lógica experimental se conserva:
mismas variables, preprocesamiento, particiones, hiperparámetros, semillas,
umbral y métricas. Cambios exclusivamente técnicos (ver
``documentacion/bitacora_tecnica.md``):

* lectura robusta del separador del CSV (``;`` o ``,``), igual para archivo local y URL;
* rutas de entrada y salida configurables, sin escribir en ``originales/``;
* verificación de la pertenencia de cada fila contra un ``particiones.csv`` de
  referencia (congelado) antes de entrenar; si no coincide, se detiene;
* registro del texto de las advertencias de convergencia;
* comparación opcional con las evidencias originales.

No se ajusta ni se evalúa nada con la prueba reservada: sus identificadores
solo se usan para verificar integridad y pertenencia.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin interfaz gráfica
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Configuración fija del protocolo (no modificar sin aprobación) ---------
URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
NUM = ["Application order", "Previous qualification (grade)", "Admission grade"]
CAT = ["Course", "Previous qualification", "Daytime/evening attendance", "Application mode"]
FEATURES = NUM + CAT
SEEDS = [17, 23, 41, 59, 71]
SPLIT_SEED = 2026
THRESHOLD = 0.5
EXPECTED_ROWS = 4424
EXPECTED_LABELS = {"Dropout": 1421, "Graduate": 2209, "Enrolled": 794}
EXPECTED_SIZES = {"train": 2654, "validation": 885, "test_reserved": 885}
EXPECTED_SHA256 = "4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376"
MODEL_PARAMS = dict(hidden_layer_sizes=(), activation="tanh", solver="adam", alpha=.001,
                    batch_size=64, learning_rate_init=.001, max_iter=300, tol=1e-5,
                    n_iter_no_change=20, early_stopping=False)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "data.csv"
# Particiones congeladas de la primera ejecución completa (v1.0-rc1). Si existen,
# toda ejecución posterior debe reproducir exactamente esa pertenencia.
DEFAULT_PARTITIONS = ROOT / "resultados" / "p1" / "particiones_congeladas.csv"
# Evidencia versionada de la primera ejecución completa (no se sobrescribe por defecto).
EVIDENCE = ROOT / "resultados" / "p1" / "reproduccion"
# Salida por defecto de cualquier ejecución nueva (ignorada por Git).
DEFAULT_OUT = ROOT / "resultados" / "p1" / "nueva_ejecucion"


class IntegrityError(RuntimeError):
    """Discrepancia de integridad que impide continuar con el protocolo."""


# --- Datos -------------------------------------------------------------------
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Carga UCI 697. Orden: ruta indicada, data/data.csv, ./data.csv, URL oficial.

    El separador se detecta automáticamente (como en la rama local del notebook
    original) para no depender de si el CSV usa ``;`` o ``,``.
    """
    candidates = [Path(path)] if path else [DEFAULT_DATA, Path("data.csv")]
    source = next((p for p in candidates if p.exists()), None)
    if path and source is None:
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")
    src = source if source is not None else URL
    d = _read_csv(src)
    assert len(d) == EXPECTED_ROWS and set(d.Target) == set(EXPECTED_LABELS), \
        "Verifique fuente y versión del CSV."
    assert not d[FEATURES + ["Target"]].isna().any().any()
    d.attrs["source"] = str(src)
    return d


def _read_csv(src) -> pd.DataFrame:
    """Lee el CSV probando separadores explícitos.

    El notebook original usaba ``sep=None`` (detección automática) para el
    archivo local y el separador por defecto ``,`` para la URL. La detección
    automática de pandas solo examina la primera línea y puede elegir el
    tabulador si un encabezado termina en ``\t``; por eso se prueban ``;`` y
    ``,`` y se conserva el que produce la columna ``Target``. ``round_trip``
    reproduce exactamente la conversión numérica del motor Python original.
    """
    if not str(src).startswith("http"):
        raw = Path(src).read_bytes()
    else:
        import urllib.request
        with urllib.request.urlopen(src, timeout=60) as r:  # noqa: S310 (URL oficial fija)
            raw = r.read()
    import io
    for sep in (";", ","):
        d = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8-sig", float_precision="round_trip")
        d.columns = d.columns.str.strip()
        if "Target" in d.columns and d.shape[1] > 2:
            d.attrs["sep"] = sep
            return d
    raise ValueError("No se reconoce el formato del CSV (se esperaban separadores ';' o ',').")


def fingerprint(d: pd.DataFrame) -> str:
    """SHA-256 del CSV normalizado, idéntico al procedimiento del notebook."""
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()


# --- Particiones ---------------------------------------------------------------
def make_splits(d: pd.DataFrame):
    """Reconstruye las particiones con las dos llamadas originales.

    Devuelve los identificadores posicionales en el orden que genera
    ``train_test_split``; ese orden es el que recibe Adam en el notebook.
    """
    ids = np.arange(len(d))
    dev, test = train_test_split(ids, test_size=.20, random_state=SPLIT_SEED, stratify=d.Target)
    tr, va = train_test_split(dev, test_size=.25, random_state=SPLIT_SEED,
                              stratify=d.Target.iloc[dev])
    assert len(set(tr) & set(va)) == len(set(tr) & set(test)) == len(set(va) & set(test)) == 0
    assert len(tr) + len(va) + len(test) == len(d)
    return tr, va, test


def splits_frame(tr, va, test) -> pd.DataFrame:
    return pd.DataFrame({
        "row_id": np.concatenate([tr, va, test]),
        "partition": ["train"] * len(tr) + ["validation"] * len(va) + ["test_reserved"] * len(test),
    }).sort_values("row_id")


def check_against_original(tr, va, test, original_csv: str | Path) -> dict:
    """Comprueba que cada fila pertenece exactamente a la misma partición."""
    orig = pd.read_csv(original_csv)
    rebuilt = splits_frame(tr, va, test).set_index("row_id")["partition"]
    orig = orig.set_index("row_id")["partition"]
    if orig.index.duplicated().any():
        raise IntegrityError("particiones.csv original tiene row_id duplicados.")
    same_ids = set(orig.index) == set(rebuilt.index)
    mismatches = int((orig.reindex(rebuilt.index) != rebuilt).sum()) if same_ids else None
    if not same_ids or mismatches:
        raise IntegrityError(
            f"La pertenencia reconstruida no coincide con particiones.csv original "
            f"(mismos IDs={same_ids}, filas distintas={mismatches}). Entrenamiento detenido.")
    return {"original_partitions": str(original_csv), "membership_matches_original": True,
            "rows_compared": int(len(orig))}


# --- Modelo --------------------------------------------------------------------
def build_pipeline(seed: int) -> Pipeline:
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    model = MLPClassifier(random_state=seed, **MODEL_PARAMS)
    return Pipeline([("prep", prep), ("rna", model)])


def run(d: pd.DataFrame, out: str | Path = DEFAULT_OUT,
        original_partitions: str | Path | None = DEFAULT_PARTITIONS,
        allow_unverified: bool = True, smoke: bool = False) -> pd.DataFrame:
    out = Path(out)
    if "originales" in out.resolve().parts:
        raise ValueError("No se escribe en la carpeta de evidencias originales.")
    if out.resolve() == EVIDENCE.resolve() and (EVIDENCE / "validacion.csv").exists() \
            and os.environ.get("DSC409_SOBRESCRIBIR_EVIDENCIA") != "1":
        raise ValueError("La evidencia versionada ya existe; use otra carpeta de salida.")
    out.mkdir(exist_ok=True, parents=True)
    fp = fingerprint(d)
    X = d[FEATURES]
    y = (d.Target == "Dropout").astype(int).to_numpy()
    tr, va, test = make_splits(d)

    if original_partitions and Path(original_partitions).exists():
        split_check = check_against_original(tr, va, test, original_partitions)
    elif allow_unverified:
        split_check = {"original_partitions": None, "membership_matches_original": None,
                       "note": "Sin archivo de particiones de referencia: particiones generadas con las "
                               "dos llamadas a train_test_split del notebook (semilla 2026)."}
        print("AVISO: no hay particiones de referencia; se generan con el procedimiento original.",
              file=sys.stderr)
    else:
        raise IntegrityError(f"Falta el archivo de particiones de referencia: {original_partitions}")

    splits_frame(tr, va, test).to_csv(out / "particiones.csv", index=False)
    records, first, warn_text = [], None, {}
    for seed in SEEDS:
        p = build_pipeline(seed)
        model = p.named_steps["rna"]
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            p.fit(X.iloc[tr], y[tr])  # solo entrenamiento, en el orden original
        secs = time.perf_counter() - start
        scores = p.predict_proba(X.iloc[va])[:, 1]  # solo validación
        pred = (scores >= THRESHOLD).astype(int)
        tn, fp_, fn, tp = confusion_matrix(y[va], pred, labels=[0, 1]).ravel()
        conv = [str(z.message) for z in w if issubclass(z.category, ConvergenceWarning)]
        warn_text[seed] = conv
        rec = dict(seed=seed, AP=average_precision_score(y[va], scores),
                   F1=f1_score(y[va], pred, zero_division=0),
                   recall=recall_score(y[va], pred, zero_division=0),
                   precision=precision_score(y[va], pred, zero_division=0),
                   accuracy=accuracy_score(y[va], pred), TN=int(tn), FP=int(fp_), FN=int(fn), TP=int(tp),
                   epochs=int(model.n_iter_), seconds=secs,
                   parameters=int(sum(a.size for a in model.coefs_ + model.intercepts_)),
                   convergence_warning=bool(conv))
        records.append(rec)
        if seed == 17:
            first = (scores, pred, model.loss_curve_, rec)
    df = pd.DataFrame(records)
    df.to_csv(out / "validacion.csv", index=False)
    scores, pred, loss, rec = first
    pd.DataFrame({"row_id": va, "target": y[va], "score": scores, "prediction": pred}).to_csv(
        out / "predicciones_validacion.csv", index=False)
    meta = dict(source=d.attrs.get("source", URL), sha256_normalized_csv=fp,
                sha256_matches_registered=fp == EXPECTED_SHA256,
                n_train=len(tr), n_validation=len(va), n_test_reserved=len(test),
                prevalence_validation=float(y[va].mean()), features=FEATURES, seeds=SEEDS,
                split_seed=SPLIT_SEED, threshold=THRESHOLD, std_convention="ddof=1 (muestral)",
                python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                pandas=pd.__version__, matplotlib=matplotlib.__version__, platform=platform.platform(),
                smoke=smoke, split_check=split_check, convergence_warnings=warn_text)
    (out / "bitacora.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _figures(out, y[va], scores, loss, rec)
    if not smoke:
        _latex(out, df, rec, meta)
    print(df.to_string(index=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return df


def _figures(out, yva, scores, loss, rec):
    pr, re, _ = precision_recall_curve(yva, scores)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(re, pr, label=f'RNA lineal: AP={rec["AP"]:.3f}')
    ax.axhline(yva.mean(), linestyle="--", label="Prevalencia")
    ax.set(xlabel="Sensibilidad", ylabel="Precisión", title="Validación | semilla 17", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(); fig.tight_layout(); fig.savefig(out / "curva_pr.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(np.arange(1, len(loss) + 1), loss)
    ax.set(xlabel="Época", ylabel="Pérdida", title="Entrenamiento | semilla 17")
    fig.tight_layout(); fig.savefig(out / "perdida.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3.4)); cm = np.array([[rec["TN"], rec["FP"]], [rec["FN"], rec["TP"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="black" if cm[i, j] < cm.max() * .65 else "white")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No abandono", "Abandono"],
           yticklabels=["No abandono", "Abandono"], xlabel="Predicción", ylabel="Observado")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=180); plt.close(fig)


def _latex(out, df, rec, meta):
    lines = [r'\begin{tabular}{lr}\toprule Indicador & Resultado \\ \midrule',
             f'AP (semilla 17) & {rec["AP"]:.4f} \\\\', f'AP media de 5 semillas & {df.AP.mean():.4f} \\\\',
             f'Desviación estándar AP & {df.AP.std(ddof=1):.4f} \\\\', f'F1 abandono & {rec["F1"]:.4f} \\\\',
             f'Sensibilidad & {rec["recall"]:.4f} \\\\', f'Precisión & {rec["precision"]:.4f} \\\\',
             f'Exactitud & {rec["accuracy"]:.4f} \\\\',
             f'VP / FP / FN / VN & {rec["TP"]} / {rec["FP"]} / {rec["FN"]} / {rec["TN"]} \\\\',
             f'Parámetros / épocas & {rec["parameters"]} / {rec["epochs"]} \\\\',
             f'Tiempo (s) & {rec["seconds"]:.2f} \\\\',
             f'Prevalencia de abandono & {meta["prevalence_validation"]:.4f} \\\\', r'\bottomrule\end{tabular}']
    (out / "resultados.tex").write_text("\n".join(lines), encoding="utf-8")


# --- Comparación con las evidencias originales --------------------------------------
METRICS = ["AP", "F1", "recall", "precision", "accuracy"]


def recompute_from_predictions(pred_csv: str | Path) -> dict:
    p = pd.read_csv(pred_csv)
    yv, s = p.target.to_numpy(), p.score.to_numpy()
    pr = (s >= THRESHOLD).astype(int)
    tn, fp_, fn, tp = confusion_matrix(yv, pr, labels=[0, 1]).ravel()
    return dict(AP=average_precision_score(yv, s), F1=f1_score(yv, pr, zero_division=0),
                recall=recall_score(yv, pr, zero_division=0), precision=precision_score(yv, pr, zero_division=0),
                accuracy=accuracy_score(yv, pr), TN=int(tn), FP=int(fp_), FN=int(fn), TP=int(tp),
                threshold_consistent=bool((pr == p.prediction.to_numpy()).all()))


def compare(originales: str | Path, reproduccion: str | Path) -> pd.DataFrame:
    """Diferencias por semilla (nueva − referencia) y resumen de medias.

    Las columnas se llaman ``original`` (referencia) y ``reproducido`` (nueva).
    """
    o = pd.read_csv(Path(originales) / "validacion.csv").set_index("seed")
    r = pd.read_csv(Path(reproduccion) / "validacion.csv").set_index("seed")
    cols = METRICS + ["TN", "FP", "FN", "TP", "epochs", "parameters"]
    rows = []
    for seed in r.index:
        for c in cols:
            ov, rv = (o.at[seed, c] if seed in o.index and c in o.columns else np.nan), r.at[seed, c]
            rows.append(dict(seed=seed, metric=c, original=ov, reproducido=rv, diferencia=rv - ov))
    for c in METRICS:
        rows.append(dict(seed="media", metric=c, original=o[c].mean(), reproducido=r[c].mean(),
                         diferencia=r[c].mean() - o[c].mean()))
        rows.append(dict(seed="de(ddof=1)", metric=c, original=o[c].std(ddof=1), reproducido=r[c].std(ddof=1),
                         diferencia=r[c].std(ddof=1) - o[c].std(ddof=1)))
    res = pd.DataFrame(rows)
    res.to_csv(Path(reproduccion) / "comparacion_con_referencia.csv", index=False)
    po, pr_ = Path(originales) / "predicciones_validacion.csv", Path(reproduccion) / "predicciones_validacion.csv"
    if po.exists() and pr_.exists():
        a, b = pd.read_csv(po), pd.read_csv(pr_)
        same_ids = bool(len(a) == len(b) and (a.row_id.to_numpy() == b.row_id.to_numpy()).all())
        extra = dict(mismos_ids_y_orden=same_ids,
                     max_abs_diff_score=float(np.abs(a.score - b.score).max()) if same_ids else None,
                     predicciones_distintas=int((a.prediction != b.prediction).sum()) if same_ids else None)
        (Path(reproduccion) / "comparacion_predicciones.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
        print(json.dumps(extra, indent=2))
    print(res.to_string(index=False))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="DSC409 P1: línea base (neurona logística).")
    ap.add_argument("--data", default=None, help="Ruta al CSV de UCI 697 (por defecto data/data.csv o URL).")
    ap.add_argument("--referencia", default=str(EVIDENCE),
                    help="Carpeta de evidencia con la cual comparar la nueva ejecución.")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Carpeta de salida de la reproducción.")
    ap.add_argument("--particiones", default=str(DEFAULT_PARTITIONS),
                    help="CSV de particiones de referencia (row_id, partition) que debe reproducirse.")
    ap.add_argument("--exigir-particiones", action="store_true",
                    help="Detiene la ejecución si no existe el CSV de particiones de referencia.")
    ap.add_argument("--solo-comparar", action="store_true", help="Solo compara --out con --referencia.")
    a = ap.parse_args(argv)
    if not a.solo_comparar:
        d = load_data(a.data)
        run(d, a.out, a.particiones, allow_unverified=not a.exigir_particiones)
    ref, out = Path(a.referencia), Path(a.out)
    if (ref / "validacion.csv").exists() and ref.resolve() != out.resolve():
        compare(ref, out)
    else:
        print("Sin evidencia de referencia distinta de la salida: no se compara.", file=sys.stderr)


if __name__ == "__main__":
    main()
