"""DSC409 P3 — Validación final en la prueba reservada (Lineal, MLP16, RBF16).

Origen: código escrito con asistencia de IA (Claude, de Anthropic) el
2026-12-19 a petición del equipo 007. Reutiliza sin cambios la lógica de P1
(``baseline.py``: datos, hash, particiones, pipeline lineal) y de P2
(``p2_experimento.py``: MLP16 y RBF16), que a su vez es una reconstrucción con
IA del 2026-12-18.

Flujo (todo fijado en ``config/p3_config.yaml`` antes de abrir la prueba):

1. Verifica que la configuración congelada coincide con las constantes de P1/P2.
2. Verifica el SHA-256 normalizado del CSV y la pertenencia de cada fila a las
   particiones congeladas de P1. Si algo no coincide, se detiene.
3. Entrena cada arquitectura con cada semilla **solo con las 2654 filas de
   entrenamiento** (los mismos modelos de P2) y puntúa una sola vez la prueba
   reservada. Ninguna decisión se toma con la prueba.
4. Contraste primario de la hipótesis (semilla 17, MLP16 − Lineal): bootstrap
   pareado estratificado, 2000 remuestreos, semilla 2027.
5. Análisis de robustez separado (ruido, perturbación categórica, menos datos
   de entrenamiento, más épocas, umbrales), solo descriptivo.

``--ensayo`` ejecuta todo el flujo usando la **validación** como sustituto de la
prueba, para depurar sin tocar la prueba. Sus salidas van a
``resultados/p3/ensayo/`` (ignorada por Git) y no son evidencia.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline as B  # noqa: E402
import p2_experimento as P2  # noqa: E402

VERSION = "3.0.0"
ROOT = B.ROOT
CONFIG = ROOT / "config" / "p3_config.yaml"
P3 = ROOT / "resultados" / "p3"
EVIDENCIA = P3                                  # evidencia versionada de la evaluación oficial
DEFAULT_OUT = P3 / "nueva_ejecucion"            # ejecuciones nuevas (ignorada por Git)
ENSAYO = P3 / "ensayo"                          # ensayo con validación (ignorada por Git)
P2_REF = ROOT / "resultados" / "p2" / "reconstruccion"
METRICAS = ["AP", "AUC_ROC", "accuracy", "precision", "recall", "F1"]
ORIGEN = ("Evaluación P3 generada con código escrito con asistencia de IA (Claude) el 2026-12-19, "
          "sobre la reconstrucción de P2 del 2026-12-18. Resultados de una ejecución real con los datos de UCI 697.")


class IntegrityError(B.IntegrityError):
    """Discrepancia que detiene la evaluación final."""


# --- Configuración congelada -------------------------------------------------------
def cargar_config(path: str | Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256_archivo(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verificar_config(cfg: dict) -> list[str]:
    """Comprueba que la configuración congelada coincide con el código de P1/P2."""
    e = cfg["entrenamiento"]
    p = P2.MLP_PARAMS
    checks = {
        "semillas": cfg["semillas"] == B.SEEDS,
        "semilla_particion": cfg["particiones"]["semilla"] == B.SPLIT_SEED,
        "tamanos": cfg["particiones"]["tamanos"] == B.EXPECTED_SIZES,
        "hash_datos": cfg["datos"]["sha256_normalizado"] == B.EXPECTED_SHA256,
        "variables": (cfg["datos"]["variables_numericas"] == B.NUM and cfg["datos"]["variables_categoricas"] == B.CAT),
        "umbral": cfg["metricas"]["umbral_clasificacion"] == B.THRESHOLD,
        "modelos": list(cfg["modelos"]) == P2.MODELOS,
        "hiperparametros": (e["solver"], e["learning_rate_init"], e["alpha"], e["batch_size"], e["max_iter"],
                            e["tol"], e["n_iter_no_change"], e["early_stopping"])
        == (p["solver"], p["learning_rate_init"], p["alpha"], p["batch_size"], p["max_iter"], p["tol"],
            p["n_iter_no_change"], p["early_stopping"]),
        "parametros": all(cfg["modelos"][m].get("parametros", cfg["modelos"][m].get("parametros_supervisados"))
                          == P2.PARAMETROS_ESPERADOS[m] for m in P2.MODELOS),
        "rbf": (cfg["modelos"]["RBF16"]["centros"] == P2.N_CENTROS
                and cfg["modelos"]["RBF16"]["kmeans_n_init"] == P2.KMEANS_PARAMS["n_init"]
                and cfg["modelos"]["RBF16"]["kmeans_max_iter"] == P2.KMEANS_PARAMS["max_iter"]),
        "mlp16": cfg["modelos"]["MLP16"]["capas_ocultas"] == [P2.N_OCULTAS],
        "particiones_archivo": sha256_archivo(B.DEFAULT_PARTITIONS) == cfg["particiones"]["sha256_archivo"],
        "bootstrap": (cfg["bootstrap"]["remuestreos"], cfg["bootstrap"]["semilla"]) == (2000, 2027),
        "contraste": (cfg["hipotesis"]["modelo_referencia"], cfg["hipotesis"]["modelo_propuesto"],
                      cfg["hipotesis"]["semilla_contraste_primario"], cfg["hipotesis"]["umbral_practico"])
        == ("Lineal", "MLP16", 17, 0.02),
    }
    fallas = [k for k, ok in checks.items() if not ok]
    if fallas:
        raise IntegrityError(f"La configuración congelada no coincide con el código: {fallas}")
    return sorted(checks)


def estado_git() -> dict:
    def g(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001 (sin git, p. ej. ZIP de Colab)
            return ""
    commit = g("rev-parse", "HEAD")
    cambios_config = g("status", "--porcelain", "--", "config/p3_config.yaml", "src/p3_validacion.py")
    congelamiento = g("log", "-1", "--format=%H %cI", "--", "config/p3_config.yaml")
    return dict(commit=commit or None, rama=g("rev-parse", "--abbrev-ref", "HEAD") or None,
                config_y_codigo_sin_cambios_locales=(cambios_config == "") if commit else None,
                commit_congelamiento_config=congelamiento or None)


# --- Métricas -----------------------------------------------------------------------
def metricas(y, s, umbral: float = B.THRESHOLD) -> dict:
    pred = (s >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(AP=average_precision_score(y, s), AUC_ROC=roc_auc_score(y, s), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                F1=f1_score(y, pred, zero_division=0), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def bootstrap_pareado(y, s_ref, s_prop, n: int = 2000, semilla: int = 2027) -> np.ndarray:
    """Δ* = AP(prop) − AP(ref) en remuestreos pareados estratificados por etiqueta."""
    rng = np.random.default_rng(semilla)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    deltas = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        deltas[i] = average_precision_score(y[idx], s_prop[idx]) - average_precision_score(y[idx], s_ref[idx])
    return deltas


def clasificar(delta: float, li: float, ls: float, umbral_practico: float) -> str:
    if delta >= umbral_practico and li > 0:
        return "respaldada"
    if ls < 0:
        return "refutada"
    return "inconclusa"


# --- Entrenamiento ------------------------------------------------------------------
def _ajustar(modelo, seed, X, y, filas, max_iter=None):
    p = P2.build_pipeline(modelo, seed)
    if max_iter is not None:
        p.named_steps["rna"].set_params(max_iter=max_iter)
    t0 = time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        p.fit(X.iloc[filas], y[filas])
    secs = time.perf_counter() - t0
    conv = [str(z.message) for z in w if issubclass(z.category, ConvergenceWarning)]
    return p, secs, conv


def _puntuar(p, X, filas):
    t0 = time.perf_counter()
    with threadpool_limits(limits=1):
        s = p.predict_proba(X.iloc[filas])[:, 1]
    return s, time.perf_counter() - t0


def _check_out(out: Path, ensayo: bool):
    if "originales" in out.resolve().parts:
        raise ValueError("No se escribe en carpetas de evidencias originales.")
    if ensayo and ENSAYO.resolve() not in (out.resolve(), *out.resolve().parents):
        raise ValueError("El ensayo con validación solo escribe en resultados/p3/ensayo/.")
    if out.resolve() == EVIDENCIA.resolve() and (out / "resultados_prueba.csv").exists() \
            and os.environ.get("DSC409_SOBRESCRIBIR_EVIDENCIA") != "1":
        raise ValueError("La evidencia de P3 ya existe; use otra carpeta de salida.")


def run(d: pd.DataFrame, out: str | Path = DEFAULT_OUT, config: str | Path = CONFIG,
        ensayo: bool = False, robustez: bool = True, exigir_congelamiento: bool = False) -> dict:
    out = Path(out)
    _check_out(out, ensayo)
    cfg = cargar_config(config)
    checks_cfg = verificar_config(cfg)
    git = estado_git()
    if exigir_congelamiento and not git["config_y_codigo_sin_cambios_locales"]:
        raise IntegrityError("La evaluación oficial exige que config/p3_config.yaml y src/p3_validacion.py "
                             "estén confirmados en Git sin cambios locales (commit de congelamiento).")
    fp = B.fingerprint(d)
    if fp != B.EXPECTED_SHA256:
        raise IntegrityError(f"SHA-256 normalizado {fp} distinto del registrado. Evaluación detenida.")
    X = d[B.FEATURES]
    y = (d.Target == "Dropout").astype(int).to_numpy()
    tr, va, te = B.make_splits(d)
    split_check = B.check_against_original(tr, va, te, B.DEFAULT_PARTITIONS)
    assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
    ev, nombre_ev = (va, "validation") if ensayo else (te, "test_reserved")
    out.mkdir(parents=True, exist_ok=True)

    filas, preds, val_scores, fuga = [], [], {}, []
    for modelo in P2.MODELOS:
        for seed in B.SEEDS:
            p, secs, conv = _ajustar(modelo, seed, X, y, tr)
            # Comprobación contra fuga: el escalador se ajustó solo con entrenamiento.
            sc = p.named_steps["prep"].named_transformers_["num"]
            fuga.append(bool(np.allclose(sc.mean_, X.iloc[tr][B.NUM].mean().to_numpy())))
            s_tr, _ = _puntuar(p, X, tr)
            s_va, _ = _puntuar(p, X, va)
            s_ev, t_inf = _puntuar(p, X, ev)
            val_scores[(modelo, seed)] = s_va
            rna, rbf = p.named_steps["rna"], p.named_steps.get("rbf")
            m = metricas(y[ev], s_ev)
            filas.append(dict(
                modelo=modelo, seed=seed, particion=nombre_ev, n=len(ev), positivos=int(y[ev].sum()), **m,
                AP_entrenamiento=average_precision_score(y[tr], s_tr),
                AP_validacion=average_precision_score(y[va], s_va),
                segundos_entrenamiento=secs, segundos_inferencia=t_inf, epocas=int(rna.n_iter_),
                parametros=int(sum(a.size for a in rna.coefs_ + rna.intercepts_)),
                coordenadas_centros=int(rbf.centros_.size) if rbf is not None else 0,
                sigma=rbf.sigma_ if rbf is not None else np.nan,
                perdida_final_entrenamiento=float(rna.loss_curve_[-1]), aviso_convergencia=bool(conv)))
            preds.append(pd.DataFrame({"modelo": modelo, "seed": seed, "particion": nombre_ev, "row_id": ev,
                                       "target": y[ev], "score": s_ev,
                                       "prediction": (s_ev >= B.THRESHOLD).astype(int)}))
            print(f"{modelo:6s} semilla {seed}: AP_{nombre_ev}={m['AP']:.4f} AP_val={filas[-1]['AP_validacion']:.4f} "
                  f"t={secs:.2f}s", flush=True)

    res = pd.DataFrame(filas)
    pr = pd.concat(preds, ignore_index=True)
    res.to_csv(out / "resultados_prueba.csv", index=False)
    pr.to_csv(out / "predicciones.csv", index=False)
    res[["modelo", "seed", "particion", "TN", "FP", "FN", "TP"]].assign(
        tasa_falsos_negativos=lambda t: t.FN / (t.FN + t.TP),
        tasa_falsos_positivos=lambda t: t.FP / (t.FP + t.TN)).to_csv(out / "matrices_confusion.csv", index=False)
    res[["modelo", "seed", "segundos_entrenamiento", "segundos_inferencia", "epocas", "parametros",
         "coordenadas_centros"]].assign(
        ms_inferencia_por_registro=lambda t: 1000 * t.segundos_inferencia / len(ev)).to_csv(
        out / "tiempos_ejecucion.csv", index=False)
    resumen(res).to_csv(out / "resumen_metricas.csv", index=False)

    # Continuidad con P2: las puntuaciones de validación deben ser idénticas a la reconstrucción.
    continuidad = None
    ref = P2_REF / "predicciones_validacion_p2.csv"
    if ref.exists():
        r = pd.read_csv(ref)
        dif = [float(np.abs(r[(r.modelo == m) & (r.seed == s)].score.to_numpy() - v).max())
               for (m, s), v in val_scores.items()]
        continuidad = dict(referencia=str(ref.relative_to(ROOT)), max_abs_diff_score_validacion=max(dif))

    contraste = contrastes(y[ev], pr, cfg, out)
    rob = robustez_analisis(d, X, y, tr, va, ev, nombre_ev, pr, cfg, out) if robustez else None
    fallo = casos_fallo(d, pr)
    fallo.to_csv(out / "casos_fallo.csv", index=False)

    meta = dict(
        actividad="DSC409 P3", version=VERSION, origen=ORIGEN, ensayo_con_validacion=ensayo,
        particion_evaluada=nombre_ev, fecha_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git=git, config=str(Path(config).resolve().relative_to(ROOT)) if Path(config).resolve().is_relative_to(ROOT)
        else str(config), config_sha256=sha256_archivo(config), verificaciones_config=checks_cfg,
        source=d.attrs.get("source"), sha256_normalized_csv=fp, sha256_matches_registered=True,
        particiones_sha256=sha256_archivo(B.DEFAULT_PARTITIONS), split_check=split_check,
        n_train=len(tr), n_validation=len(va), n_test_reserved=len(te), prevalencia_evaluada=float(y[ev].mean()),
        escalador_ajustado_solo_con_entrenamiento=all(fuga), sin_superposicion_particiones=True,
        continuidad_validacion_p2=continuidad, contraste=contraste,
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        scipy=__import__("scipy").__version__, threadpoolctl=__import__("threadpoolctl").__version__,
        matplotlib=__import__("matplotlib").__version__, pyyaml=yaml.__version__,
        platform=platform.platform(), procesador=platform.processor() or platform.machine(),
        hilos_ajuste=1, modelos_serializados=False, robustez=rob is not None)
    (out / "bitacora.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(contraste, indent=2, ensure_ascii=False))
    return meta


def resumen(res: pd.DataFrame) -> pd.DataFrame:
    cols = METRICAS + ["AP_entrenamiento", "AP_validacion", "segundos_entrenamiento", "segundos_inferencia",
                       "perdida_final_entrenamiento"]
    rows = []
    for m, g in res.groupby("modelo", sort=False):
        for c in cols:
            v = g[c]
            rows.append(dict(modelo=m, metrica=c, particion=g.particion.iloc[0] if c in METRICAS else "ver nombre",
                             n_ejecuciones=len(v), media=v.mean(), de=v.std(ddof=1), minimo=v.min(), maximo=v.max(),
                             semilla_17=float(g.loc[g.seed == 17, c].iloc[0])))
    return pd.DataFrame(rows)


def contrastes(y, pr: pd.DataFrame, cfg: dict, out: Path) -> dict:
    h, bs = cfg["hipotesis"], cfg["bootstrap"]
    seed = h["semilla_contraste_primario"]

    def s(m, sd=seed):
        q = pr[(pr.modelo == m) & (pr.seed == sd)].sort_values("row_id")
        return q.score.to_numpy(), q.target.to_numpy()

    s_ref, yy = s(h["modelo_referencia"])
    resultado, dist = {}, {}
    for nombre, prop, tipo in [("primario_MLP16_menos_Lineal", "MLP16", "confirmatorio"),
                               ("exploratorio_RBF16_menos_Lineal", "RBF16", "exploratorio"),
                               ("exploratorio_RBF16_menos_MLP16", "RBF16", "exploratorio")]:
        ref_m = "MLP16" if nombre.endswith("MLP16") else h["modelo_referencia"]
        sr, _ = s(ref_m)
        sp, _ = s(prop)
        obs = average_precision_score(yy, sp) - average_precision_score(yy, sr)
        dlt = bootstrap_pareado(yy, sr, sp, bs["remuestreos"], bs["semilla"])
        li, ls = np.percentile(dlt, [2.5, 97.5])
        dist[nombre] = dlt
        r = dict(tipo=tipo, referencia=ref_m, propuesto=prop, semilla_modelo=seed,
                 AP_referencia=average_precision_score(yy, sr), AP_propuesto=average_precision_score(yy, sp),
                 delta_observado=obs, ic95_inferior=float(li), ic95_superior=float(ls),
                 media_bootstrap=float(dlt.mean()), proporcion_delta_menor_o_igual_0=float((dlt <= 0).mean()),
                 remuestreos=bs["remuestreos"], semilla_bootstrap=bs["semilla"])
        if tipo == "confirmatorio":
            r["umbral_practico"] = h["umbral_practico"]
            r["criterio_favorable_cumplido"] = bool(obs >= h["umbral_practico"] and li > 0)
            r["clasificacion_hipotesis"] = clasificar(obs, li, ls, h["umbral_practico"])
        resultado[nombre] = r
    # Descriptivo por semilla (no es un contraste adicional).
    por_semilla = []
    for sd in sorted(pr.seed.unique()):
        a = {m: average_precision_score(*reversed(s(m, sd))) for m in P2.MODELOS}
        por_semilla.append(dict(seed=int(sd), **{f"AP_{m}": v for m, v in a.items()},
                                delta_MLP16_menos_Lineal=a["MLP16"] - a["Lineal"],
                                delta_RBF16_menos_Lineal=a["RBF16"] - a["Lineal"],
                                mayor_AP=max(a, key=a.get)))
    ps = pd.DataFrame(por_semilla)
    ps.to_csv(out / "ap_por_semilla.csv", index=False)
    pd.DataFrame([dict(contraste=k, **v) for k, v in resultado.items()]).to_csv(out / "contraste_hipotesis.csv",
                                                                                 index=False)
    pd.DataFrame(dist).to_csv(out / "bootstrap_deltas.csv", index_label="remuestreo")
    resultado["descriptivo_5_semillas"] = dict(
        delta_medio_MLP16_menos_Lineal=float(ps.delta_MLP16_menos_Lineal.mean()),
        de_delta=float(ps.delta_MLP16_menos_Lineal.std(ddof=1)),
        semillas_con_MLP16_mayor=int((ps.delta_MLP16_menos_Lineal > 0).sum()),
        mayor_AP_por_semilla=ps.set_index("seed").mayor_AP.to_dict())
    return resultado


# --- Robustez -----------------------------------------------------------------------
def _perturbar_numericas(Xe: pd.DataFrame, sd_train: pd.Series, nivel: float, rng) -> pd.DataFrame:
    Z = Xe.copy()
    for c in B.NUM:
        Z[c] = Z[c] + rng.normal(0, nivel * sd_train[c], len(Z))
    return Z


def _perturbar_categoricas(Xe: pd.DataFrame, Xtr: pd.DataFrame, prob: float, rng) -> pd.DataFrame:
    Z = Xe.copy()
    for c in B.CAT:
        frec = Xtr[c].value_counts(normalize=True)
        mask = rng.random(len(Z)) < prob
        Z.loc[mask, c] = rng.choice(frec.index.to_numpy(), mask.sum(), p=frec.to_numpy())
    return Z


def robustez_analisis(d, X, y, tr, va, ev, nombre_ev, pr, cfg, out: Path) -> pd.DataFrame:
    """Análisis descriptivo. Ningún resultado se usa para elegir o ajustar modelos."""
    r = cfg["analisis_robustez"]
    sd = r["semilla_perturbaciones"]
    filas = []
    base = {(m, s): metricas(y[ev], g.score.to_numpy())
            for (m, s), g in pr.groupby(["modelo", "seed"], sort=False)}
    sd_train = X.iloc[tr][B.NUM].std(ddof=0)

    def reg(analisis, nivel, modelo, seed, part, yy, ss, rep=None):
        m = metricas(yy, ss)
        filas.append(dict(analisis=analisis, nivel=nivel, repeticion=rep, modelo=modelo, seed=seed, particion=part,
                          AP=m["AP"], AUC_ROC=m["AUC_ROC"], F1=m["F1"], recall=m["recall"],
                          precision=m["precision"], accuracy=m["accuracy"]))

    # 1) Umbrales descriptivos sobre las predicciones principales (el umbral oficial sigue en 0.5).
    for (m, s), g in pr.groupby(["modelo", "seed"], sort=False):
        for u in r["umbrales_descriptivos"]:
            mm = metricas(g.target.to_numpy(), g.score.to_numpy(), u)
            filas.append(dict(analisis="umbral", nivel=u, repeticion=None, modelo=m, seed=s, particion=nombre_ev,
                              AP=mm["AP"], AUC_ROC=mm["AUC_ROC"], F1=mm["F1"], recall=mm["recall"],
                              precision=mm["precision"], accuracy=mm["accuracy"]))
    # 2) Perturbaciones de entrada (modelos ya entrenados; no se reentrena).
    modelos = {}
    for m in P2.MODELOS:
        for s in B.SEEDS:
            modelos[(m, s)], _, _ = _ajustar(m, s, X, y, tr)
    for part, filas_p in [("validation", va), (nombre_ev, ev)] if nombre_ev != "validation" else [("validation", va)]:
        Xe = X.iloc[filas_p]
        for nivel in r["ruido_numerico_de"]:
            for rep in range(r["ruido_repeticiones"]):
                rng = np.random.default_rng([sd, int(nivel * 1000), rep])
                Z = _perturbar_numericas(Xe, sd_train, nivel, rng)
                for (m, s), p in modelos.items():
                    with threadpool_limits(1):
                        reg("ruido_numerico", nivel, m, s, part, y[filas_p], p.predict_proba(Z)[:, 1], rep)
        for prob in r["perturbacion_categorica_prob"]:
            for rep in range(r["ruido_repeticiones"]):
                rng = np.random.default_rng([sd, int(prob * 1000), rep, 1])
                Z = _perturbar_categoricas(Xe, X.iloc[tr], prob, rng)
                for (m, s), p in modelos.items():
                    with threadpool_limits(1):
                        reg("perturbacion_categorica", prob, m, s, part, y[filas_p], p.predict_proba(Z)[:, 1], rep)
    # 3) Menos datos de entrenamiento (submuestra estratificada que conserva el orden de P1).
    for frac in r["fracciones_entrenamiento"]:
        sub, _ = train_test_split(np.arange(len(tr)), train_size=frac, random_state=sd, stratify=d.Target.iloc[tr])
        sub_tr = tr[np.sort(sub)]
        for m in P2.MODELOS:
            for s in B.SEEDS:
                p, _, _ = _ajustar(m, s, X, y, sub_tr)
                for part, filas_p in [("validation", va), (nombre_ev, ev)][: 1 if nombre_ev == "validation" else 2]:
                    reg("fraccion_entrenamiento", frac, m, s, part, y[filas_p], _puntuar(p, X, filas_p)[0])
    # 4) Más épocas (convergencia): mismo modelo con max_iter alternativo.
    for m in P2.MODELOS:
        for s in B.SEEDS:
            p, _, conv = _ajustar(m, s, X, y, tr, max_iter=r["max_iter_alternativo"])
            for part, filas_p in [("validation", va), (nombre_ev, ev)][: 1 if nombre_ev == "validation" else 2]:
                reg(f"max_iter_{r['max_iter_alternativo']}", int(p.named_steps['rna'].n_iter_), m, s, part,
                    y[filas_p], _puntuar(p, X, filas_p)[0])
    df = pd.DataFrame(filas)
    df["AP_base"] = [base[(a, b)]["AP"] for a, b in zip(df.modelo, df.seed)]
    df["delta_AP_vs_base"] = np.where(df.particion == nombre_ev, df.AP - df.AP_base, np.nan)
    df.to_csv(out / "sensibilidad.csv", index=False)
    return df


def casos_fallo(d: pd.DataFrame, pr: pd.DataFrame, seed: int = 17, k: int = 10) -> pd.DataFrame:
    """Errores reales de la semilla 17: los FN y FP con puntuación más alejada del umbral."""
    rows = []
    q = pr[pr.seed == seed]
    errores = q.assign(error=q.target != q.prediction).pivot(index="row_id", columns="modelo", values="error")
    todos = errores.all(axis=1)
    for m, g in q.groupby("modelo", sort=False):
        fn = g[(g.target == 1) & (g.prediction == 0)].nsmallest(k, "score").assign(tipo="FN")
        fp = g[(g.target == 0) & (g.prediction == 1)].nlargest(k, "score").assign(tipo="FP")
        for _, r in pd.concat([fn, fp]).iterrows():
            fila = d.iloc[int(r.row_id)]
            rows.append(dict(modelo=m, seed=seed, tipo=r.tipo, row_id=int(r.row_id), target=int(r.target),
                             Target_original=fila.Target, score=float(r.score),
                             fallado_por_los_3_modelos=bool(todos.loc[r.row_id]),
                             **{c: fila[c] for c in B.FEATURES}))
    return pd.DataFrame(rows)


def comparar_ejecuciones(a: str | Path, b: str | Path) -> dict:
    ra, rb = pd.read_csv(Path(a) / "resultados_prueba.csv"), pd.read_csv(Path(b) / "resultados_prueba.csv")
    pa, pb = pd.read_csv(Path(a) / "predicciones.csv"), pd.read_csv(Path(b) / "predicciones.csv")
    ca, cb = pd.read_csv(Path(a) / "contraste_hipotesis.csv"), pd.read_csv(Path(b) / "contraste_hipotesis.csv")
    m = ra.merge(rb, on=["modelo", "seed"], suffixes=("_a", "_b"))
    cols = METRICAS + ["TN", "FP", "FN", "TP", "epocas", "parametros", "AP_validacion", "AP_entrenamiento"]
    out = dict(corridas=int(len(m)),
               max_abs_diff_metricas=float(max((m[f"{c}_a"] - m[f"{c}_b"]).abs().max() for c in cols)),
               max_abs_diff_score=float((pa.score - pb.score).abs().max()),
               predicciones_distintas=int((pa.prediction != pb.prediction).sum()),
               max_abs_diff_contraste=float(max((ca[c] - cb[c]).abs().max() for c in
                                                ["delta_observado", "ic95_inferior", "ic95_superior"])),
               tiempo_entrenamiento_total_s=dict(a=float(ra.segundos_entrenamiento.sum()),
                                                 b=float(rb.segundos_entrenamiento.sum())))
    sa, sb = Path(a) / "sensibilidad.csv", Path(b) / "sensibilidad.csv"
    if sa.exists() and sb.exists():
        xa, xb = pd.read_csv(sa), pd.read_csv(sb)
        out["max_abs_diff_sensibilidad_AP"] = float((xa.AP - xb.AP).abs().max()) if len(xa) == len(xb) else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="DSC409 P3: validación final en la prueba reservada.")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None, help="Carpeta de salida (por defecto resultados/p3/nueva_ejecucion).")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--ensayo", action="store_true", help="Usa validación en lugar de la prueba (depuración).")
    ap.add_argument("--sin-robustez", action="store_true")
    ap.add_argument("--oficial", action="store_true",
                    help="Exige configuración y código confirmados en Git (commit de congelamiento).")
    ap.add_argument("--referencia", default=None, help="Ejecución con la cual comparar (p. ej. resultados/p3).")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else (ENSAYO if a.ensayo else DEFAULT_OUT)
    d = B.load_data(a.data)
    run(d, out, a.config, ensayo=a.ensayo, robustez=not a.sin_robustez, exigir_congelamiento=a.oficial)
    if a.referencia and Path(a.referencia).resolve() != out.resolve():
        comp = comparar_ejecuciones(a.referencia, out)
        (out / "comparacion_con_referencia.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
