"""DSC409 P2 — Auditoría de las evidencias experimentales (15 corridas).

Lee una carpeta de evidencias de ``p2_experimento.py`` y comprueba, sin
reentrenar ni deserializar modelos:

1. archivos esperados y ausencia de modelos serializados (``.joblib``/``.pkl``);
2. hash SHA-256 normalizado registrado y, si se indica ``--data``, recalculado;
3. tamaños de partición y correspondencia fila por fila con las particiones
   congeladas de P1 (``resultados/p1/particiones_congeladas.csv``);
4. 15 corridas, 885 predicciones cada una (13,275), solo filas de validación
   (ninguna de entrenamiento ni de la prueba reservada) y etiquetas coherentes;
5. métricas y matrices de confusión recalculadas desde las predicciones;
6. 4,500 registros de pérdida (15 × 300), finitos y coherentes con las épocas;
7. advertencias de convergencia y número de parámetros por arquitectura;
8. correspondencia del modelo lineal con la evidencia de P1;
9. diferencias con las cifras declaradas en el manuscrito P2 v2.1 (informativas).

Origen: script reconstruido con asistencia de IA el 2026-12-18 (el original del
equipo no se conservó). Escribe ``auditoria_integridad.json`` y ``auditoria.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline as B  # noqa: E402
import p2_experimento as P2  # noqa: E402

TOL = 1e-12
P1_EVIDENCIA = B.EVIDENCE
# Cifras declaradas en el manuscrito P2 v2.1 (Tablas V–VII). Se usan solo como
# referencia para informar diferencias; nunca para ajustar nada.
REFERENCIA_MANUSCRITO = {
    "medias": {
        "Lineal": dict(AP=.5593, F1=.4518, recall=.3577, precision=.6129, accuracy=.7214),
        "MLP16": dict(AP=.5285, F1=.4437, recall=.3613, precision=.5763, accuracy=.7096),
        "RBF16": dict(AP=.4379, F1=.2469, recall=.1620, precision=.5212, accuracy=.6834),
    },
    "de": {
        "Lineal": dict(AP=.0002, F1=.0020, recall=.0019, precision=.0075, accuracy=.0022),
        "MLP16": dict(AP=.0078, F1=.0186, recall=.0236, precision=.0184, accuracy=.0068),
        "RBF16": dict(AP=.0089, F1=.0204, recall=.0165, precision=.0185, accuracy=.0039),
    },
    "ap_por_semilla": {
        "Lineal": {17: .5594, 23: .5594, 41: .5589, 59: .5595, 71: .5593},
        "MLP16": {17: .5271, 23: .5327, 41: .5320, 59: .5156, 71: .5352},
        "RBF16": {17: .4512, 23: .4272, 41: .4411, 59: .4348, 71: .4352},
    },
    "confusion_semilla_17": {  # VN, FP, FN, VP
        "Lineal": (538, 63, 182, 102), "MLP16": (526, 75, 175, 109), "RBF16": (555, 46, 231, 53),
    },
    "perdida_final_media": {"Lineal": .5420, "MLP16": .4845},
    "sigma_rbf_rango": (2.3822, 2.4847),
}


def _metricas(y, s):
    pr = (s >= B.THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(AP=average_precision_score(y, s), F1=f1_score(y, pr, zero_division=0),
                recall=recall_score(y, pr, zero_division=0), precision=precision_score(y, pr, zero_division=0),
                accuracy=accuracy_score(y, pr), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def auditar(evidencia: str | Path, data: str | Path | None = None,
            particiones: str | Path = B.DEFAULT_PARTITIONS, p1: str | Path = P1_EVIDENCIA) -> dict:
    ev = Path(evidencia)
    checks: list[dict] = []

    def check(nombre, ok, **detalle):
        checks.append(dict(prueba=nombre, aprobada=bool(ok), **detalle))
        return ok

    # 1. Archivos
    req = ["bitacora.json", "validacion_p2.csv", "predicciones_validacion_p2.csv", "perdida_p2.csv",
           "particiones.csv"]
    faltan = [f for f in req if not (ev / f).exists()]
    check("archivos_presentes", not faltan, faltantes=faltan)
    if faltan:
        return _cerrar(ev, checks, {})
    serializados = sorted(str(p.relative_to(ev)) for p in ev.rglob("*") if p.suffix in {".joblib", ".pkl", ".pickle"})
    check("sin_modelos_serializados", not serializados, archivos=serializados)

    meta = json.loads((ev / "bitacora.json").read_text(encoding="utf-8"))
    val = pd.read_csv(ev / "validacion_p2.csv")
    pred = pd.read_csv(ev / "predicciones_validacion_p2.csv")
    loss = pd.read_csv(ev / "perdida_p2.csv")
    parts_ev = pd.read_csv(ev / "particiones.csv")
    frozen = pd.read_csv(particiones)

    # 2. Hash
    check("hash_registrado_coincide", meta.get("sha256_normalized_csv") == B.EXPECTED_SHA256,
          registrado=meta.get("sha256_normalized_csv"), esperado=B.EXPECTED_SHA256)
    check("ejecucion_no_provisional", meta.get("provisional") is False, provisional=meta.get("provisional"))
    d = None
    if data:
        d = B.load_data(data)
        fp = B.fingerprint(d)
        check("hash_recalculado_coincide", fp == B.EXPECTED_SHA256, recalculado=fp)
        check("registros_y_etiquetas", len(d) == B.EXPECTED_ROWS and
              d.Target.value_counts().to_dict() == B.EXPECTED_LABELS and len(B.FEATURES) == 7,
              registros=len(d), variables=len(B.FEATURES))

    # 3. Particiones
    sizes = frozen.partition.value_counts().to_dict()
    check("tamanos_particion", sizes == B.EXPECTED_SIZES and
          (meta["n_train"], meta["n_validation"], meta["n_test_reserved"]) == (2654, 885, 885), tamanos=sizes)
    same = parts_ev.sort_values("row_id").reset_index(drop=True).equals(frozen.sort_values("row_id").reset_index(drop=True))
    check("particiones_identicas_a_p1", same, filas=len(frozen))
    if d is not None:
        tr, va, te = B.make_splits(d)
        try:
            B.check_against_original(tr, va, te, particiones)
            check("particiones_reconstruidas_desde_datos", True)
        except B.IntegrityError as e:
            check("particiones_reconstruidas_desde_datos", False, error=str(e))

    # 4. Predicciones
    ids_val = set(frozen.loc[frozen.partition == "validation", "row_id"])
    ids_test = set(frozen.loc[frozen.partition == "test_reserved", "row_id"])
    ids_train = set(frozen.loc[frozen.partition == "train", "row_id"])
    grupos = pred.groupby(["modelo", "seed"])
    esperados = {(m, s) for m in P2.MODELOS for s in B.SEEDS}
    check("quince_corridas", set(grupos.groups) == esperados and len(val) == 15, corridas=len(grupos))
    check("predicciones_13275", len(pred) == 13275 and grupos.size().eq(885).all(), filas=len(pred))
    check("sin_predicciones_en_prueba_reservada", not (set(pred.row_id) & ids_test),
          filas_prueba=len(set(pred.row_id) & ids_test))
    check("sin_predicciones_en_entrenamiento", not (set(pred.row_id) & ids_train))
    check("predicciones_cubren_validacion", all(set(g.row_id) == ids_val for _, g in grupos))
    orden = [tuple(g.row_id) for _, g in grupos]
    check("mismo_orden_de_filas_en_las_15", len(set(orden)) == 1)
    tg = pred.groupby("row_id").target.nunique().max() == 1
    if d is not None:
        y = (d.Target == "Dropout").astype(int).to_numpy()
        tg = tg and bool((pred.target.to_numpy() == y[pred.row_id.to_numpy()]).all())
    check("etiquetas_coherentes", tg, positivos=int(pred[pred.modelo == "Lineal"].groupby("seed").target.sum().iloc[0]))
    check("umbral_05_coherente", bool((pred.prediction == (pred.score >= B.THRESHOLD).astype(int)).all()))
    check("puntuaciones_en_0_1", bool(pred.score.between(0, 1).all() and np.isfinite(pred.score).all()))

    # 5. Métricas recalculadas
    max_diff, conf_ok = 0.0, True
    for (m, s), g in grupos:
        r = _metricas(g.target.to_numpy(), g.score.to_numpy())
        row = val[(val.modelo == m) & (val.seed == s)].iloc[0]
        max_diff = max(max_diff, *(abs(r[c] - row[c]) for c in B.METRICS))
        conf_ok &= all(int(row[c]) == r[c] for c in ["TN", "FP", "FN", "TP"]) and \
            int(row.TN + row.FP + row.FN + row.TP) == 885 and int(row.FN + row.TP) == 284
    check("metricas_reproducidas_desde_predicciones", max_diff <= TOL, max_abs_diff=max_diff, tolerancia=TOL)
    check("matrices_de_confusion_consistentes", conf_ok)

    # 6. Pérdida
    lg = loss.groupby(["modelo", "seed"])
    ep = val.set_index(["modelo", "seed"]).epochs
    check("registros_de_perdida_4500", len(loss) == 4500 and set(lg.groups) == esperados, filas=len(loss))
    check("perdida_coherente_con_epocas", all(len(g) == ep[k] and (g.epoch.to_numpy() == np.arange(1, len(g) + 1)).all()
                                              for k, g in lg))
    check("perdida_finita_positiva", bool(np.isfinite(loss.loss).all() and (loss.loss > 0).all()))
    last = lg.loss.last()
    check("perdida_final_registrada", bool(np.allclose(last.sort_index().to_numpy(),
                                                       val.set_index(["modelo", "seed"]).final_train_loss.sort_index().to_numpy(),
                                                       rtol=0, atol=TOL)))

    # 7. Convergencia y complejidad
    n_av = int(val.convergence_warning.sum())
    check("advertencias_de_convergencia_registradas", n_av == len(val) and (val.epochs == 300).all(),
          advertencias=n_av, epocas=sorted(val.epochs.unique().tolist()),
          nota="Las 15 corridas agotan 300 épocas con ConvergenceWarning; se informa, no se corrige.")
    par = val.groupby("modelo").parameters.unique().apply(list).to_dict()
    cc = val.groupby("modelo").center_coordinates.unique().apply(list).to_dict()
    check("parametros_por_arquitectura", all(par[m] == [P2.PARAMETROS_ESPERADOS[m]] for m in P2.MODELOS) and
          all(cc[m] == [P2.COORDENADAS_CENTROS_ESPERADAS[m]] for m in P2.MODELOS) and (val.n_inputs == 54).all(),
          parametros={k: [int(x) for x in v] for k, v in par.items()},
          coordenadas_centros={k: [int(x) for x in v] for k, v in cc.items()})

    # 8. Continuidad con P1
    p1 = Path(p1)
    extra = {}
    if (p1 / "validacion.csv").exists():
        v1 = pd.read_csv(p1 / "validacion.csv").set_index("seed")
        lin = val[val.modelo == "Lineal"].set_index("seed")
        dm = float(max((lin[c] - v1.loc[lin.index, c]).abs().max() for c in B.METRICS))
        dc = bool(all((lin[c] == v1.loc[lin.index, c]).all() for c in ["TN", "FP", "FN", "TP", "epochs", "parameters"]))
        p1p = pd.read_csv(p1 / "predicciones_validacion.csv")
        l17 = pred[(pred.modelo == "Lineal") & (pred.seed == 17)].reset_index(drop=True)
        ids_ok = bool((p1p.row_id.to_numpy() == l17.row_id.to_numpy()).all())
        ds = float((p1p.score - l17.score).abs().max()) if ids_ok else None
        check("lineal_coincide_con_p1", dm <= 1e-9 and dc and ids_ok and ds is not None and ds <= 1e-9,
              max_abs_diff_metricas=dm, max_abs_diff_score_semilla_17=ds, mismas_filas_y_orden=ids_ok)

    # 9. Cifras declaradas en el manuscrito (informativo, no condiciona la aprobación)
    R = REFERENCIA_MANUSCRITO
    res = P2.resumen(val).set_index(["modelo", "metrica"])
    comp = []
    for m in P2.MODELOS:
        for c in B.METRICS:
            comp.append(dict(tabla="V (media)", modelo=m, metrica=c, declarado=R["medias"][m][c],
                             observado=float(res.at[(m, c), "media"])))
            comp.append(dict(tabla="V (DE)", modelo=m, metrica=c, declarado=R["de"][m][c],
                             observado=float(res.at[(m, c), "de"])))
        for s, v in R["ap_por_semilla"][m].items():
            comp.append(dict(tabla="VI (AP)", modelo=m, metrica=f"AP semilla {s}", declarado=v,
                             observado=float(val[(val.modelo == m) & (val.seed == s)].AP.iloc[0])))
        r17 = val[(val.modelo == m) & (val.seed == 17)].iloc[0]
        for c, v in zip(["TN", "FP", "FN", "TP"], R["confusion_semilla_17"][m]):
            comp.append(dict(tabla="VII", modelo=m, metrica=c, declarado=v, observado=int(r17[c])))
    for m, v in R["perdida_final_media"].items():
        comp.append(dict(tabla="texto VI", modelo=m, metrica="pérdida final media", declarado=v,
                         observado=float(val[val.modelo == m].final_train_loss.mean())))
    sig = val[val.modelo == "RBF16"].sigma
    comp.append(dict(tabla="texto III-C", modelo="RBF16", metrica="σ mínima", declarado=R["sigma_rbf_rango"][0],
                     observado=float(sig.min())))
    comp.append(dict(tabla="texto III-C", modelo="RBF16", metrica="σ máxima", declarado=R["sigma_rbf_rango"][1],
                     observado=float(sig.max())))
    cdf = pd.DataFrame(comp)
    cdf["diferencia"] = cdf.observado - cdf.declarado
    cdf["coincide_al_redondeo"] = [abs(o - dcl) <= (0 if float(dcl).is_integer() and t == "VII" else 5e-5 + 1e-12)
                                   for o, dcl, t in zip(cdf.observado, cdf.declarado, cdf.tabla)]
    extra["comparacion_manuscrito"] = dict(
        cifras=len(cdf), coinciden=int(cdf.coincide_al_redondeo.sum()),
        max_abs_diferencia=float(cdf.diferencia.abs().max()),
        nota="Informativo. Las cifras declaradas provienen del manuscrito; esta comparación no ajusta nada.")
    return _cerrar(ev, checks, extra, cdf)


def _cerrar(ev, checks, extra, cdf=None) -> dict:
    return dict(evidencia=str(ev), fecha_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                aprobada=all(c["aprobada"] for c in checks), pruebas=checks,
                **extra, _comparacion=cdf)


def escribir(rep: dict, salida: str | Path):
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    cdf = rep.pop("_comparacion", None)
    if cdf is not None:
        cdf.to_csv(out / "comparacion_manuscrito.csv", index=False)
    (out / "auditoria_integridad.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    lines = [f"# Auditoría de evidencias P2 — `{rep['evidencia']}`", "",
             f"Fecha (UTC): {rep['fecha_utc']}  ", f"Resultado global: **{'APROBADA' if rep['aprobada'] else 'NO APROBADA'}** "
             f"({sum(c['aprobada'] for c in rep['pruebas'])}/{len(rep['pruebas'])} pruebas)", "",
             "| Prueba | Resultado |", "|---|---|"]
    lines += [f"| `{c['prueba']}` | {'✔' if c['aprobada'] else '✘'} |" for c in rep["pruebas"]]
    if "comparacion_manuscrito" in rep:
        c = rep["comparacion_manuscrito"]
        lines += ["", f"Comparación informativa con el manuscrito P2 v2.1: {c['coinciden']}/{c['cifras']} cifras coinciden "
                  f"al redondeo publicado (máx. |Δ| = {c['max_abs_diferencia']:.2e}). Detalle: `comparacion_manuscrito.csv`."]
    (out / "auditoria.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Auditoría de las 15 corridas de P2 (sin reentrenar).")
    ap.add_argument("--evidencia", default=str(P2.EVIDENCIA))
    ap.add_argument("--data", default=None, help="CSV de UCI 697 para recalcular el hash (opcional).")
    ap.add_argument("--salida", default=None, help="Carpeta del informe (por defecto resultados/p2/auditorias/<nombre>).")
    a = ap.parse_args(argv)
    rep = auditar(a.evidencia, a.data)
    salida = a.salida or (P2.P2 / "auditorias" / Path(a.evidencia).name)
    escribir(rep, salida)
    for c in rep["pruebas"]:
        print(("OK   " if c["aprobada"] else "FALLA"), c["prueba"])
    if "comparacion_manuscrito" in rep:
        print("Manuscrito:", rep["comparacion_manuscrito"])
    print("AUDITORÍA", "APROBADA" if rep["aprobada"] else "NO APROBADA")
    sys.exit(0 if rep["aprobada"] else 1)


if __name__ == "__main__":
    main()
