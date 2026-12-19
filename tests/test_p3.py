"""Verificaciones de P3 (validación final en la prueba reservada) — DSC409.

Ejecutar desde la raíz del repositorio:  ``python -m pytest -v tests``

* Las pruebas con datos buscan ``data/data.csv`` o ``DSC409_DATA``; si no existe, se omiten.
* Las pruebas de evidencia leen ``resultados/p3/`` sin reentrenar.
* ``DSC409_RUN_NOTEBOOK=1`` ejecuta además el notebook P3 de inicio a fin.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baseline as B  # noqa: E402
import p2_experimento as P2  # noqa: E402
import p3_validacion as P3  # noqa: E402

DATA = Path(os.environ.get("DSC409_DATA", ROOT / "data" / "data.csv"))
EVID = P3.EVIDENCIA
needs_data = pytest.mark.skipif(not DATA.exists(), reason=f"No se encontró el CSV de UCI 697 en {DATA}")
needs_evid = pytest.mark.skipif(not (EVID / "resultados_prueba.csv").exists(), reason="Falta resultados/p3")
needs_git = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="Sin historial Git (p. ej. ZIP)")

# SHA-256 de evidencias históricas de P1 y P2 que P3 no debe modificar.
EVIDENCIA_HISTORICA = {
    "resultados/p1/particiones_congeladas.csv": "55c4cf06316dc5e2ae59b3e951fc160561b903c350b850fb930362b3ec438523",
    "resultados/p1/reproduccion/validacion.csv": "c01c8da2142fd05af129ae300792add86c2be304654c9e29d7eb30108048fc0a",
    "resultados/p1/reproduccion/predicciones_validacion.csv":
        "8c61bbd429bc7cf0cf116a5a0a70c6a9b30b4931dd2493c0aa09f6b994fbe6e9",
    "resultados/p2/reconstruccion/validacion_p2.csv": "a4b3167c475bcb4eb4ea88093a7d19dd78a612b8b37007425cb3734034183502",
    "resultados/p2/reconstruccion/predicciones_validacion_p2.csv":
        "4b4eb6e42bc13cf25275300d2a2635c5cc1779fdad2cd915601cb0e69b23e057",
    "resultados/p2/reproduccion/validacion_p2.csv": "986a996e004e423d42dc8c1d927dd760490346a8c1728665c5c3e18eb15ac896",
}


@pytest.fixture(scope="module")
def data():
    return B.load_data(DATA)


@pytest.fixture(scope="module")
def frozen():
    return pd.read_csv(B.DEFAULT_PARTITIONS)


# --- Configuración congelada ---------------------------------------------------------
def test_configuracion_congelada_coincide_con_el_codigo():
    cfg = P3.cargar_config()
    P3.verificar_config(cfg)
    assert cfg["metricas"]["principal"].startswith("AP")
    assert cfg["hipotesis"]["modelo_propuesto"] == "MLP16"  # no se cambia por el ganador
    assert cfg["bootstrap"]["remuestreos"] == 2000 and cfg["bootstrap"]["semilla"] == 2027


def test_configuracion_alterada_detiene_la_evaluacion(tmp_path):
    cfg = P3.cargar_config()
    cfg["hipotesis"]["modelo_propuesto"] = "RBF16"
    with pytest.raises(P3.IntegrityError):
        P3.verificar_config(cfg)


def test_regla_de_clasificacion():
    assert P3.clasificar(0.03, 0.001, 0.06, 0.02) == "respaldada"
    assert P3.clasificar(0.03, -0.001, 0.06, 0.02) == "inconclusa"
    assert P3.clasificar(0.01, 0.001, 0.03, 0.02) == "inconclusa"
    assert P3.clasificar(-0.03, -0.06, -0.001, 0.02) == "refutada"


def test_evidencia_historica_de_p1_y_p2_sin_cambios():
    for f, h in EVIDENCIA_HISTORICA.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f


@needs_git
@needs_evid
def test_protocolo_congelado_antes_de_los_resultados():
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if g("rev-parse", "--is-shallow-repository") == "true":
        pytest.skip("Clon superficial: historial incompleto")
    congel = g("log", "--diff-filter=A", "--format=%H", "--", "config/p3_config.yaml").splitlines()[-1]
    resultados = g("log", "--diff-filter=A", "--format=%H", "--", "resultados/p3/resultados_prueba.csv").splitlines()[-1]
    assert congel != resultados
    assert subprocess.run(["git", "merge-base", "--is-ancestor", congel, resultados], cwd=ROOT).returncode == 0
    meta = json.loads((EVID / "bitacora.json").read_text(encoding="utf-8"))
    assert meta["git"]["config_y_codigo_sin_cambios_locales"] is True
    assert subprocess.run(["git", "merge-base", "--is-ancestor", congel, meta["git"]["commit"]],
                          cwd=ROOT).returncode == 0


# --- Integridad y fuga -----------------------------------------------------------------
@needs_data
def test_hash_distinto_detiene_p3(tmp_path, data):
    d = data.copy()
    d.loc[0, "Admission grade"] += 0.1
    with pytest.raises(B.IntegrityError):
        P3.run(d, tmp_path / "x", robustez=False)
    assert not (tmp_path / "x" / "resultados_prueba.csv").exists()


def test_no_sobrescribe_evidencia_ni_ensaya_fuera_de_su_carpeta(tmp_path):
    with pytest.raises(ValueError):
        P3._check_out(tmp_path / "x", ensayo=True)
    if (EVID / "resultados_prueba.csv").exists():
        with pytest.raises(ValueError):
            P3._check_out(EVID, ensayo=False)


@needs_data
def test_preprocesamiento_ajustado_solo_con_entrenamiento(data):
    X, y = data[B.FEATURES], (data.Target == "Dropout").astype(int).to_numpy()
    tr, va, te = B.make_splits(data)
    p, _, _ = P3._ajustar("MLP16", 17, X, y, tr)
    sc = p.named_steps["prep"].named_transformers_["num"]
    assert np.allclose(sc.mean_, X.iloc[tr][B.NUM].mean().to_numpy())
    assert not np.allclose(sc.mean_, X[B.NUM].mean().to_numpy())
    assert not set(tr) & set(te) and not set(va) & set(te)


# --- Evidencia de P3 -------------------------------------------------------------------
@needs_evid
def test_predicciones_solo_de_la_prueba_reservada(frozen):
    pr = pd.read_csv(EVID / "predicciones.csv")
    test_ids = set(frozen.loc[frozen.partition == "test_reserved", "row_id"])
    assert len(pr) == 15 * 885 and set(pr.row_id) == test_ids
    assert (pr.groupby(["modelo", "seed"]).row_id.nunique() == 885).all()
    assert set(pr.particion) == {"test_reserved"}


@needs_evid
def test_metricas_recalculadas_desde_predicciones():
    res = pd.read_csv(EVID / "resultados_prueba.csv")
    pr = pd.read_csv(EVID / "predicciones.csv")
    assert len(res) == 15 and set(res.modelo) == set(P2.MODELOS) and set(res.seed) == set(B.SEEDS)
    for _, r in res.iterrows():
        g = pr[(pr.modelo == r.modelo) & (pr.seed == r.seed)]
        assert ((g.score >= 0.5).astype(int) == g.prediction).all()
        assert abs(average_precision_score(g.target, g.score) - r.AP) < 1e-12
        assert abs(roc_auc_score(g.target, g.score) - r.AUC_ROC) < 1e-12
        assert abs(f1_score(g.target, g.prediction) - r.F1) < 1e-12
        assert list(confusion_matrix(g.target, g.prediction).ravel()) == [r.TN, r.FP, r.FN, r.TP]
        assert r.parametros == P2.PARAMETROS_ESPERADOS[r.modelo]


@needs_evid
def test_contraste_reproducible_desde_predicciones():
    pr = pd.read_csv(EVID / "predicciones.csv")
    con = pd.read_csv(EVID / "contraste_hipotesis.csv").set_index("contraste")
    q = {m: pr[(pr.modelo == m) & (pr.seed == 17)].sort_values("row_id") for m in P2.MODELOS}
    y = q["Lineal"].target.to_numpy()
    d = P3.bootstrap_pareado(y, q["Lineal"].score.to_numpy(), q["MLP16"].score.to_numpy(), 2000, 2027)
    c = con.loc["primario_MLP16_menos_Lineal"]
    assert np.isclose(np.percentile(d, 2.5), c.ic95_inferior, atol=1e-15)
    assert np.isclose(np.percentile(d, 97.5), c.ic95_superior, atol=1e-15)
    assert c.clasificacion_hipotesis == P3.clasificar(c.delta_observado, c.ic95_inferior, c.ic95_superior, 0.02)
    boot = pd.read_csv(EVID / "bootstrap_deltas.csv")
    assert np.allclose(boot["primario_MLP16_menos_Lineal"].to_numpy(), d, atol=0)


@needs_evid
def test_bitacora_y_continuidad_con_p2():
    meta = json.loads((EVID / "bitacora.json").read_text(encoding="utf-8"))
    assert meta["sha256_matches_registered"] and meta["particion_evaluada"] == "test_reserved"
    assert meta["ensayo_con_validacion"] is False and meta["escalador_ajustado_solo_con_entrenamiento"]
    assert meta["continuidad_validacion_p2"]["max_abs_diff_score_validacion"] < 1e-12
    assert meta["config_sha256"] == P3.sha256_archivo(P3.CONFIG)


@needs_evid
def test_casos_de_fallo_son_errores_reales():
    f = pd.read_csv(EVID / "casos_fallo.csv")
    pr = pd.read_csv(EVID / "predicciones.csv").set_index(["modelo", "seed", "row_id"])
    for _, r in f.iterrows():
        p = pr.loc[(r.modelo, r.seed, r.row_id)]
        assert p.target != p.prediction and r.tipo == ("FN" if p.target == 1 else "FP")


@needs_evid
def test_sensibilidad_separada_y_completa():
    s = pd.read_csv(EVID / "sensibilidad.csv")
    assert {"ruido_numerico", "perturbacion_categorica", "fraccion_entrenamiento", "umbral"} <= set(s.analisis)
    assert set(s.particion) == {"validation", "test_reserved"}


def test_figuras_png_y_pdf():
    figs = ROOT / "figuras" / "p3"
    if not figs.exists():
        pytest.skip("Sin figuras")
    png = sorted(p.stem for p in figs.glob("*.png"))
    assert len(png) >= 9 and png == sorted(p.stem for p in figs.glob("*.pdf"))


def test_codigo_p3_no_deserializa_modelos():
    for f in ["p3_validacion.py", "p3_figuras.py"]:
        txt = (ROOT / "src" / f).read_text(encoding="utf-8")
        for prohibido in ("import joblib", "joblib.load", "import pickle", "pickle.load"):
            assert prohibido not in txt, (f, prohibido)


@pytest.mark.skipif(os.environ.get("DSC409_RUN_NOTEBOOK") != "1",
                    reason="Ejecución del notebook: definir DSC409_RUN_NOTEBOOK=1")
def test_notebook_p3_se_ejecuta_y_reproduce_la_evidencia(tmp_path, monkeypatch):
    import nbformat
    from nbclient import NotebookClient
    out = tmp_path / "salida"
    monkeypatch.setenv("DSC409_OUT", str(out))
    nb = nbformat.read(ROOT / "notebooks" / "P3_validacion_final_v3.0.ipynb", as_version=4)
    nb.cells = [c for c in nb.cells if "make_archive" not in "".join(c.source)]
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    c = P3.comparar_ejecuciones(EVID, out)
    assert c["max_abs_diff_metricas"] == 0.0 and c["predicciones_distintas"] == 0
    assert c["max_abs_diff_contraste"] == 0.0
