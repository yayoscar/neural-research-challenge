"""Verificaciones de integridad de P2 (Lineal, MLP16, RBF16) — DSC409.

Ejecutar desde la raíz del repositorio:  ``python -m pytest -v tests``

* Las pruebas que requieren el CSV de UCI 697 buscan ``data/data.csv`` o
  ``DSC409_DATA``; si no existe, se omiten. No se descargan datos.
* Ninguna prueba ajusta, predice ni evalúa sobre la prueba reservada.
* ``DSC409_RUN_NOTEBOOK=1`` ejecuta además el notebook P2 de inicio a fin.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auditar_evidencia as A  # noqa: E402
import baseline as B  # noqa: E402
import p2_experimento as P2  # noqa: E402

DATA = Path(os.environ.get("DSC409_DATA", ROOT / "data" / "data.csv"))
EVID = P2.EVIDENCIA
needs_data = pytest.mark.skipif(not DATA.exists(), reason=f"No se encontró el CSV de UCI 697 en {DATA}")
needs_evid = pytest.mark.skipif(not (EVID / "validacion_p2.csv").exists(), reason="Falta resultados/p2/reconstruccion")


@pytest.fixture(scope="module")
def data():
    return B.load_data(DATA)


def test_configuracion_fija_de_p2():
    assert P2.MODELOS == ["Lineal", "MLP16", "RBF16"]
    assert B.SEEDS == [17, 23, 41, 59, 71] and B.SPLIT_SEED == 2026 and B.THRESHOLD == 0.5
    p = P2.MLP_PARAMS
    assert (p["solver"], p["learning_rate_init"], p["alpha"], p["batch_size"], p["max_iter"]) == ("adam", .001, .001, 64, 300)
    assert p["activation"] == "tanh" and p["early_stopping"] is False
    assert P2.N_OCULTAS == 16 and P2.N_CENTROS == 16
    assert B.EXPECTED_SHA256 == "4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376"
    assert B.EXPECTED_SIZES == {"train": 2654, "validation": 885, "test_reserved": 885}


def test_p1_intacto_lineal_es_el_pipeline_de_p1():
    a, b = P2.build_pipeline("Lineal", 17), B.build_pipeline(17)
    assert a.named_steps["rna"].get_params() == b.named_steps["rna"].get_params()
    assert B.EVIDENCE == ROOT / "resultados" / "p1" / "reproduccion"


def test_notebook_p2_no_permite_practica_provisional_por_defecto():
    nb = json.loads((ROOT / "notebooks" / "P2_Colab_v2.1.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "PERMITIR_PRACTICA_PROVISIONAL = False" in src
    assert "PERMITIR_PRACTICA_PROVISIONAL = True" not in src


def test_el_codigo_p2_no_deserializa_modelos_ni_puntua_la_prueba():
    for f in ["p2_experimento.py", "auditar_evidencia.py", "p2_figuras.py", "generar_poc.py"]:
        txt = (ROOT / "src" / f).read_text(encoding="utf-8")
        for prohibido in ("import joblib", "joblib.load", "import pickle", "pickle.load", "from joblib", "from pickle"):
            assert prohibido not in txt, (f, prohibido)
        assert "iloc[test]" not in txt and "iloc[te]" not in txt


@needs_data
def test_hash_distinto_detiene_la_ejecucion(tmp_path, data):
    d = data.copy()
    d.loc[0, "Admission grade"] += 0.1
    with pytest.raises(P2.IntegrityError):
        P2.run(d, tmp_path / "x")
    assert not (tmp_path / "x" / "validacion_p2.csv").exists()


def test_no_se_escribe_en_originales_ni_sobre_la_evidencia(tmp_path):
    with pytest.raises(ValueError):
        P2._check_out(P2.P2 / "originales" / "x", False)
    if (EVID / "validacion_p2.csv").exists() and os.environ.get("DSC409_SOBRESCRIBIR_EVIDENCIA") != "1":
        with pytest.raises(ValueError):
            P2._check_out(EVID, False)
    with pytest.raises(ValueError):  # lo provisional solo va a resultados/p2/provisional
        P2._check_out(tmp_path / "otra", True)


@needs_data
def test_parametros_y_ajuste_solo_en_entrenamiento(data):
    tr, va, te = B.make_splits(data)
    X, y = data[B.FEATURES], (data.Target == "Dropout").astype(int).to_numpy()
    for modelo, n in P2.PARAMETROS_ESPERADOS.items():
        p = P2.build_pipeline(modelo, 17)
        p.set_params(rna__max_iter=2)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.fit(X.iloc[tr], y[tr])
        rna = p.named_steps["rna"]
        assert sum(a.size for a in rna.coefs_ + rna.intercepts_) == n
        assert p.named_steps["prep"].transform(X.iloc[tr[:1]]).shape[1] == 54
        if modelo == "RBF16":
            rbf = p.named_steps["rbf"]
            assert rbf.centros_.shape == (16, 54) and rbf.sigma_ > 0
            phi = rbf.transform(p.named_steps["prep"].transform(X.iloc[va[:5]]))
            assert phi.shape == (5, 16) and ((phi > 0) & (phi <= 1)).all()


@needs_evid
def test_evidencia_quince_corridas_sin_prueba_reservada():
    val = pd.read_csv(EVID / "validacion_p2.csv")
    pred = pd.read_csv(EVID / "predicciones_validacion_p2.csv")
    loss = pd.read_csv(EVID / "perdida_p2.csv")
    part = pd.read_csv(EVID / "particiones.csv")
    assert len(val) == 15 and len(pred) == 13275 and len(loss) == 4500
    test_ids = set(part.loc[part.partition == "test_reserved", "row_id"])
    assert len(test_ids) == 885 and not test_ids & set(pred.row_id)
    meta = json.loads((EVID / "bitacora.json").read_text(encoding="utf-8"))
    assert meta["provisional"] is False and meta["sha256_matches_registered"] is True
    assert meta["modelos_serializados"] is False


@needs_evid
def test_auditoria_de_la_evidencia_aprobada():
    rep = A.auditar(EVID, DATA if DATA.exists() else None)
    fallas = [c["prueba"] for c in rep["pruebas"] if not c["aprobada"]]
    assert not fallas, fallas


@needs_evid
def test_poc_coincide_con_la_evidencia():
    import generar_poc as G
    d = G.datos(EVID)
    val = pd.read_csv(EVID / "validacion_p2.csv")
    y = np.array(d["target"])
    for _, r in val.iterrows():
        s = np.array(d["scores"][f"{r.modelo}|{r.seed}"])
        p = (s >= 0.5).astype(int)
        assert int(((p == 1) & (y == 1)).sum()) == r.TP and int(((p == 1) & (y == 0)).sum()) == r.FP
    html = (ROOT / "poc" / "PoC_P2_Equipo007_v2.html").read_text(encoding="utf-8")
    assert "no un sistema validado" in html and "umbral científico oficial es 0.5" in html
    assert "http://" not in html and "<script src" not in html


@pytest.mark.skipif(os.environ.get("DSC409_RUN_NOTEBOOK") != "1",
                    reason="Ejecución del notebook: definir DSC409_RUN_NOTEBOOK=1")
def test_notebook_p2_se_ejecuta_y_reproduce_la_evidencia(tmp_path, monkeypatch):
    import nbformat
    from nbclient import NotebookClient
    out = tmp_path / "salida"
    monkeypatch.setenv("DSC409_OUT", str(out))
    nb = nbformat.read(ROOT / "notebooks" / "P2_Colab_v2.1.ipynb", as_version=4)
    nb.cells = [c for c in nb.cells if "make_archive" not in "".join(c.source)]  # sin zip
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    assert (out / "auditoria" / "auditoria_integridad.json").exists()
    c = P2.comparar_ejecuciones(EVID, out)
    assert c["max_abs_diff_metricas"] == 0.0 and c["predicciones_distintas"] == 0
