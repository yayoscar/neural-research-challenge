"""Verificaciones esenciales de integridad experimental — DSC409 P1.

Ejecutar desde la raíz del repositorio:  ``python -m pytest -v tests``

* Las pruebas que requieren el CSV de UCI 697 buscan ``data/data.csv`` o la ruta
  indicada en la variable de entorno ``DSC409_DATA``; si no existe, se omiten
  (``skipped``) con el motivo indicado. No se descargan datos.
* Ninguna prueba evalúa el desempeño del modelo sobre la prueba reservada.
* La ejecución completa del notebook se comprueba con ``DSC409_RUN_NOTEBOOK=1``.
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
import baseline as B  # noqa: E402

RESULTS = ROOT / "resultados" / "p1" / "reproduccion"
FROZEN = B.DEFAULT_PARTITIONS
DATA = Path(os.environ.get("DSC409_DATA", ROOT / "data" / "data.csv"))

needs_data = pytest.mark.skipif(not DATA.exists(), reason=f"No se encontró el CSV de UCI 697 en {DATA}")
needs_results = pytest.mark.skipif(not (RESULTS / "validacion.csv").exists(),
                                   reason="No hay resultados generados en resultados/p1/reproduccion")


@pytest.fixture(scope="module")
def data():
    return B.load_data(DATA)


@pytest.fixture(scope="module")
def splits(data):
    return B.make_splits(data)


# --- Datos ----------------------------------------------------------------------
@needs_data
def test_tamano_y_esquema(data):
    assert len(data) == 4424
    assert data.shape[1] == 37, "36 predictores + Target"
    assert set(B.FEATURES) <= set(data.columns)
    assert len(B.FEATURES) == 7 and "Target" not in B.FEATURES
    assert data.Target.value_counts().to_dict() == B.EXPECTED_LABELS
    assert not data[B.FEATURES + ["Target"]].isna().any().any()


@needs_data
def test_hash_sha256_normalizado(data):
    assert B.fingerprint(data) == B.EXPECTED_SHA256


# --- Particiones -------------------------------------------------------------------
@needs_data
def test_particiones_tamanos_disjuntas_exhaustivas(splits):
    tr, va, te = splits
    assert (len(tr), len(va), len(te)) == (2654, 885, 885)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert set(tr) | set(va) | set(te) == set(range(4424))
    assert len(set(tr)) == len(tr) and len(set(va)) == len(va) and len(set(te)) == len(te)


@needs_data
def test_estratificacion_por_tres_etiquetas(data, splits):
    full = data.Target.value_counts(normalize=True)
    for part in splits:
        prop = data.Target.iloc[part].value_counts(normalize=True)
        assert (prop - full).abs().max() < 0.005


@needs_data
@pytest.mark.skipif(not FROZEN.exists(), reason="No existe resultados/p1/particiones_congeladas.csv")
def test_correspondencia_exacta_con_particiones_congeladas(splits):
    info = B.check_against_original(*splits, FROZEN)
    assert info["membership_matches_original"] is True
    frozen = pd.read_csv(FROZEN)
    assert frozen.partition.value_counts().to_dict() == B.EXPECTED_SIZES
    assert frozen.row_id.is_unique and frozen.row_id.is_monotonic_increasing


@needs_data
def test_discrepancia_de_particiones_detiene_el_entrenamiento(tmp_path, splits):
    tr, va, te = splits
    bad = B.splits_frame(tr, va, te)
    i = bad.index[bad.partition == "train"][0]
    j = bad.index[bad.partition == "validation"][0]
    bad.loc[i, "partition"], bad.loc[j, "partition"] = "validation", "train"
    bad.to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(B.IntegrityError):
        B.check_against_original(tr, va, te, tmp_path / "p.csv")


# --- Flujo: ajuste solo con entrenamiento, predicción solo con validación ----------------
@needs_data
def test_ajuste_solo_entrenamiento_y_prediccion_solo_validacion(tmp_path, monkeypatch, data, splits):
    tr, va, te = splits
    calls = {"fit": [], "predict": []}
    real = B.build_pipeline

    def spy(seed):
        p = real(seed)
        fit, proba = p.fit, p.predict_proba

        def fit_spy(X, y):
            calls["fit"].append(X.index.to_numpy().copy())
            return fit(X, y)

        def proba_spy(X):
            calls["predict"].append(X.index.to_numpy().copy())
            return proba(X)
        p.fit, p.predict_proba = fit_spy, proba_spy
        return p

    monkeypatch.setattr(B, "build_pipeline", spy)
    monkeypatch.setattr(B, "SEEDS", [17])
    B.run(data, tmp_path / "run", original_partitions=None, allow_unverified=True, smoke=True)
    assert len(calls["fit"]) == 1 and len(calls["predict"]) == 1
    np.testing.assert_array_equal(calls["fit"][0], tr)       # orden de entrenamiento original
    np.testing.assert_array_equal(calls["predict"][0], va)
    assert not set(calls["fit"][0]) & set(te) and not set(calls["predict"][0]) & set(te)


@needs_data
def test_preprocesamiento_ajustado_solo_con_entrenamiento(data, splits):
    tr, va, te = splits
    p = B.build_pipeline(17)
    p.named_steps["prep"].fit(data[B.FEATURES].iloc[tr])
    scaler = p.named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, data[B.NUM].iloc[tr].mean().to_numpy())
    assert not np.allclose(scaler.mean_, data[B.NUM].mean().to_numpy())


def test_configuracion_del_protocolo():
    m = B.build_pipeline(17).named_steps["rna"]
    assert m.hidden_layer_sizes == () and m.solver == "adam" and m.alpha == 0.001
    assert m.batch_size == 64 and m.learning_rate_init == 0.001 and m.max_iter == 300
    assert m.tol == 1e-5 and m.n_iter_no_change == 20 and m.early_stopping is False
    assert B.SEEDS == [17, 23, 41, 59, 71] and B.SPLIT_SEED == 2026 and B.THRESHOLD == 0.5


def test_el_codigo_no_puntua_la_prueba_reservada():
    src = (ROOT / "src" / "baseline.py").read_text(encoding="utf-8")
    assert "X.iloc[test]" not in src and "y[test]" not in src


# --- Evidencias generadas --------------------------------------------------------------
@needs_results
def test_predicciones_corresponden_a_validacion():
    p = pd.read_csv(RESULTS / "predicciones_validacion.csv")
    parts = pd.read_csv(RESULTS / "particiones.csv").set_index("row_id").partition
    assert len(p) == 885 and p.row_id.is_unique
    assert (parts.loc[p.row_id] == "validation").all()
    assert set(p.target) <= {0, 1} and int(p.target.sum()) == 284


@needs_results
@needs_data
def test_ids_y_etiquetas_coinciden_con_el_dataset(data):
    p = pd.read_csv(RESULTS / "predicciones_validacion.csv")
    y = (data.Target == "Dropout").astype(int).to_numpy()
    np.testing.assert_array_equal(p.target.to_numpy(), y[p.row_id.to_numpy()])


@needs_results
def test_umbral_y_recalculo_de_metricas():
    r = B.recompute_from_predictions(RESULTS / "predicciones_validacion.csv")
    assert r["threshold_consistent"]
    v = pd.read_csv(RESULTS / "validacion.csv").set_index("seed").loc[17]
    for k in B.METRICS:
        assert r[k] == pytest.approx(v[k], abs=1e-12), k
    for k in ["TN", "FP", "FN", "TP"]:
        assert r[k] == v[k]


@needs_results
def test_consistencia_de_validacion_csv():
    v = pd.read_csv(RESULTS / "validacion.csv")
    assert v.seed.tolist() == [17, 23, 41, 59, 71]
    assert ((v.TN + v.FP + v.FN + v.TP) == 885).all() and ((v.TP + v.FN) == 284).all()
    assert np.allclose(v.recall, v.TP / (v.TP + v.FN))
    assert np.allclose(v.accuracy, (v.TP + v.TN) / 885)
    assert (v.epochs <= 300).all() and v.parameters.nunique() == 1
    meta = json.loads((RESULTS / "bitacora.json").read_text(encoding="utf-8"))
    assert meta["n_train"] == 2654 and meta["n_validation"] == 885 and meta["n_test_reserved"] == 885
    assert meta["smoke"] is False


# --- Notebook ------------------------------------------------------------------
@needs_data
@pytest.mark.skipif(os.environ.get("DSC409_RUN_NOTEBOOK") != "1",
                    reason="Ejecución del notebook: definir DSC409_RUN_NOTEBOOK=1")
def test_notebook_se_ejecuta_de_inicio_a_fin(tmp_path, monkeypatch):
    import nbformat
    monkeypatch.setenv("DSC409_OUT", str(tmp_path / "salida"))
    from nbclient import NotebookClient
    nb = nbformat.read(ROOT / "notebooks" / "P1_linea_base.ipynb", as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, tmp_path / "ejecutado.ipynb")
    out = tmp_path / "salida"
    assert (out / "validacion.csv").exists() and (out / "resultados.tex").exists()
    if (RESULTS / "validacion.csv").exists():  # mismo resultado que la evidencia versionada
        new = pd.read_csv(out / "validacion.csv").drop(columns="seconds")
        ref = pd.read_csv(RESULTS / "validacion.csv").drop(columns="seconds")
        pd.testing.assert_frame_equal(new, ref)
