"""DSC409 P3 — Figuras para el artículo IEEE a partir de las evidencias de P3 (sin reentrenar).

Lee los CSV de ``resultados/p3/`` y escribe cada figura en PNG (300 ppp) y PDF
vectorial en ``figuras/p3/``. Anchos pensados para IEEE: 3.5 in (una columna)
y 7.16 in (dos columnas). Todas las cifras salen de los CSV.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_validacion as P3  # noqa: E402

MODELOS = ["Lineal", "MLP16", "RBF16"]
COLOR = {"Lineal": "#257de0", "MLP16": "#f47230", "RBF16": "#00b894"}  # mismos colores que P2
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e6e6e6"
UNA, DOS = 3.5, 7.16
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Serif", "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": TEXTO, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
                     "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.4, "legend.frameon": False, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
DEFAULT_FIG = P3.ROOT / "figuras" / "p3"


def _guardar(fig, out: Path, nombre: str) -> list[Path]:
    fig.tight_layout()
    rutas = [out / f"{nombre}.png", out / f"{nombre}.pdf"]
    fig.savefig(rutas[0], dpi=300, facecolor="white")
    fig.savefig(rutas[1], facecolor="white")
    plt.close(fig)
    return rutas


def _rejilla(ax, eje="y"):
    ax.grid(axis=eje, color=REJILLA, linewidth=0.6)
    ax.set_axisbelow(True)


def generar(evid: str | Path = P3.EVIDENCIA, out: str | Path = DEFAULT_FIG) -> list[Path]:
    evid, out = Path(evid), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(evid / "resultados_prueba.csv")
    pr = pd.read_csv(evid / "predicciones.csv")
    sens = pd.read_csv(evid / "sensibilidad.csv")
    boot = pd.read_csv(evid / "bootstrap_deltas.csv")
    con = pd.read_csv(evid / "contraste_hipotesis.csv").set_index("contraste")
    part = res.particion.iloc[0]
    etiqueta = "prueba reservada" if part == "test_reserved" else "validación (ensayo)"
    prev = pr[pr.seed == 17].groupby("modelo").target.mean().iloc[0]
    figs = []

    # 1. AP por arquitectura: media ± DE y puntos por semilla.
    fig, ax = plt.subplots(figsize=(UNA, 2.4))
    for i, m in enumerate(MODELOS):
        v = res[res.modelo == m].AP
        ax.bar(i, v.mean(), width=0.6, color=COLOR[m], alpha=0.85)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=TEXTO, capsize=3, linewidth=1)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=8, color=TEXTO, zorder=3)
        ax.text(i, v.mean() + 0.02, f"{v.mean():.4f}", ha="center", fontsize=7)
    ax.axhline(prev, color=TEXTO2, linestyle="--", linewidth=0.8)
    ax.text(-0.45, prev + 0.012, f"prevalencia {prev:.3f}", ha="left", fontsize=6.5, color=TEXTO2)
    ax.set(xticks=range(3), xticklabels=MODELOS, ylabel="AP", ylim=(0, 0.65),
           title=f"AP en {etiqueta} (n = 885), 5 semillas")
    _rejilla(ax)
    figs += _guardar(fig, out, "fig01_ap_comparacion")

    # 2–3. Curvas PR y ROC, semilla 17.
    for nombre, curva, xl, yl in [("fig02_curvas_pr", precision_recall_curve, "Sensibilidad", "Precisión"),
                                  ("fig03_curvas_roc", roc_curve, "Tasa de falsos positivos", "Sensibilidad")]:
        fig, ax = plt.subplots(figsize=(UNA, 2.7))
        for m in MODELOS:
            g = pr[(pr.modelo == m) & (pr.seed == 17)]
            a, b, _ = curva(g.target, g.score)
            x, yv = (b, a) if curva is precision_recall_curve else (a, b)
            fila = res[(res.modelo == m) & (res.seed == 17)].iloc[0]
            val = fila.AP if curva is precision_recall_curve else fila.AUC_ROC
            ax.plot(x, yv, color=COLOR[m], label=f"{m} ({'AP' if curva is precision_recall_curve else 'AUC'} {val:.3f})")
        if curva is precision_recall_curve:
            ax.axhline(prev, color=TEXTO2, linestyle="--", linewidth=0.8, label="prevalencia")
        else:
            ax.plot([0, 1], [0, 1], color=TEXTO2, linestyle="--", linewidth=0.8, label="azar")
        ax.set(xlabel=xl, ylabel=yl, xlim=(0, 1), ylim=(0, 1.02), title=f"Semilla 17, {etiqueta}")
        ax.legend(loc="upper right" if curva is precision_recall_curve else "lower right")
        _rejilla(ax, "both")
        figs += _guardar(fig, out, nombre)

    # 4. Matrices de confusión, semilla 17.
    fig, axs = plt.subplots(1, 3, figsize=(DOS, 2.2))
    for ax, m in zip(axs, MODELOS):
        g = pr[(pr.modelo == m) & (pr.seed == 17)]
        cm = confusion_matrix(g.target, g.prediction, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * .6 else TEXTO, fontsize=9)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No\nabandono", "Abandono"],
               yticklabels=["No\nabandono", "Abandono"], xlabel="Predicción (umbral 0.5)", title=m)
        ax.spines[:].set_visible(False)
    axs[0].set_ylabel("Observado")
    figs += _guardar(fig, out, "fig04_matrices_confusion")

    # 5. Entrenamiento, validación y prueba.
    fig, ax = plt.subplots(figsize=(UNA, 2.4))
    cols = [("AP_entrenamiento", "Entrenamiento"), ("AP_validacion", "Validación"), ("AP", "Prueba")]
    w = 0.25
    for k, (c, lab) in enumerate(cols):
        for i, m in enumerate(MODELOS):
            v = res[res.modelo == m][c]
            ax.bar(i + (k - 1) * w, v.mean(), width=w, color=COLOR[m], alpha=[0.35, 0.65, 1.0][k],
                   yerr=v.std(ddof=1), capsize=2, error_kw=dict(linewidth=0.8),
                   label=lab if i == 0 else None)
    ax.set(xticks=range(3), xticklabels=MODELOS, ylabel="AP media (5 semillas)", ylim=(0, 0.8),
           title="AP por partición")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#555555", alpha=a) for a in (0.35, 0.65, 1.0)]
    ax.legend(handles, [c[1] for c in cols], ncol=3, loc="upper right")
    _rejilla(ax)
    figs += _guardar(fig, out, "fig05_validacion_vs_prueba")

    # 6. Variabilidad entre semillas.
    fig, ax = plt.subplots(figsize=(UNA, 2.4))
    for m in MODELOS:
        g = res[res.modelo == m].sort_values("seed")
        ax.plot(g.seed.astype(str), g.AP, marker="o", markersize=3.5, color=COLOR[m], label=m)
    ax.set(xlabel="Semilla", ylabel="AP en prueba", title="AP por semilla")
    ax.legend(ncol=3, loc="lower right")
    _rejilla(ax)
    figs += _guardar(fig, out, "fig06_variabilidad_semillas")

    # 7. Tiempos.
    fig, axs = plt.subplots(1, 2, figsize=(DOS, 2.2))
    for ax, c, lab in [(axs[0], "segundos_entrenamiento", "Entrenamiento (s)"),
                       (axs[1], "segundos_inferencia", "Inferencia de 885 registros (ms)")]:
        for i, m in enumerate(MODELOS):
            v = res[res.modelo == m][c] * (1000 if "inferencia" in c else 1)
            ax.bar(i, v.mean(), yerr=v.std(ddof=1), width=0.6, color=COLOR[m], capsize=3)
            ax.text(i, v.mean() * 1.04 + v.std(ddof=1), f"{v.mean():.2f}", ha="center", fontsize=7)
        ax.set(xticks=range(3), xticklabels=MODELOS, ylabel=lab)
        _rejilla(ax)
    fig.suptitle("Costo computacional (CPU, 1 hilo; depende del equipo)", fontsize=8.5)
    figs += _guardar(fig, out, "fig07_tiempos")

    # 8. Sensibilidad (prueba).
    s = sens[sens.particion == part]
    fig, axs = plt.subplots(1, 3, figsize=(DOS, 2.3), sharey=True)
    for ax, (an, xl) in zip(axs, [("ruido_numerico", "Ruido numérico (DE de entrenamiento)"),
                                 ("perturbacion_categorica", "Prob. de perturbación categórica"),
                                 ("fraccion_entrenamiento", "Fracción del entrenamiento")]):
        for m in MODELOS:
            g = s[(s.analisis == an) & (s.modelo == m)].groupby("nivel").AP
            base = res[res.modelo == m].AP.mean()
            x0 = 1.0 if an == "fraccion_entrenamiento" else 0.0
            xs = np.r_[x0, g.mean().index] if an != "fraccion_entrenamiento" else np.r_[g.mean().index, x0]
            ys = np.r_[base, g.mean().values] if an != "fraccion_entrenamiento" else np.r_[g.mean().values, base]
            ax.plot(xs, ys, marker="o", markersize=3, color=COLOR[m], label=m)
        ax.set(xlabel=xl)
        _rejilla(ax)
    axs[0].set_ylabel("AP media en prueba")
    axs[0].legend(loc="lower left")
    fig.suptitle("Análisis de sensibilidad (descriptivo; no se usa para elegir modelos)", fontsize=8.5)
    figs += _guardar(fig, out, "fig08_sensibilidad")

    # 9. Distribución bootstrap del contraste primario.
    c = con.loc["primario_MLP16_menos_Lineal"]
    fig, ax = plt.subplots(figsize=(UNA, 2.4))
    ax.hist(boot["primario_MLP16_menos_Lineal"], bins=40, color=COLOR["MLP16"], alpha=0.75)
    for x, ls, lab in [(c.ic95_inferior, ":", "IC 95 %"), (c.ic95_superior, ":", None),
                       (c.delta_observado, "-", "Δ observado"), (0, "--", "0"), (0.02, "-.", "umbral 0.02")]:
        ax.axvline(x, color=TEXTO, linestyle=ls, linewidth=0.9, label=lab)
    ax.set(xlabel="Δ AP (MLP16 − Lineal), semilla 17", ylabel="Remuestreos",
           title=f"Bootstrap pareado (2000), IC [{c.ic95_inferior:.4f}, {c.ic95_superior:.4f}]")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.legend(loc="upper left", ncol=3, fontsize=6.5)
    figs += _guardar(fig, out, "fig09_bootstrap_contraste")
    return figs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figuras de P3 a partir de las evidencias.")
    ap.add_argument("--evidencia", default=str(P3.EVIDENCIA))
    ap.add_argument("--out", default=str(DEFAULT_FIG))
    a = ap.parse_args(argv)
    for f in generar(a.evidencia, a.out):
        print(f)


if __name__ == "__main__":
    main()
