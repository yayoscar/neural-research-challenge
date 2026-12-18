"""DSC409 P2 — Gráficas comparativas a partir de las evidencias (sin reentrenar).

Lee ``validacion_p2.csv``, ``predicciones_validacion_p2.csv`` y
``perdida_p2.csv`` de una carpeta de evidencias y genera siete figuras PNG.
Cada figura indica métrica, modelos, semillas, partición y procedencia.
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
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_experimento as P2  # noqa: E402

COLOR = {"Lineal": "#257de0", "MLP16": "#f47230", "RBF16": "#00b894"}  # slots categóricos 1–3, orden fijo
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def _pie(fig, fuente: str, semillas: str = "17, 23, 41, 59, 71"):
    fig.text(0.01, 0.01, f"Partición: validación (n = 885; 284 abandonos). Semillas: {semillas}.\n"
             f"Fuente: {fuente} (reconstrucción generada con IA el 2026-12-18).", fontsize=7, color=TEXTO2)


def _guardar(fig, out: Path, nombre: str):
    fig.savefig(out / nombre, dpi=170, facecolor="white")
    plt.close(fig)
    return out / nombre


def generar(evidencia: str | Path, out: str | Path) -> list[Path]:
    ev, out = Path(evidencia), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        fuente = str(ev.resolve().relative_to(P2.ROOT))
    except ValueError:
        fuente = ev.name
    val = pd.read_csv(ev / "validacion_p2.csv")
    pred = pd.read_csv(ev / "predicciones_validacion_p2.csv")
    loss = pd.read_csv(ev / "perdida_p2.csv")
    modelos = [m for m in P2.MODELOS if m in set(val.modelo)]
    prev = pred[(pred.modelo == modelos[0])].groupby("seed").target.mean().iloc[0]
    hechos = []

    # 1. AP media por arquitectura
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(modelos):
        ap = val[val.modelo == m].AP
        ax.bar(i, ap.mean(), width=.55, color=COLOR[m], alpha=.85, edgecolor="white", linewidth=2)
        ax.errorbar(i, ap.mean(), yerr=ap.std(ddof=1), color=TEXTO, capsize=5, lw=1.2)
        ax.scatter(np.full(len(ap), i) + np.linspace(-.12, .12, len(ap)), ap, s=22, color="white",
                   edgecolor=TEXTO, zorder=3, linewidth=.8)
        ax.text(i, ap.mean() + ap.std(ddof=1) + .012, f"{ap.mean():.4f} ± {ap.std(ddof=1):.4f}",
                ha="center", color=TEXTO, fontsize=8)
    ax.axhline(prev, ls="--", color=TEXTO2, lw=1)
    ax.text(-.45, prev + .008, f"Prevalencia {prev:.4f}", color=TEXTO2, fontsize=7, ha="left")
    ax.set(xticks=range(len(modelos)), xticklabels=modelos, ylim=(0, .65), ylabel="Average Precision (AP)",
           title="AP media por arquitectura (barra = media; línea = DE muestral; puntos = semillas)")
    ax.yaxis.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.17); _pie(fig, fuente)
    hechos.append(_guardar(fig, out, "ap_media_por_arquitectura.png"))

    # 2. AP por semilla
    fig, ax = plt.subplots(figsize=(6.4, 4))
    seeds = sorted(val.seed.unique())
    for m in modelos:
        v = val[val.modelo == m].set_index("seed").loc[seeds].AP
        ax.plot(range(len(seeds)), v, marker="o", ms=6, color=COLOR[m])
        ax.text(len(seeds) - .85, v.iloc[-1], m, color=TEXTO, va="center", fontsize=8)
    ax.axhline(prev, ls="--", color=TEXTO2, lw=1)
    ax.set(xticks=range(len(seeds)), xticklabels=[str(s) for s in seeds], xlabel="Semilla",
           ylabel="Average Precision (AP)", xlim=(-.3, len(seeds) - .2),
           title="AP por semilla: el modelo lineal supera a MLP16 y RBF16 en las cinco semillas")
    ax.yaxis.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.21); _pie(fig, fuente)
    hechos.append(_guardar(fig, out, "ap_por_semilla.png"))

    # 3. Curvas de pérdida
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in modelos:
        piv = loss[loss.modelo == m].pivot(index="epoch", columns="seed", values="loss")
        ax.fill_between(piv.index, piv.min(1), piv.max(1), color=COLOR[m], alpha=.18, lw=0)
        ax.plot(piv.index, piv.mean(1), color=COLOR[m])
        ax.text(piv.index[-1] + 4, piv.mean(1).iloc[-1], f"{m} ({piv.mean(1).iloc[-1]:.4f})",
                color=TEXTO, va="center", fontsize=8)
    ax.set(xlabel="Época", ylabel="Pérdida de entrenamiento (entropía cruzada + L2)", xlim=(0, 360),
           title="Pérdida de entrenamiento: media de 5 semillas (banda = mín–máx)")
    ax.yaxis.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.21); _pie(fig, fuente)
    hechos.append(_guardar(fig, out, "perdida_por_arquitectura.png"))

    # 4. Matrices de confusión (3 arquitecturas × 5 semillas)
    fig, axs = plt.subplots(len(modelos), len(seeds), figsize=(10, 6.4))
    for i, m in enumerate(modelos):
        for j, s in enumerate(seeds):
            r = val[(val.modelo == m) & (val.seed == s)].iloc[0]
            cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
            ax = axs[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=601)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, int(cm[a, b]), ha="center", va="center", fontsize=8,
                            color="white" if cm[a, b] > 360 else TEXTO)
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No ab.", "Ab."] if i == len(modelos) - 1 else [],
                   yticklabels=["No ab.", "Ab."] if j == 0 else [])
            if i == 0:
                ax.set_title(f"Semilla {s}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{m}\nObservado", fontsize=8)
            if i == len(modelos) - 1:
                ax.set_xlabel("Predicción", fontsize=8)
    fig.suptitle("Matrices de confusión al umbral 0.5 (filas: observado; columnas: predicción)", fontsize=10)
    fig.subplots_adjust(bottom=.13, hspace=.25); _pie(fig, fuente)
    hechos.append(_guardar(fig, out, "matrices_confusion.png"))

    # 5. Curvas precisión–sensibilidad (semilla 17)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for m in modelos:
        g = pred[(pred.modelo == m) & (pred.seed == 17)]
        p, r, _ = precision_recall_curve(g.target, g.score)
        apv = val[(val.modelo == m) & (val.seed == 17)].AP.iloc[0]
        ax.plot(r, p, color=COLOR[m], label=f"{m} (AP = {apv:.4f})")
        row = val[(val.modelo == m) & (val.seed == 17)].iloc[0]
        ax.scatter(row.recall, row.precision, s=55, color=COLOR[m], edgecolor="white", linewidth=2, zorder=3)
    ax.axhline(prev, ls="--", color=TEXTO2, lw=1, label=f"Prevalencia ({prev:.4f})")
    ax.set(xlabel="Sensibilidad (recall)", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.02),
           title="Curvas precisión–sensibilidad, semilla 17 (punto = umbral 0.5)")
    ax.legend(frameon=False, fontsize=8); ax.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.21); _pie(fig, fuente, "17")
    hechos.append(_guardar(fig, out, "curvas_pr_semilla_17.png"))

    # 6. Tiempos de entrenamiento
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, m in enumerate(modelos):
        t = val[val.modelo == m].seconds
        ax.barh(i, t.mean(), height=.5, color=COLOR[m], alpha=.85)
        ax.scatter(t, np.full(len(t), i), s=20, color="white", edgecolor=TEXTO, linewidth=.8, zorder=3)
        ax.text(t.max() + .05, i, f"{t.mean():.2f} ± {t.std(ddof=1):.2f} s", va="center", fontsize=8, color=TEXTO)
    ax.set(yticks=range(len(modelos)), yticklabels=modelos, xlabel="Segundos (ajuste del pipeline, 1 hilo de CPU)",
           xlim=(0, val.seconds.max() * 1.45),
           title="Tiempo de entrenamiento por corrida (barra = media; puntos = semillas)")
    ax.invert_yaxis(); ax.xaxis.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.text(.01, .085, "Tiempos de esta máquina; no son comparables con los de Google Colab.", fontsize=7, color=TEXTO2)
    fig.subplots_adjust(bottom=.25); _pie(fig, fuente)
    hechos.append(_guardar(fig, out, "tiempos_entrenamiento.png"))

    # 7. Parámetros y complejidad
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, m in enumerate(modelos):
        r = val[val.modelo == m].iloc[0]
        ax.barh(i, r.parameters, height=.5, color=COLOR[m], alpha=.9)
        if r.center_coordinates:
            ax.barh(i, r.center_coordinates, left=r.parameters + 6, height=.5, color="white",
                    edgecolor=COLOR[m], hatch="///", linewidth=1)
            txt = f"{int(r.parameters)} supervisados +\n{int(r.center_coordinates)} coord. de centros (K-means)"
        else:
            txt = f"{int(r.parameters)} parámetros supervisados"
        ax.text(r.parameters + r.center_coordinates + 15, i, txt, va="center", fontsize=8, color=TEXTO)
    ax.set(yticks=range(len(modelos)), yticklabels=modelos, xlabel="Número de valores ajustados", xlim=(0, 1500),
           title="Complejidad: parámetros entrenables (54 entradas codificadas)")
    ax.invert_yaxis(); ax.xaxis.grid(True, color=REJILLA); ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.21); _pie(fig, fuente, "17, 23, 41, 59, 71 (idénticos en todas)")
    hechos.append(_guardar(fig, out, "parametros_complejidad.png"))
    return hechos


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figuras comparativas de P2 a partir de las evidencias.")
    ap.add_argument("--evidencia", default=str(P2.EVIDENCIA))
    ap.add_argument("--salida", default=str(P2.P2 / "figuras"))
    a = ap.parse_args(argv)
    for f in generar(a.evidencia, a.salida):
        print(f)


if __name__ == "__main__":
    main()
