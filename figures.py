"""
Figures du rapport, à partir des résultats enregistrés dans results/full/.

Usage :
  python figures.py      (après run_experiment.py et analyse_erreurs.py)

Les images sont écrites dans results/full/figures/.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

matplotlib.use("Agg")

RESULTS = Path("results/full")
OUT = RESULTS / "figures"

QWEN = "#257de0"
UDPIPE = "#f47230"
TEXT = "#191919"
TEXT_LIGHT = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_LIGHT,
    "xtick.color": TEXT_LIGHT, "ytick.color": TEXT_LIGHT, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})


def finish(ax, path, ylabel=None):
    """Mise en forme commune : grille légère derrière les barres, puis enregistrement."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if ylabel:
        ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUT / path, dpi=200)
    plt.close()
    print(f"{OUT / path}")


def label_bars(ax, bars):
    """Écrit la valeur au-dessus de chaque barre."""
    for bar in bars:
        ax.annotate(f"{bar.get_height():.1f}".replace(".", ","),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)


def systems():
    """LAS des quatre systèmes sur les 100 phrases communes."""
    table = pd.read_csv(RESULTS / "summary_common.csv", index_col=0)
    order = ["Qwen_zero-shot", "Qwen_few-shot", "Qwen_LoRA", "UDPipe2"]
    names = ["Qwen\nzero-shot", "Qwen\nfew-shot", "Qwen\n+ LoRA", "UDPipe 2"]
    colors = [QWEN, QWEN, QWEN, UDPIPE]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bars = ax.bar(names, table.loc[order, "LAS"], color=colors, width=0.6)
    label_bars(ax, bars)
    ax.set_ylim(0, 105)
    ax.set_title("LAS sur les 100 phrases communes", loc="left", fontsize=11)
    finish(ax, "1_LAS_systemes.png", "LAS (%)")


def grouped_bars(table, title, path, xlabel=None):
    """Barres groupées Qwen + LoRA / UDPipe 2 pour chaque catégorie de la table."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = range(len(table))
    width = 0.38
    bars_q = ax.bar([i - width / 2 for i in x], table["Qwen_LoRA"], width - 0.02, color=QWEN, label="Qwen + LoRA")
    bars_u = ax.bar([i + width / 2 for i in x], table["UDPipe2"], width - 0.02, color=UDPIPE, label="UDPipe 2")
    label_bars(ax, bars_q)
    label_bars(ax, bars_u)
    ax.set_xticks(list(x))
    ax.set_xticklabels(table.index)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.06), ncol=2, borderaxespad=0)
    ax.set_title(title, loc="left", fontsize=11, pad=28)
    finish(ax, path, "LAS (%)")


def distance():
    """LAS selon la distance entre le mot et sa tête."""
    table = pd.read_csv(RESULTS / "analyse" / "3_LAS_par_distance.csv", index_col=0)
    table.index = ["1", "2–3", "4–7", "8 et plus"]
    grouped_bars(table, "LAS selon la distance entre le mot et sa tête (test complet)",
                 "2_LAS_distance.png", "distance (en mots)")


def relations():
    """LAS par relation (relations présentes au moins 20 fois dans le test), de la mieux à la moins bien prédite par Qwen."""
    table = pd.read_csv(RESULTS / "analyse" / "5_LAS_par_relation.csv", index_col=0)
    table = table.sort_values("Qwen_LoRA")
    fig, ax = plt.subplots(figsize=(6, 0.36 * len(table) + 1.2))
    y = range(len(table))
    height = 0.38
    ax.barh([i + height / 2 for i in y], table["Qwen_LoRA"], height - 0.03, color=QWEN, label="Qwen + LoRA")
    ax.barh([i - height / 2 for i in y], table["UDPipe2"], height - 0.03, color=UDPIPE, label="UDPipe 2")
    for i, value in enumerate(table["Qwen_LoRA"]):
        ax.annotate(f"{value:.1f}".replace(".", ","), (value, i + height / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(y))
    ax.set_yticklabels(table.index)
    ax.set_xlim(0, 105)
    ax.set_xlabel("LAS (%)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, borderaxespad=0)
    ax.set_title("LAS par relation (test complet)", loc="left", fontsize=11, pad=24)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    plt.tight_layout()
    plt.savefig(OUT / "3_LAS_relations.png", dpi=200)
    plt.close()
    print(f"{OUT / '3_LAS_relations.png'}")


def loss():
    """Perte sur le train et sur le dev pendant le fine-tuning."""
    log = pd.read_csv(RESULTS / "train_log.csv")
    train = log.dropna(subset=["loss"])
    dev = log.dropna(subset=["eval_loss"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(train.step, train.loss, color=QWEN, linewidth=2)
    ax.plot(dev.step, dev.eval_loss, color=UDPIPE, linewidth=2, marker="o", markersize=5)
    ax.annotate("train", (train.step.iloc[-1], train.loss.iloc[-1]), xytext=(5, 0),
                textcoords="offset points", va="center", color=TEXT)
    ax.annotate("dev", (dev.step.iloc[-1], dev.eval_loss.iloc[-1]), xytext=(5, 6),
                textcoords="offset points", va="center", color=TEXT)
    ax.set_xlabel("mises à jour")
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_title("Perte pendant le fine-tuning LoRA", loc="left", fontsize=11)
    finish(ax, "4_perte.png", "perte")


def main():
    OUT.mkdir(exist_ok=True)
    systems()
    distance()
    relations()
    loss()


if __name__ == "__main__":
    main()
