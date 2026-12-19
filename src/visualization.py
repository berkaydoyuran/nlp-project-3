"""Plot the full-document comparison from saved scores, without inference."""
import matplotlib.pyplot as plt
import pandas as pd

from model_config import OUTPUT_DIR


def plot():
    directory = OUTPUT_DIR / "main"
    df = pd.read_csv(directory / "metrics.csv")
    values = df[["rouge1", "rouge2", "rougeL"]].T
    values.index = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    values.columns = [
        ("Prefix" if row.method == "baseline" else "Map-Reduce") + f" {row.chunk_size:,}"
        for row in df.itertuples()
    ]
    ax = values.plot.bar(rot=0, width=0.72, figsize=(9, 4.5),
                         color=["#183550", "#16847c", "#bb612d"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, values.max().max() * 1.28)
    ax.set_ylabel("F1 × 100")
    ax.set_title("Full article  /  Reference: authors’ abstract", loc="left", pad=32)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(-0.015, 1.12))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(directory / "rouge.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    plot()
