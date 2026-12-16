"""Rebuild the paired comparisons and figure from the committed logs, offline."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(r):
    return r["optimizer"], float(r["noise"]), float(r["dropout"])


def paired_results():
    pairs = defaultdict(dict)
    for r in read("test"):
        pairs[group(r), int(r["seed"])][r["checkpoint"]] = r
    rows, grouped = [], defaultdict(list)
    for (key, seed), pair in sorted(pairs.items()):
        a, b = pair["selected"], pair["final"]
        assert a["test_n"] == b["test_n"] == "10000"
        selected, final = int(a["test_correct"]), int(b["test_correct"])
        row = dict(optimizer=key[0], noise=key[1], dropout=key[2], seed=seed,
                   selected_epoch=int(a["epoch"]), selected_pct=selected/100,
                   final_pct=final/100, gain_pp=(selected-final)/100)
        rows.append(row)
        grouped[key].append(row)
    save("pairs", rows)
    summary = []
    for key, records in grouped.items():
        gains = [r["gain_pp"] for r in records]
        summary.append(dict(optimizer=key[0], noise=key[1], dropout=key[2],
                            selected_pct=mean(r["selected_pct"] for r in records),
                            final_pct=mean(r["final_pct"] for r in records),
                            mean_pp=mean(gains), sd_pp=round(stdev(gains), 5),
                            min_pp=min(gains), max_pp=max(gains), wins=sum(g > 0 for g in gains)))
    save("summary", [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
                     for r in summary])


def plot():
    traces = defaultdict(lambda: defaultdict(list))
    for r in read("evaluation"):
        if float(r["noise"]) == .2:
            traces[group(r)][int(r["epoch"])].append(r)
    ink = "#192e42"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3cdd3", "ytick.color": ink, "xtick.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=.06, right=.98, top=.72, bottom=.19, wspace=.27)
    fig.text(.06, .91, "What happens after the training loss falls?", size=17, weight="bold")
    fig.text(.06, .835, "Fashion-MNIST   /   2,400 of 12,000 training labels flipped   /   Mean of eight seeds", size=11)
    for ax, title, metric in zip(axes, ["Training loss", "Clean validation loss", "Wrong labels matched (%)"],
                                  ["train_ce", "val_ce", "fit_wrong"]):
        ax.set_title(title, loc="left", weight="bold", size=11, pad=10)
        ax.set(xlim=(1, 40), xticks=[1, 10, 20, 30, 40], xlabel="Epoch")
        ax.grid(axis="y", color="#e4ebef")
        for (opt, _, p), epochs in sorted(traces.items()):
            def value(r):
                return 100*int(r[metric])/int(r["flipped"]) if metric == "fit_wrong" else float(r[metric])
            ys = [mean(map(value, epochs[t])) for t in sorted(epochs)]
            label = ("Adam" if opt == "adam" else "Momentum SGD") + (" + dropout" if p else "")
            ax.plot(sorted(epochs), ys, color="#b44c22" if opt == "adam" else "#116888",
                    linewidth=2, linestyle="--" if p else "-", label=label)
            if metric == "fit_wrong":
                print(label, "wrong-label match at epoch 40:", round(ys[-1], 3))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(OUT / "curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    paired_results()
    plot()
