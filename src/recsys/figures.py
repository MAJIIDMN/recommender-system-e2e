"""Draws the README figure from a saved evaluation. Needs the `figures` extra."""

from __future__ import annotations

import json
from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"


def draw(metrics: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(metrics.read_text())
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": INK})
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")

    retrievers = {n: r for n, r in report["retrieval"].items() if not n.startswith("pool")}
    first = True
    for by_depth in retrievers.values():
        depth, recall = _upto(by_depth, 500)
        left.plot(depth, recall, color=GREY, lw=1.5, label="single retrievers" if first else None)
        first = False
    # Beyond the pool size the pool has nothing more to offer, so its line ends there.
    depth, recall = _upto(report["retrieval"]["pool + ranker"], report["pool_size"])
    left.plot(depth, recall, color=BLUE, lw=2.5, label="pool of four, after the ranker")
    left.set(xlabel="Items per user", ylabel="Recall", ylim=(0, None), xlim=(0, 510))
    left.set_title("How much of what users went on to like is found", loc="left", fontsize=11)
    left.legend(frameon=False, loc="lower right")

    for impl, color, name in (("mmr", BLUE, "MMR"), ("genre_cap", ORANGE, "genre cap")):
        points = [p for p in report["tradeoff"] if p["reranker"] == impl]
        x, y = [p["diversity"] for p in points], [p["ndcg@10"] for p in points]
        right.plot(x, y, "o-", color=color, lw=2, ms=8, mec="white", mew=1.5, label=name)
        for n, point in enumerate(points):
            value = point.get("relevance", point.get("limit"))
            if impl == "genre_cap" or n in (0, 3, len(points) - 1):
                shift = (0, 9) if impl == "mmr" else (0, -16)
                right.annotate(
                    f"{value:g}", (x[n], y[n]), shift, textcoords="offset points", ha="center",
                    color=MUTED, fontsize=9,
                )  # fmt: skip
    right.set(xlabel="Genre distance inside the top 10", ylabel="nDCG@10")
    right.margins(x=0.08, y=0.15)
    right.set_title("What variety costs", loc="left", fontsize=11)
    right.legend(frameon=False, loc="lower left")

    for axis in (left, right):
        axis.grid(color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        axis.spines[["top", "right"]].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=150)


def _upto(by_depth: dict[str, float], limit: float) -> tuple[list[int], list[float]]:
    points = [(int(k), v) for k, v in by_depth.items() if int(k) <= limit]
    return [k for k, _ in points], [v for _, v in points]
