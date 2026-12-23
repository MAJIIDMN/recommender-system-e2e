"""Writes an evaluation as JSON for machines and Markdown for people."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write(report: dict[str, Any], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    path = folder / "results.md"
    path.write_text(markdown(report))
    return path


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def systems_table(report: dict[str, Any]) -> str:
    rows = []
    for name, m in report["systems"].items():
        low, high = m["ndcg@10_interval"]
        rows.append(
            [
                name,
                f"{m['ndcg@10']:.3f} ({low:.3f} to {high:.3f})",
                f"{m['map@10']:.3f}",
                f"{m['hit_rate@10']:.3f}",
                f"{m['coverage']:.1%}",
                f"{m['diversity']:.3f}",
                f"{m['novelty']:.2f}",
            ]
        )
    head = ["System", "nDCG@10 (95% interval)", "MAP@10", "HitRate@10"]
    return _table([*head, "Coverage", "Diversity", "Novelty"], rows)


def markdown(report: dict[str, Any]) -> str:
    data, cost = report["data"], report["cost"]
    parts = [
        f"# Results: {report['config']['name']}, {report['moment']} window",
        f"{data['warm_users']} users with a past, {data['from']} to {data['to']}, "
        f"{data['likes_per_warm_user']:.1f} likes each on average. The models know "
        f"{data['history_events']:,} earlier ratings. A further {data['new_users']} users had no "
        "like before the window and are scored under [New users](#new-users).",
        "## Top 10",
        systems_table(report),
        "Coverage is the share of the catalogue shown to anyone. Diversity is the mean genre "
        "distance inside a list. Novelty is the mean -log2 share of users who like an item.",
        "### Paired differences in nDCG@10",
        _table(
            ["System", "Compared with", "Difference", "95% interval"],
            [
                [g["system"], g["over"], f"{g['ndcg@10']:+.4f}"]
                + ["{:+.4f} to {:+.4f}".format(*g["interval"])]
                for g in report["gains"]
            ],
        ),
        "## Retrieval: recall by depth",
        _table(
            ["Retriever", *(f"@{k}" for k in next(iter(report["retrieval"].values())))],
            [
                [name, *(f"{v:.3f}" for v in by_depth.values())]
                for name, by_depth in report["retrieval"].items()
            ],
        ),
        f"The pool holds {report['pool_size']:.0f} candidates per user on average, so its recall "
        "stops growing there.",
        "## Accuracy against variety",
        _table(
            ["Re-ranker", "nDCG@10", "Diversity", "Coverage", "Novelty"],
            [
                [
                    f"{p['reranker']}, " + _setting(p),
                    f"{p['ndcg@10']:.4f}",
                    f"{p['diversity']:.3f}",
                    f"{p['coverage']:.1%}",
                    f"{p['novelty']:.2f}",
                ]
                for p in report["tradeoff"]
            ],
        ),
        "## New users",
        *_new_users(report["new_users"]),
        "## New items",
        *_new_items(report["new_items"]),
    ]
    if "importance" in report:
        top = list(report["importance"].items())[:10]
        parts += [
            "## What the ranker uses",
            _table(["Feature", "Share of gain"], [[f"`{n}`", f"{v:.1%}"] for n, v in top]),
        ]
    parts += [
        "## Cost",
        f"Training took {cost['train_seconds']} s and the whole evaluation "
        f"{cost['total_seconds']} s. Peak memory was {cost['peak_memory_mb']} MB.",
    ]
    return "\n\n".join(parts) + "\n"


def _setting(point: dict[str, Any]) -> str:
    key = "relevance" if "relevance" in point else "limit"
    return f"{key} {point[key]}"


def _new_users(result: dict[str, Any]) -> list[str]:
    if not result["users"]:
        return ["Nobody new liked enough items in this window."]
    return [
        f"{result['users']} users. Their first five likes stand in for a sign-up form, and the "
        "lists are scored on the likes after those.",
        _table(
            ["List", "nDCG@10", "HitRate@10"],
            [
                [name, f"{m['ndcg@10']:.3f}", f"{m['hit_rate@10']:.3f}"]
                for name, m in result["strategies"].items()
            ],
        ),
    ]


def _new_items(result: dict[str, Any]) -> list[str]:
    titles = {
        "arrived": "Never liked before the window",
        "hidden": "Hidden from training",
        "hidden_with_likes": "The same hidden items, likes included",
    }
    rows = []
    for key, title in titles.items():
        case = result.get(key)
        for model, m in (case or {"models": {}})["models"].items():
            size = f"{case['items']} items, {case['likes']} likes"
            rows.append([title, size, model, f"{m['percentile']:.3f}", f"{m['recall@100']:.3f}"])
    return [
        "Percentile is where a liked new item lands among all new items. Guessing gives 0.5.",
        _table(["Case", "Size", "Placed by", "Percentile", "Recall@100"], rows),
    ]
