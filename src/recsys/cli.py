"""Command line entry point: `recsys --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import typer.core
from pydantic import ValidationError

from recsys.config import Settings, load_settings
from recsys.core.registry import create
from recsys.core.types import Dataset
from recsys.data import movielens
from recsys.data.movielens import DataError

# Mistakes the user can fix: shown as one line. Anything else keeps its traceback.
EXPECTED = (DataError, FileNotFoundError, ValidationError, ValueError)


class _Commands(typer.core.TyperGroup):
    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except EXPECTED as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from e


app = typer.Typer(cls=_Commands, no_args_is_help=True, add_completion=False, help=__doc__)
CONFIG = typer.Option(Path("configs/ml-1m.yaml"), "--config", "-c", help="Settings to use.")
OVERRIDE = typer.Option(None, "--set", "-o", help="Override a setting: key.path=value.")


def _load(config: Path, override: list[str] | None) -> tuple[Settings, Dataset]:
    settings = load_settings(config, override)
    return settings, create("source", settings.source, seed=settings.seed).load()


@app.command()
def data(
    local: Path = typer.Option(None, "--from", help="Use this copy of ml-1m.zip."),
    out: Path = typer.Option(movielens.DEFAULT_PATH, help="Where to put the zip."),
) -> None:
    """Download MovieLens 1M (5.9 MB) and check it against the published MD5."""
    if not out.exists() or local:
        movielens.fetch(out, local)
    found = movielens.MovieLens(str(out)).load()
    typer.echo(
        f"{out}: {len(found.interactions):,} ratings, {len(found.user_ids):,} users, "
        f"{len(found.catalogue):,} movies"
    )


@app.command("eval")
def evaluate(
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
    moment: str = typer.Option("test", help="Window to score: val while tuning, then test."),
    out: Path = typer.Option(None, help="Report folder (default: runs/NAME-MOMENT)."),
) -> None:
    """Train as of the window's start, score every system on it and write a report."""
    from recsys.evaluation import report, runner

    settings, dataset = _load(config, override)
    result = runner.evaluate(settings, dataset, moment)
    path = report.write(result, out or Path("runs") / f"{settings.name}-{moment}")
    typer.echo(report.systems_table(result))
    typer.echo(f"\n{result['cost']['total_seconds']} s; wrote {path}")


@app.command()
def figure(
    metrics: Path = typer.Option(Path("reports/ml-1m/metrics.json"), help="Saved evaluation."),
    out: Path = typer.Option(Path("docs/images/results.png"), help="Image to write."),
) -> None:
    """Draw recall by depth and accuracy against variety."""
    from recsys.figures import draw

    draw(metrics, out)
    typer.echo(f"wrote {out}")
