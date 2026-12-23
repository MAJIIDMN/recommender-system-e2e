"""Command line entry point: `recsys --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import typer.core
from pydantic import ValidationError

from recsys.bundle import BundleError
from recsys.config import Settings, load_settings
from recsys.core.registry import SettingsError, create
from recsys.core.types import Dataset
from recsys.data import movielens
from recsys.data.movielens import DataError
from recsys.newcomers import UnknownGenre

# Mistakes the user can fix: shown as one line. Anything else keeps its traceback.
EXPECTED = (BundleError, DataError, FileNotFoundError, SettingsError, UnknownGenre, ValidationError)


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


MODELS = typer.Option(Path("models"), "--models-dir", help="Folder with the model versions.")


@app.command("train")
def train_command(
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
    moment: str = typer.Option("now", help="Learn from events before val, test, or now (all)."),
) -> None:
    """Fit all stages, save them as the next model version and make it current."""
    from recsys import bundle
    from recsys.recommender import train

    if moment not in ("val", "test", "now"):
        raise SettingsError(f"--moment must be val, test or now, not {moment!r}")
    settings, dataset = _load(config, override)
    version = bundle.save(train(settings, dataset, moment), dataset.user_ids, settings)
    typer.echo(f"{settings.models_dir / version} is current")


@app.command()
def activate(version: str, models_dir: Path = MODELS) -> None:
    """Make an existing model version current. Restart the server to use it."""
    from recsys import bundle

    bundle.activate(models_dir, version)
    typer.echo(f"{models_dir / version} is current")


@app.command()
def recommend(
    user_id: int,
    k: int = typer.Option(10, min=1, max=100),
    genre: list[str] = typer.Option(None, help="Taste of a new user; repeat for several."),
    models_dir: Path = MODELS,
) -> None:
    """Print a list for one user from the current model."""
    from recsys import bundle

    model = bundle.load(models_dir)
    found = model.recommender.recommend(model.row_of(user_id), k, genre or ())
    catalogue = model.recommender.history.catalogue
    typer.echo(f"user {user_id}, {found.strategy}, model {model.version}")
    for place, item in enumerate(found.items, 1):
        names = zip(catalogue.genre_names, catalogue.genres[item], strict=True)
        genres = ", ".join(name for name, has in names if has)
        typer.echo(f"{place:>3}. {catalogue.titles[item]}  [{genres}]")


@app.command()
def serve(
    port: int = typer.Option(8000, min=1, max=65535),
    host: str = typer.Option("127.0.0.1", help="There is no authentication: keep it local."),
    models_dir: Path = MODELS,
) -> None:
    """Answer GET /recommend and GET /healthz from the current model."""
    import uvicorn

    from recsys import bundle
    from recsys.api import create_app

    uvicorn.run(create_app(bundle.load(models_dir)), host=host, port=port, access_log=False)


@app.command()
def bench(
    requests: int = typer.Option(1000, min=1, help="Requests per number of clients."),
    synthetic_items: int = typer.Option(50_000, min=1000, help="Size of the made-up catalogue."),
    models_dir: Path = MODELS,
    out: Path = typer.Option(Path("runs/bench"), help="Report folder."),
) -> None:
    """Start the API, measure its latency, then compare exact with approximate search."""
    import json

    from recsys.bench import markdown, run

    result = run(models_dir, requests, synthetic_items)
    out.mkdir(parents=True, exist_ok=True)
    (out / "serving.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "serving.md").write_text(markdown(result))
    typer.echo(markdown(result))


if __name__ == "__main__":
    app()
