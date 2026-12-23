"""Versioned model folders: everything the API needs, as JSON, npz and LightGBM text.

models/CURRENT names the version in use. No file is a pickle, so loading one runs no code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recsys.config import Settings
from recsys.core.registry import create
from recsys.core.types import Catalogue, History, Interactions
from recsys.recommender import Recommender, new_pool, new_ranker

FILES = ("history.npz", "retrieval.npz", "ranker.txt", "catalogue.json")
VERSION = re.compile(r"v\d{4,}")


class BundleError(Exception):
    """There is no usable model folder."""


@dataclass(frozen=True)
class Bundle:
    version: str
    recommender: Recommender
    user_ids: np.ndarray

    def row_of(self, user_id: int) -> int | None:
        """Row number of a raw user id, or None if the model has never met it."""
        at = int(np.searchsorted(self.user_ids, user_id))
        return at if at < len(self.user_ids) and self.user_ids[at] == user_id else None


def save(recommender: Recommender, user_ids: np.ndarray, settings: Settings) -> str:
    """Write the next version and make it current. Readers never see a half-written folder."""
    root = settings.models_dir
    root.mkdir(parents=True, exist_ok=True)
    version = f"v{max((int(name[1:]) for name in versions(root)), default=0) + 1:04d}"
    draft = root / f".{version}.{os.getpid()}"
    draft.mkdir()
    try:
        history, catalogue = recommender.history, recommender.history.catalogue
        events = history.events
        np.savez(
            draft / "history.npz",
            user_ids=user_ids,
            user=events.user,
            item=events.item,
            rating=events.rating,
            time=events.time,
            item_ids=catalogue.ids,
            years=catalogue.years,
            genres=catalogue.genres,
        )
        np.savez(draft / "retrieval.npz", **recommender.pool.state())
        (draft / "ranker.txt").write_text(recommender.ranker.dumps())
        names = {"titles": catalogue.titles, "genre_names": catalogue.genre_names}
        (draft / "catalogue.json").write_text(json.dumps(names))
        manifest = {
            "version": version,
            "as_of": history.as_of,
            "settings": settings.model_dump(mode="json"),
            "sha256": {name: _hash(draft / name) for name in FILES},
        }
        (draft / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        draft.rename(root / version)
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    activate(root, version)
    return version


def versions(root: Path) -> list[str]:
    names = [p.name for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    return sorted((n for n in names if VERSION.fullmatch(n)), key=lambda n: int(n[1:]))


def activate(root: Path, version: str) -> None:
    """Point CURRENT at an existing version. Also the way back to an older one."""
    if version not in versions(root):
        raise BundleError(f"no {version} in {root}; found {', '.join(versions(root)) or 'none'}")
    aside = root / f".CURRENT.{os.getpid()}"
    aside.write_text(version + "\n")
    aside.replace(root / "CURRENT")


def load(root: Path, version: str | None = None) -> Bundle:
    """The given version, or the current one. Refuses files that changed since `save`."""
    if version is None:
        pointer = root / "CURRENT"
        if not pointer.exists():
            raise BundleError(f"no model in {root}; run `recsys train` first")
        version = pointer.read_text().strip()
    if version not in versions(root):
        raise BundleError(f"no {version} in {root}")
    folder = root / version
    manifest = json.loads((folder / "manifest.json").read_text())
    for name in FILES:
        if _hash(folder / name) != manifest["sha256"][name]:
            raise BundleError(f"{folder / name} does not match its manifest")
    settings = Settings.model_validate(manifest["settings"])
    names = json.loads((folder / "catalogue.json").read_text())
    with np.load(folder / "history.npz", allow_pickle=False) as file:
        saved = dict(file)
    with np.load(folder / "retrieval.npz", allow_pickle=False) as file:
        retrieval = dict(file)
    history = History(
        events=Interactions(saved["user"], saved["item"], saved["rating"], saved["time"]),
        catalogue=Catalogue(
            ids=saved["item_ids"], years=saved["years"], genres=saved["genres"], **names
        ),
        n_users=len(saved["user_ids"]),
        as_of=manifest["as_of"],
        positive_rating=settings.positive_rating,
    )
    pool = new_pool(settings)
    pool.restore(retrieval, history)
    ranker = new_ranker(settings)
    ranker.loads((folder / "ranker.txt").read_text())
    reranker = create("reranker", settings.reranker)
    return Bundle(version, Recommender(history, pool, ranker, reranker), saved["user_ids"])


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
