"""MovieLens 1M from GroupLens: download, verify, parse."""

from __future__ import annotations

import hashlib
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import numpy as np

from recsys.core.registry import register
from recsys.core.types import Catalogue, Dataset, Interactions

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
MD5 = "c4d9eecfca2ab87c1945afe126590906"  # published by GroupLens next to the zip
DEFAULT_PATH = Path("data/raw/ml-1m.zip")


class DataError(Exception):
    """The dataset is missing, unreachable or not the expected file."""


def fetch(out: Path = DEFAULT_PATH, local: Path | None = None) -> Path:
    """Put the verified zip at `out`, from `local` if given, else from GroupLens."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    try:
        if local:
            shutil.copyfile(local, part)
        else:
            context = ssl.create_default_context(cafile=certifi.where())
            with (
                urllib.request.urlopen(URL, timeout=60, context=context) as response,
                part.open("wb") as file,
            ):
                shutil.copyfileobj(response, file)
        _verify(part)
        part.replace(out)
    except OSError as e:
        hint = "" if local else "; download it elsewhere and pass --from PATH"
        raise DataError(f"cannot fetch {local or URL}: {e}{hint}") from e
    finally:
        part.unlink(missing_ok=True)
    return out


def _verify(path: Path) -> None:
    # MD5 because that is the checksum GroupLens publishes. It detects a damaged file.
    found = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    if found != MD5:
        raise DataError(f"checksum mismatch: got {found}, expected {MD5}")


@register("source", "movielens")
class MovieLens:
    def __init__(self, path: str = str(DEFAULT_PATH)) -> None:
        self.path = Path(path)

    def load(self) -> Dataset:
        if not self.path.exists():
            raise DataError(f"{self.path} not found; run `make data` first")
        _verify(self.path)
        with zipfile.ZipFile(self.path) as archive:
            return parse(archive.read("ml-1m/movies.dat"), archive.read("ml-1m/ratings.dat"))


def parse(movies: bytes, ratings: bytes) -> Dataset:
    """Build a dataset from the two `::`-separated files."""
    rows = [line.split("::") for line in movies.decode("latin-1").splitlines()]
    item_ids = np.array([int(row[0]) for row in rows])
    genre_names = sorted({genre for row in rows for genre in row[2].split("|")})
    genres = np.array([[g in row[2].split("|") for g in genre_names] for row in rows])
    # Titles end in the release year: "Toy Story (1995)".
    catalogue = Catalogue(
        ids=item_ids,
        titles=[row[1] for row in rows],
        years=np.array([int(row[1][-5:-1]) for row in rows]),
        genres=genres,
        genre_names=genre_names,
    )
    # fromstring parses in C; splitting into Python objects first takes three times the memory.
    text = ratings.replace(b"::", b" ").decode("ascii")
    table = np.fromstring(text, sep=" ", dtype=np.int64).reshape(-1, 4)
    table = table[np.argsort(table[:, 3], kind="stable")]
    user_ids, user = np.unique(table[:, 0], return_inverse=True)
    order = np.argsort(item_ids)
    item = order[np.searchsorted(item_ids[order], table[:, 1])]
    return Dataset(
        user_ids=user_ids,
        catalogue=catalogue,
        interactions=Interactions(
            user.astype(np.int32),
            item.astype(np.int32),
            table[:, 2].astype(np.float32),
            table[:, 3].copy(),
        ),
    )
