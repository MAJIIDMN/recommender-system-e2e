"""HTTP API over one loaded model folder. No authentication: keep it on localhost."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from recsys.bundle import Bundle
from recsys.newcomers import UnknownGenre

MAX_K = 100


class Item(BaseModel):
    item_id: int
    title: str
    genres: list[str]


class Response(BaseModel):
    user_id: int
    strategy: str
    model_version: str
    items: list[Item]


def create_app(bundle: Bundle) -> FastAPI:
    app = FastAPI(title="Two-stage recommender")
    recommender, catalogue = bundle.recommender, bundle.recommender.history.catalogue

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_version": bundle.version}

    @app.get("/recommend")
    def recommend(
        user_id: Annotated[int, Query(ge=0, lt=2**63)],
        k: Annotated[int, Query(ge=1, le=MAX_K)] = 10,
        genres: Annotated[
            list[str] | None, Query(max_length=10, description="Used for users without likes.")
        ] = None,
    ) -> Response:
        try:
            found = recommender.recommend(bundle.row_of(user_id), k, genres or ())
        except UnknownGenre as e:
            raise HTTPException(422, str(e)) from e
        return Response(
            user_id=user_id,
            strategy=found.strategy,
            model_version=bundle.version,
            items=[
                Item(
                    item_id=int(catalogue.ids[item]),
                    title=catalogue.titles[item],
                    genres=[
                        name
                        for name, has in zip(
                            catalogue.genre_names, catalogue.genres[item], strict=True
                        )
                        if has
                    ],
                )
                for item in found.items
            ],
        )

    return app
