# 0004. Search exactly by default and keep HNSW as an option

Status: accepted, 2026-12-23

## Context

The guideline asks for an approximate index. MovieLens 1M has 3,883 movies, and one matrix product scores them all.

## Options

- `hnswlib`. PyPI has only a source package, so every install needs a compiler.
- `faiss-cpu`. Ready-made wheels, with exact and HNSW indexes.
- No approximate index.

## Decision

Exact search in numpy is the default. HNSW from `faiss-cpu` sits behind the same interface: `index: {impl: hnsw}` on an embedding retriever. ALS comes from `implicit`, which also has a wheel.

`recsys bench` measured both, top 100, one query at a time, on a laptop with an Intel Core i7-10510U ([full table](../../reports/ml-1m/serving.md)):

| Vectors | Exact p50 | HNSW p50 | HNSW recall |
|---|---|---|---|
| ALS, 3,883 movies | 0.1 ms | 0.2 ms | 0.999 |
| Two-tower, 3,883 movies | 0.2 ms | 0.2 ms | 0.831 |
| Made up, 50,000 items | 0.8 ms | 0.2 ms | 0.998 |

## Consequences

- On this catalogue HNSW gains nothing, and with the two-tower vectors it loses 17% of the candidates.
- The likely cause is the popularity bias in the extra vector dimension. The graph is searched by inner product on vectors of different lengths, which it handles less well than unit vectors. Raising `ef_search` to 512 only reached 0.857. This was not investigated further. Anyone who switches the two-tower to HNSW should fix it first, for example with the usual reduction to Euclidean distance.
- At 50,000 made-up items HNSW is four times as fast but takes 14 seconds to build.
