# 0008. Save models as versioned folders without pickles

Status: accepted, 2026-12-23

## Context

The API needs vectors, a neighbour table, the ranker and the history. Pickle would store all of it in one line, but loading a pickle can run any code.

## Decision

Each version is a folder: numpy archives read with `allow_pickle=False`, LightGBM's text format and JSON. A manifest holds the settings and a SHA-256 per file, and loading refuses a file that does not match. `CURRENT` names the version in use. A version is written aside and renamed, so a crash leaves no half model.

## Consequences

- `recsys activate v0001` rolls back. A running server keeps its model until it restarts.
- The hashes detect damage, not an attacker who can also rewrite the manifest.
- Every stage must be able to list its state as arrays.
- The folder contains MovieLens ratings, so it stays out of git and must not be published.
