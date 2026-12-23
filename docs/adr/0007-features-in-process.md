# 0007. Keep features in memory instead of Redis

Status: accepted, 2026-12-23

## Context

The guideline suggests Redis for online features. Features here change only when a model is trained.

## Options

- Redis next to the API. It needs another process, a client and a story for a feature set that does not match the model.
- Compute features at start-up from the history in the model folder.

## Decision

`FeatureBuilder` builds its tables from a `History`, and the API does that when it loads a model. Evaluation uses the same class, so training and serving cannot disagree.

## Consequences

- Features and model always come from the same version.
- A new rating has no effect until the next training. Redis becomes worthwhile when features must change between trainings, or when several API processes should share them.
