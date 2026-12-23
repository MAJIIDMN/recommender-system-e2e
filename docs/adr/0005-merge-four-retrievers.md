# 0005. Merge four retrievers into one pool

Status: accepted, 2026-12-23

## Context

On the validation window no single retriever wins. Recent popularity has the best recall at 100 (0.344), ALS at 500 (0.697), and co-occurrence the best nDCG@10 (0.143).

## Options

- Pick one retriever and rank its candidates.
- Take 200 candidates from each and merge them.

## Decision

Merge. Reciprocal rank fusion orders the pool, because it needs no common scale between a like count and a dot product. The score and rank from every source go to the ranker as features. The config lists the sources, so removing one is a one-line change.

## Consequences

- The pool has 360 candidates per user on average and contains 64% of the validation likes. ALS alone needs 500 for 70%.
- Serving runs four searches per request.
- Scores are standardised per user before the ranker sees them, since the retrievers are refitted for every window.
