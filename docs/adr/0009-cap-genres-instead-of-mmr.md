# 0009. Re-rank with a genre cap instead of MMR

Status: accepted, 2026-12-23

## Context

The ranker's top 10 can fill up with one genre. Two re-rankers trade some of its order for variety. Both were compared on the validation window, before the test window was scored ([validation report](../../reports/ml-1m-val/results.md)).

| Re-ranker | nDCG@10 | Genre distance |
|---|---|---|
| none | 0.1813 | 0.688 |
| MMR, relevance 0.8 | 0.1838 | 0.721 |
| MMR, relevance 0.7 | 0.1816 | 0.742 |
| Genre cap, 4 per genre | 0.1832 | 0.772 |
| Genre cap, 3 per genre | 0.1751 | 0.818 |

## Decision

A cap of 4 movies per genre. On validation it gave the most variety among the settings that did not lower nDCG@10. The rule is also easy to explain to somebody who asks why a movie was skipped.

## Consequences

- On the test window the cap did cost accuracy: 0.003 nDCG@10, with a 95% interval from 0.0002 to 0.0058. Genre distance rose from 0.709 to 0.774. The setting stays, since choosing again after seeing the test window would spoil it.
- A movie with several genres uses up several allowances.
- MMR remains available as `reranker: {impl: mmr}`.
