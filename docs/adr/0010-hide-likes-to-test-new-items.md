# 0010. Test new items by hiding likes

Status: accepted, 2026-12-23

## Context

New movies need a place before anyone likes them. Only 99 likes in the test window go to movies that had none before, which is too few to compare methods.

## Decision

Report those, and add a simulation: remove every event of a random 10% of the liked movies, refit both embedding models, and check where the hidden movies land for users who went on to like them. The models as fitted with those likes show what is lost.

## Consequences

- The simulation covers over 6,000 likes in the test window.
- Hidden movies include popular ones. Movies that are really new differ, so the two cases are reported apart.
- It costs one more fit of each embedding model per evaluation.
