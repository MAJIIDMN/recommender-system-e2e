# 0006. Do not use gender, age, occupation or zip code

Status: accepted, 2026-12-23

## Context

MovieLens 1M lists gender, age group, occupation and zip code for each user. They could help new users most, because nothing else is known about them.

## Decision

`users.dat` is never read. A newcomer can name genres instead, which says what they want without guessing it from who they are.

## Consequences

- Some accuracy for new users may be lost. The size of that loss was not measured.
- Leaving the columns out does not make the lists fair. Taste can stand in for age or gender, and nobody has checked quality per group.
