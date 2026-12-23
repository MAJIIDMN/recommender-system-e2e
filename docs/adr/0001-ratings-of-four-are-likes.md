# 0001. Count a rating of 4 or 5 as a like

Status: accepted, 2026-12-23

## Context

The models learn from likes, but MovieLens holds ratings from 1 to 5. Nothing in the data records a movie that was shown and ignored.

## Options

- Every rating is a like. A 1-star rating then teaches the model to show more of the same.
- Ratings of 4 and 5 are likes. 57.5% of all ratings qualify.
- Predict the rating itself. That orders movies people chose to rate, which is not the task of picking ten out of 3,883.

## Decision

A rating of 4 or more is a like. Every rating, low ones included, marks a movie as seen, and seen movies are never recommended. `positive_rating` in the config changes the threshold.

## Consequences

- Low ratings reach the ranker as user and item features (`user_like_share`, `item_approval`), not as negative examples.
- A user with only low ratings has no likes and is served as a newcomer.
