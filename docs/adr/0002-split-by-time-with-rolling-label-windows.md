# 0002. Split by one moment in time and train the ranker on earlier windows

Status: accepted, 2026-12-23

## Context

A random split lets a model learn from ratings made after the ones it predicts. The ranker brings a second trap: if its training labels come from the period the retrievers were fitted on, the retrieval scores already contain the answer.

## Options

- Leave one out per user. Common in papers, but each user is cut at another moment, so item popularity leaks from the future.
- One global cut for everything, with ranker labels taken from the training period.
- One global cut, plus label windows before it, with the retrievers refitted for each window.

## Decision

The third option. In time order, the last 10% of ratings is the test window and the 10% before it is validation. The ranker learns from three earlier windows of 10% each, and for the test run also from the validation window. `History` refuses to be built from events after its `as_of` time, and every stage receives only a `History`.

## Consequences

- One training run fits the retrievers five times.
- 70% of the MovieLens 1M users gave all their ratings within one week. The label windows therefore hold few users with a past, and the last window runs from December 2000 to February 2003. Models are not updated during it.
- Settings are chosen on validation only.
