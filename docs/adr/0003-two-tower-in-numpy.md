# 0003. Write the two-tower model in numpy

Status: accepted, 2026-12-23

## Context

The project has to train on a machine with 2 CPUs and 836 MB of memory. PyTorch does not fit that budget.

## Options

- PyTorch as an optional extra. Two code paths, one of them never run here.
- A small network in numpy with gradients written by hand.
- Matrix factorization only.

## Decision

numpy. Both towers are a sum of embeddings, one residual ReLU layer and scaling to length 1. The loss is a softmax over the items of the batch, corrected for how often popular items turn up as negatives (Yi et al., 2019). Item popularity is a learned bias, stored as one extra vector dimension so that inner product search still works.

## Consequences

- A test compares every gradient with finite differences.
- Adding a layer means deriving its gradient. A sequential model would be the point to move to a framework.
- The user side only sees likes that came before the predicted one, as it will when serving.
- Half of the ids are hidden during training, so an item without likes can be placed by genre and decade.
