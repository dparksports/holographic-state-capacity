# Extension: the paper's own decoder

Written and committed after the pre-registered run (`results/mistral-7b-v0.1`) was complete and
before any dictionary run. It adds to PREREGISTRATION.md, which stays as committed.

## Why

The pre-registered decoder compares each readout with all n stored values. The paper's cleanup
compares with a small dictionary of 50 to 100 primitives. With M candidates instead of n, a query
with a weak readout has fewer chances to be beaten, so capacity should rise. The first run showed
why that matters: in HRR a query's margin, in units of one wrong candidate's standard deviation,
is Normal with mean sqrt(d/n) and standard deviation 1, so the 99% line is set by how many wrong
candidates the least lucky few percent of queries face.

## Runs

Identical to the pre-registered run in every other respect (`python -I run.py all --dictionary M`):

- `--dictionary 100`, the paper's setting;
- `--dictionary 16`, a deliberately small dictionary: the best case for the claim.

Every value is one of the M primitives, drawn with replacement. The decoder chooses among the M.
Keys and the dictionary are disjoint sets of pool items.

## Predictions

7. With M = 100, HRR capacity rises to between 0.0625 d and 0.125 d. FHRR is at least HRR's.
8. With M = 16, HRR capacity rises to between 0.125 d and 0.25 d.
9. FHRR capacity does not pass 512 items at any dimension, whichever dictionary: above a few
   hundred items the limit is coherent crosstalk in the memory, which a smaller decoder does not
   remove.
10. Whitened keys still match random keys. Real keys still fall for FHRR and do not for HRR.
11. Attention is still perfect.

## Decision rule

The pre-registration's rule, applied to each dictionary: the claim "capacity k is about 0.10 to
0.15 times d" is supported when N*99 / d lies in [0.10, 0.15] at every dimension, partly supported
in [0.05, 0.25], and not supported otherwise.

If it is supported with M = 100 and not with n candidates, the paper's number is right for its own
decoder and should say so. The state can then hold only M distinct values however many pairs it
stores, which is a different claim from standing in for attention over a context of n items.

## What would change my mind

- No rise with M = 16 would mean the limit is in the memory, not the decoder, and prediction 9
  would then apply to HRR as well.
- A rise on real keys alone would mean anisotropy helps when values repeat.
