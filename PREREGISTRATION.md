# Pre-registration

Written and committed before any real embedding was loaded. The unit tests ran on
synthetic vectors only. If the run deviates from this file, the deviation is recorded in
the results page with its reason.

## Question

The paper claims that a fixed-size holographic state (binding and superposition plus
cleanup over a small dictionary) can stand in for softmax attention over a context of
n items, with capacity of about 0.10 to 0.15 items per dimension. This experiment measures
that capacity directly, on real token embeddings, against attention on identical inputs.

## Task

Associative recall under load. Store n key-value pairs. Query with keys. Decode the
readout by nearest candidate (cosine) among the n values. Score recall@1.

## Conditions

- **Embeddings:** `mistralai/Mistral-7B-v0.1`, embedding width 4,096. Llama-3, the paper's
  model, is gated and no access token was available; Mistral-7B is ungated and has the
  same width. Items are the word-like tokens (pure lowercase letters, three or more),
  mirroring the polysemy experiment in Holographic-Language-for-AI.
- **Loads:** n = 16, 32, 64, ... up to the largest power of two for which 2n word-like
  tokens exist.
- **Dimensions:** d = 256, 512, 1,024, 2,048, 4,096, by projection onto the top principal
  components of the pool.
- **Key geometries:**
  - `real`: PCA scores, rows normalised (the anisotropy of the model is kept);
  - `whitened`: the same scores with each component scaled to unit variance, rows normalised;
  - `random`: standard-normal unit vectors (the case the theory assumes).
- **Memories**, all on identical keys, values, queries and decoder:
  - `softmax`: softmax attention, inverse temperature swept over 12 values and the best kept;
  - `linear`: similarity-weighted sum without the softmax;
  - `hrr`: real holographic reduced representations (Plate 1995), circular convolution;
  - `fhrr`: frequency HRR with unit-circle complex binding, following `FHRRAlgebra` in
    Holographic-Language-for-AI (bind by complex multiplication, unbind by the conjugate,
    similarity on the concatenated real and imaginary parts). Real vectors are encoded as
    phasors with phase standard deviation 0.6 (in units of pi), so two unrelated vectors
    agree to within about 0.03.
- **Repeats:** 20 seeds per condition; up to 256 queries per trial.
- **Decoding:** nearest of the n values by cosine. The same decoder serves every memory,
  and its cost (2 n d per query) is reported separately and never counted in a memory's favour.

Two facts fixed before the run, both found by the unit tests:

1. Real HRR binding is not unitary. A single pair reads back with cosine about 0.71, so
   `hrr` starts from a lower fidelity than `fhrr`.
2. A narrow phase encoding makes even unrelated vectors 33% similar, and the query then
   retrieves a third of every other value. The encoding above avoids that.

## Measures

- recall@1 by n, mean and standard deviation over seeds;
- capacity N*99: the largest n whose mean recall is at least 99% (N*90 likewise);
- fidelity: cosine of the readout with the true value, and the slope of its log against log n;
- readout cost per query in floating-point operations.

## Predictions

1. **Sanity floor.** At n = 16 every memory recalls at least 99% in every geometry.
2. **Attention ceiling.** `softmax` recalls 100% at every n, d and geometry: an exact
   query is its own nearest key, so attention cannot fail once the temperature is swept.
3. **Bundle capacity on random keys.** For `hrr` and `fhrr`, N*99 lies near d / (2 ln n):
   about 0.14 d at d = 256 falling to about 0.085 d at d = 4,096. The two stay within a
   factor of two of each other, `hrr` the lower.
4. **Anisotropy.** Capacity on `real` keys is lower than on `random` keys, because
   correlated keys leak other pairs' values into the readout. `whitened` recovers most of
   it: N*99(whitened) / N*99(random) is at least 0.7. How far `real` falls is the one
   outcome I cannot predict.
5. **Fidelity law.** For the bundles, fidelity falls as n^(-1/2): log-log slope of
   -0.5 within 0.1. For `softmax` it stays at 1.
6. **Linear attention.** Its fidelity falls as (1 + n/d)^(-1/2), so its capacity is off
   the top of the grid for d of 1,024 and above, at a readout cost of 4 n d per query,
   the same as `softmax`.

## Decision rule for the paper's claim

The claim is "capacity k is about 0.10 to 0.15 times d".

- **Supported** for a geometry when N*99 / d lies in [0.10, 0.15] at every dimension.
- **Partly supported** when it lies in [0.05, 0.25].
- **Not supported** otherwise.

The wider thesis, that real embeddings can be bound without preprocessing, is supported
when N*99(real) / N*99(random) is at least 0.5. If it holds only after whitening, the
claim narrows to whitened embeddings. If the bundle holds under 0.05 d on whitened
embeddings, the fixed-size state is a small cache and the thesis should change from
replacing attention to sitting in front of it.

## What would change my mind

- `real` matching or beating `whitened` would mean anisotropy does not drive crosstalk.
- Any `softmax` failure would mean the decoder or the temperature sweep is flawed.
- A bundle capacity above 0.25 d would mean the cleanup is easier than the theory assumes
  (too few near-duplicate candidates) and the task needs a harder candidate set.
