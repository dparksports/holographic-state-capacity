"""Four content-addressable memories on identical inputs.

Each takes unit keys and values (n, d) and unit queries (q, d), and returns one readout
per query. Decoding (nearest candidate by cosine) is shared and lives in experiment.py.

- softmax: out = softmax(beta * K q) V                transformer attention
- linear:  out = (K q) V                              attention without the softmax
- hrr:     s = sum_i k_i (*) v_i,  r = s (*)^-1 q     Plate 1995, circular convolution
- fhrr:    s = sum_i z(k_i) z(v_i),  r = s * conj(z(q))   unit-circle complex binding

The FHRR arm follows FHRRAlgebra in Holographic-Language-for-AI: binding is element-wise
complex multiplication, unbinding is multiplication by the conjugate, and similarity is
the cosine of the concatenated real and imaginary parts.
"""

from __future__ import annotations

import math

import torch


def softmax_readout(keys: torch.Tensor, values: torch.Tensor, queries: torch.Tensor, beta: float) -> torch.Tensor:
    """Softmax attention with inverse temperature beta on unit vectors (scores are cosines)."""
    weights = torch.softmax(beta * (queries @ keys.T), dim=1)
    return weights @ values


def linear_readout(keys: torch.Tensor, values: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Similarity-weighted sum without a softmax; decoding is scale invariant."""
    return (queries @ keys.T) @ values


def hrr_readout(keys: torch.Tensor, values: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Superpose bound pairs, then unbind each query by circular correlation.

    For a single pair the readout is v (*) a, the value blurred by the autocorrelation a
    of the key: a is 1 at lag zero and carries as much energy again in its other lags, so
    a lone pair reads back with cosine about 1/sqrt(2). Real HRR binding is not unitary.
    """
    dim = keys.shape[1]
    state = (torch.fft.rfft(keys, dim=1) * torch.fft.rfft(values, dim=1)).sum(0)
    return torch.fft.irfft(torch.fft.rfft(queries, dim=1).conj() * state, n=dim, dim=1)


def random_phase_offset(dim: int, seed: int) -> torch.Tensor:
    """Fixed per-dimension phases that destructure interference between components."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(dim, generator=generator) * (2 * math.pi) - math.pi


def phase_encode(x: torch.Tensor, offset: torch.Tensor, scale: float) -> torch.Tensor:
    """Real vectors to unit-modulus phasors: exp(i * (offset + pi * scale * x)).

    Two phasors agree to within cos(pi * scale * (x_j - y_j)) averaged over components,
    so the similarity depends only on differences and an exact cue unbinds exactly.
    For unit vectors, scale = sigma * sqrt(dim) gives the phases a standard deviation of
    sigma (in units of pi); two unrelated vectors then agree to within exp(-pi^2 sigma^2),
    about 0.03 at sigma = 0.6. Phases are not clipped: clipping would reintroduce a
    common component and with it coherent crosstalk between unrelated items.
    """
    phase = offset + math.pi * scale * x
    return torch.polar(torch.ones_like(phase), phase)


def to_real_space(z: torch.Tensor) -> torch.Tensor:
    """The framework's interface: [Re z, Im z], on which cosine similarity is computed."""
    return torch.cat((z.real, z.imag), dim=-1)


def fhrr_readout(zkeys: torch.Tensor, zvalues: torch.Tensor, zqueries: torch.Tensor) -> torch.Tensor:
    """Superpose element-wise products, unbind with the conjugate key, return real space."""
    state = (zkeys * zvalues).sum(0)
    return to_real_space(zqueries.conj() * state)


def readout_flops(arm: str, n: int, dim: int) -> float:
    """Floating-point operations to produce one readout, excluding the shared decoder.

    Cleanup against n candidates costs a further 2 * n * dim for every memory, so it is
    reported separately and never counted in a memory's favour.
    """
    if arm in ("softmax", "linear"):
        return 4.0 * n * dim            # scores, then the weighted sum of values
    if arm == "hrr":
        return 15.0 * dim * math.log2(dim)   # three real FFTs of length dim
    if arm == "fhrr":
        return 12.0 * dim               # encode, one complex multiply, real space
    raise ValueError("unknown memory: %s" % arm)
