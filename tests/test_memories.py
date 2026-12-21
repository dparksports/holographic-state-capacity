"""The four memories on synthetic vectors: sanity floors and the crosstalk law."""

import math

import pytest
import torch
import torch.nn.functional as F

from exp_capacity import memories
from exp_capacity.experiment import decode


def items(count, dim, seed):
    """Two disjoint sets of unit vectors: keys, then values."""
    vectors = F.normalize(torch.randn(2 * count, dim, generator=torch.Generator().manual_seed(seed)), dim=1)
    return vectors[:count], vectors[count:]


def recall_of(readout, values):
    correct, margin, fidelity = decode(readout, values, torch.arange(readout.shape[0]))
    return correct.float().mean().item(), margin.mean().item(), fidelity.mean().item()


def fhrr_items(count, dim, seed, offset_seed):
    keys, values = items(count, dim, seed)
    offset = memories.random_phase_offset(dim, offset_seed)
    scale = 0.6 * math.sqrt(dim)
    encode = lambda x: memories.phase_encode(x, offset, scale)  # noqa: E731
    return encode(keys), encode(values), memories.to_real_space(encode(values))


def test_softmax_attention_returns_the_exact_value_for_an_exact_query():
    keys, values = items(64, 512, 1)
    recall, margin, fidelity = recall_of(memories.softmax_readout(keys, values, keys, beta=64.0), values)
    assert recall == 1.0
    assert margin > 0.5          # the gap to the best wrong value, whose cosine can reach about 0.1
    assert fidelity > 0.999


def test_linear_attention_recalls_a_small_load():
    keys, values = items(8, 2048, 2)
    recall, _, _ = recall_of(memories.linear_readout(keys, values, keys), values)
    assert recall >= 0.99


def test_hrr_single_pair_reads_back_blurred_by_the_autocorrelation():
    """Real HRR binding is not unitary: one pair reads back with cosine about 1/sqrt(2)."""
    keys, values = items(1, 4096, 3)
    readout = memories.hrr_readout(keys, values, keys)
    assert 0.6 < F.cosine_similarity(readout, values).item() < 0.8


def test_hrr_recalls_a_small_load():
    keys, values = items(8, 1024, 4)
    recall, _, _ = recall_of(memories.hrr_readout(keys, values, keys), values)
    assert recall >= 0.98


def test_hrr_fails_at_one_item_per_dimension():
    keys, values = items(1024, 1024, 4)
    recall, _, _ = recall_of(memories.hrr_readout(keys, values, keys[:64]), values)
    assert recall < 0.25


def test_hrr_readout_fidelity_follows_the_inverse_square_root_law():
    """Crosstalk from n-1 other pairs makes the readout correlate about 1/sqrt(n) with the truth."""
    ratios = []
    for n in (64, 256, 1024):
        keys, values = items(n, 2048, 5)
        _, _, fidelity = recall_of(memories.hrr_readout(keys, values, keys[:64]), values)
        ratios.append(fidelity * math.sqrt(n))
    assert all(0.7 < ratio < 1.3 for ratio in ratios), ratios


def test_phase_encode_has_unit_modulus_and_is_deterministic():
    vectors = F.normalize(torch.randn(16, 512, generator=torch.Generator().manual_seed(6)), dim=1)
    offset = memories.random_phase_offset(512, 7)
    scale = 0.6 * math.sqrt(512)
    encoded = memories.phase_encode(vectors, offset, scale)
    assert torch.allclose(encoded.abs(), torch.ones_like(encoded.abs()))
    assert torch.equal(encoded, memories.phase_encode(vectors, offset, scale))


def test_phase_encode_leaves_unrelated_vectors_nearly_orthogonal_and_exact_queries_identical():
    """Agreement of unrelated vectors is about exp(-pi^2 sigma^2), so keys do not leak coherently."""
    vectors = F.normalize(torch.randn(256, 4096, generator=torch.Generator().manual_seed(6)), dim=1)
    offset = memories.random_phase_offset(4096, 7)
    encoded = memories.phase_encode(vectors, offset, 0.6 * math.sqrt(4096))
    agreement = (encoded @ encoded.conj().T).real / 4096
    upper = agreement[torch.triu(torch.ones_like(agreement), diagonal=1) > 0]
    assert upper.mean().item() < 0.05                    # coherent part: about 0.03
    assert upper.abs().max().item() < 0.12               # largest fluctuation among 32,640 pairs
    assert torch.allclose(memories.phase_encode(vectors[:1], offset, 0.6 * math.sqrt(4096))[0], encoded[0])


def test_fhrr_unbinding_is_exact_for_a_single_pair():
    zkeys, zvalues, candidates = fhrr_items(1, 2048, 8, 9)
    readout = memories.fhrr_readout(zkeys, zvalues, zkeys)
    assert torch.allclose(readout, candidates, atol=1e-4)


def test_fhrr_recalls_a_small_load():
    zkeys, zvalues, candidates = fhrr_items(8, 1024, 11, 12)
    recall, _, _ = recall_of(memories.fhrr_readout(zkeys, zvalues, zkeys), candidates)
    assert recall >= 0.98


def test_fhrr_fails_at_one_item_per_dimension():
    zkeys, zvalues, candidates = fhrr_items(1024, 1024, 11, 12)
    recall, _, _ = recall_of(memories.fhrr_readout(zkeys, zvalues, zkeys[:64]), candidates)
    assert recall < 0.25


def test_decode_reports_margin_and_fidelity():
    _, values = items(5, 64, 12)
    correct, margin, fidelity = decode(values, values, torch.arange(5))
    assert correct.all()
    assert (margin > 0).all()
    assert torch.allclose(fidelity, torch.ones(5), atol=1e-5)


@pytest.mark.parametrize(
    "arm, n, dim",
    [("softmax", 65536, 4096), ("linear", 65536, 4096), ("hrr", 65536, 4096), ("fhrr", 65536, 4096)],
)
def test_readout_cost_orders_the_memories(arm, n, dim):
    costs = {name: memories.readout_flops(name, n, dim) for name in ("softmax", "linear", "hrr", "fhrr")}
    assert costs["softmax"] == costs["linear"] == 4.0 * n * dim
    assert costs["softmax"] > costs["hrr"] > costs["fhrr"] > 0


def test_readout_cost_rejects_unknown_memory():
    with pytest.raises(ValueError):
        memories.readout_flops("unknown", 16, 16)
