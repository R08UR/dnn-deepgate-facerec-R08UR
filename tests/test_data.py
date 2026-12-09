import pytest

from src.data import PKBatchSampler

IDENTITIES = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [8, 9, 10, 11]}


def test_sampler_p_too_small():
    with pytest.raises(ValueError):
        PKBatchSampler(IDENTITIES, p=1, k=2)


def test_sampler_k_too_small():
    with pytest.raises(ValueError):
        PKBatchSampler(IDENTITIES, p=2, k=1)


def test_sampler_bad_batches_per_epoch():
    with pytest.raises(ValueError):
        PKBatchSampler(IDENTITIES, p=2, k=2, batches_per_epoch=0)


def test_sampler_empty_identity():
    with pytest.raises(ValueError):
        PKBatchSampler({0: [0, 1], 1: []}, p=2, k=2)


def test_sampler_fewer_identities_than_p():
    with pytest.raises(ValueError):
        PKBatchSampler(IDENTITIES, p=4, k=2)
