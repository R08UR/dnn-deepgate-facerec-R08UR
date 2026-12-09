import pytest
import torch

from src.mining import (
    compute_pairwise_distances,
    get_anchor_positive_and_negative_masks,
    mine_batch_hard_triplets,
    mine_random_triplets,
    mine_semi_hard_triplets,
)

EMB = torch.randn(4, 8)
LABELS = torch.tensor([0, 0, 1, 1])


def test_distances_not_2d():
    with pytest.raises(ValueError):
        compute_pairwise_distances(torch.randn(4))


def test_masks_not_1d():
    with pytest.raises(ValueError):
        get_anchor_positive_and_negative_masks(torch.tensor([[0, 1], [1, 0]]))


def test_semi_hard_bad_margin():
    with pytest.raises(ValueError):
        mine_semi_hard_triplets(EMB, LABELS, margin=0)


def test_semi_hard_bad_fallback():
    with pytest.raises(ValueError):
        mine_semi_hard_triplets(EMB, LABELS, fallback="abc")


def test_semi_hard_shape_mismatch():
    with pytest.raises(ValueError):
        mine_semi_hard_triplets(EMB, torch.tensor([0, 0, 1]))


def test_batch_hard_shape_mismatch():
    with pytest.raises(ValueError):
        mine_batch_hard_triplets(EMB, torch.tensor([0, 0, 1]))


def test_random_shape_mismatch():
    with pytest.raises(ValueError):
        mine_random_triplets(EMB, torch.tensor([0, 0, 1]))
