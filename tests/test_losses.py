import pytest
import torch

from src.losses import TripletMarginLoss


def test_loss_bad_margin():
    with pytest.raises(ValueError):
        TripletMarginLoss(margin=0)


def test_loss_bad_reduction():
    with pytest.raises(ValueError):
        TripletMarginLoss(reduction="avg")


def test_loss_not_2d():
    loss_fn = TripletMarginLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.randn(4), torch.randn(4), torch.randn(4))


def test_loss_shape_mismatch():
    loss_fn = TripletMarginLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.randn(4, 2), torch.randn(4, 2), torch.randn(3, 2))
