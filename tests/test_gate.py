import pytest
import torch

from src.gate import SmartGate
from src.models import FaceEmbeddingNet


def make_gate():
    return SmartGate(FaceEmbeddingNet(pretrained=False), torch.device("cpu"))


def test_gate_empty_gallery():
    gate = make_gate()
    with pytest.raises(ValueError):
        gate.nearest(torch.randn(2, 3, 128, 128))


def test_gate_images_names_mismatch():
    gate = make_gate()
    with pytest.raises(ValueError):
        gate.enroll(torch.randn(2, 3, 128, 128), ["A"])
