"""SmartGate: 1:N face verification with a distance threshold."""

import numpy as np
import torch

from src.mining import compute_pairwise_distances
from src.models import FaceEmbeddingNet


class SmartGate:
    """1:N access gate built on a trained FaceEmbeddingNet.

    The gallery stores one embedding per enrolled person. A probe is matched to the
    closest gallery embedding (squared Euclidean distance) and accepted if that
    distance is at most ``threshold``.
    """

    def __init__(
        self, model: FaceEmbeddingNet, device: torch.device, threshold: float = 1.0
    ) -> None:
        """Initializes the gate with an empty gallery."""
        self.model = model.to(device)
        self.device = device
        self.threshold = threshold
        self.gallery = torch.empty(0)
        self.names: list[str] = []

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalized embeddings ``(N, d)`` for images ``(N, 3, H, W)``."""
        self.model.eval()
        emb_list: list[torch.Tensor] = []

        with torch.no_grad():
            for i in range(0, len(images), 64):
                batch = images[i : i + 64].to(self.device)
                emb_list.append(self.model(batch).cpu())
        return torch.cat(emb_list)

    def enroll(self, images: torch.Tensor, names: list[str]) -> None:
        """Stores one reference embedding per enrolled person."""
        if len(images) != len(names):
            raise ValueError("images and names shapes dont match")

        self.gallery = self.embed(images)
        self.names = names

    def nearest(self, images: torch.Tensor) -> tuple[list[str], torch.Tensor]:
        """Returns the closest gallery name and its squared distance for each probe."""
        if self.names == []:
            raise ValueError("gallery is empty, enroll someone first")

        probes = self.embed(images)
        b, _ = probes.shape

        dist = compute_pairwise_distances(torch.cat([probes, self.gallery]))
        dist = dist[:b, b:]

        names_list: list[str] = []
        dist_list: list[torch.Tensor] = []

        for a in range(b):
            g = int(dist[a].argmin())
            names_list.append(self.names[g])
            dist_list.append(dist[a, g])

        return names_list, torch.stack(dist_list)

    def decide(self, images: torch.Tensor) -> list[bool]:
        """Returns True (access granted) or False (access denied) for each probe."""
        _, dist = self.nearest(images)
        decisions: list[bool] = []

        for d in dist:
            decisions.append(bool(d <= self.threshold))

        return decisions


def threshold_sweep(
    authorized_dist: np.ndarray, impostor_dist: np.ndarray, thresholds: np.ndarray
) -> dict[str, np.ndarray]:
    """Computes TAR, FAR, FRR and balanced accuracy for every threshold.

    Args:
        authorized_dist: Minimum gallery distances of authorized probes.
        impostor_dist: Minimum gallery distances of impostor probes.
        thresholds: Candidate thresholds ``tau``.

    Returns:
        Dictionary with arrays ``tar``, ``far``, ``frr`` and ``balanced_accuracy``,
        each of the same length as ``thresholds``.
    """
    tar_list, far_list = [], []

    for t in thresholds:
        tar_list.append((authorized_dist <= t).mean())
        far_list.append((impostor_dist <= t).mean())

    tar = np.array(tar_list)
    far = np.array(far_list)
    return {"tar": tar, "far": far, "frr": 1 - tar, "balanced_accuracy": (tar + 1 - far) / 2}
