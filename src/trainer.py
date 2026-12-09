"""Training loop for triplet metric learning."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.losses import TripletMarginLoss
from src.metrics import VerificationMetrics, evaluate_verification, generate_evaluation_pairs
from src.models import FaceEmbeddingNet

Miner = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class EpochStats:
    """Container for per-epoch training and validation metrics.

    Attributes:
        train_loss: Average triplet margin loss across processed training batches.
        active_triplets_ratio: Fraction in ``[0.0, 1.0]`` of mined triplets that violated
            the margin (``d(a, p) - d(a, n) + margin > 0``).
        val_accuracy: Best 1:1 verification accuracy on validation pairs.
        val_auc: ROC Area Under the Curve on validation pairs.
        val_eer: Equal Error Rate on validation pairs (lower is better).
        val_margin: Separation gap ``mean_neg_dist - mean_pos_dist`` on validation pairs.
        epoch: 1-based epoch index.
        is_best: ``True`` if this epoch achieved the best monitored validation score so far.
    """

    train_loss: float
    active_triplets_ratio: float
    val_accuracy: float
    val_auc: float
    val_eer: float
    val_margin: float
    epoch: int = 0
    is_best: bool = False


class MetricTrainer:
    """Trains a FaceEmbeddingNet with online triplet mining."""

    def __init__(
        self,
        model: FaceEmbeddingNet,
        miner: Miner,
        loss_fn: TripletMarginLoss,
        train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
        backbone_lr: float = 1e-4,
        head_lr: float = 1e-3,
        checkpoint_dir: Path | None = None,
    ) -> None:
        """Initializes the trainer and the optimizer."""
        self.model = model.to(device)
        self.miner = miner
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir

        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.model.backbone.parameters(), "lr": backbone_lr},
                {"params": self.model.projection_head.parameters(), "lr": head_lr},
            ],
        )

    def train_epoch(self) -> tuple[float, float]:
        """Runs one training epoch and returns (average loss, active triplets ratio)."""
        self.model.train()

        total_loss = 0.0
        total_active = 0.0
        n_batches = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            emb = self.model(images)
            a, p, n = self.miner(emb, labels)
            if len(a) == 0:
                continue

            losses = self.loss_fn(a, p, n)
            loss = losses.mean()
            active = (losses > 0).float().mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_active += active.item()
            n_batches += 1

        if n_batches == 0:
            return 0.0, 0.0
        return total_loss / n_batches, total_active / n_batches

    def evaluate(self) -> VerificationMetrics:
        """Computes 1:1 verification metrics on the validation set."""
        self.model.eval()

        emb_list: list[torch.Tensor] = []
        labels_list: list[torch.Tensor] = []
        with torch.no_grad():
            for images, labels in self.val_loader:
                emb = self.model(images.to(self.device))
                emb_list.append(emb.cpu())
                labels_list.append(labels)

        distances, matches = generate_evaluation_pairs(
            torch.cat(emb_list), torch.cat(labels_list), num_pairs=1000, seed=42
        )
        return evaluate_verification(distances, matches)

    def fit(self, epochs: int) -> list[EpochStats]:
        """Trains for the given number of epochs and returns per-epoch statistics."""
        history: list[EpochStats] = []
        best_auc = -1.0

        for epoch in range(1, epochs + 1):
            train_loss, active_ratio = self.train_epoch()
            val = self.evaluate()

            is_best = val.auc > best_auc
            if is_best:
                best_auc = val.auc
                if self.checkpoint_dir is not None:
                    self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(self.model.state_dict(), self.checkpoint_dir / "best_model.pt")

            stats = EpochStats(
                train_loss=train_loss,
                active_triplets_ratio=active_ratio,
                val_accuracy=val.best_accuracy,
                val_auc=val.auc,
                val_eer=val.eer,
                val_margin=val.mean_neg_dist - val.mean_pos_dist,
                epoch=epoch,
                is_best=is_best,
            )
            history.append(stats)

        return history
