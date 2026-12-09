"""Online triplet mining strategies including Semi-Hard negative selection."""

from typing import Literal

import torch


def compute_pairwise_distances(embeddings: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Computes the (B, B) pairwise Euclidean distance matrix for embeddings.

    Args:
        embeddings: Tensor of shape ``(B, d)``.
        squared: If ``True``, returns squared Euclidean distances ``||u - v||^2``.
            If ``False``, returns Euclidean distances ``||u - v||``.

    Returns:
        Pairwise distance matrix of shape ``(B, B)`` with non-negative entries.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D tensor.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings should be a 2d array")

    sq = (embeddings**2).sum(dim=1)
    sq = sq[:, None] + sq[None, :] - 2 * embeddings @ embeddings.T
    sq = sq.clamp(min=0)
    if squared:
        return sq
    else:
        return torch.sqrt(sq)


def get_anchor_positive_and_negative_masks(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds boolean masks for valid positive and negative pairs in a batch.

    Args:
        labels: 1-D tensor of shape ``(B,)`` containing integer identity class IDs.

    Returns:
        A tuple ``(pos_mask, neg_mask)`` of ``(B, B)`` boolean tensors:
            - ``pos_mask[i, j]`` is ``True`` iff ``labels[i] == labels[j]`` and ``i != j``.
            - ``neg_mask[i, j]`` is ``True`` iff ``labels[i] != labels[j]``.

    Raises:
        ValueError: If ``labels`` is not a 1-D tensor.

    Notes:
        - **Self-pair exclusion:** Every sample has distance ``0`` to itself, so the
          diagonal ``(i == j)`` must be masked out of ``pos_mask``; otherwise every anchor
          would trivially pair with itself as an effortless positive.
    """

    if labels.dim() != 1:
        raise ValueError("labels should have 1 dim")

    same = labels[:, None] == labels[None, :]
    pos = same.clone()

    for i in range(len(labels)):
        pos[i, i] = False

    return pos, ~same


def mine_semi_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online semi-hard negative triplets from a mini-batch.

    Triplets ``(anchor, positive, negative)=(a,p,n)`` are mined by iterating over
    all ordered positive pairs ``(a,p)`` in the provided batch,
    and selecting the negative ``n`` to be the hardest (closest to ``a``)
    among those lying inside the semi-hard margin band:

        D(a, p) < D(a, n) < D(a, p) + margin

    where ``D(., .)`` is the squared Euclidean distance.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.
        margin: Margin threshold ``alpha > 0`` matching ``TripletMarginLoss.margin``.
        fallback: Strategy when no negative lies strictly inside the semi-hard band:
            - ``'hardest'``: Selects the closest negative ``argmin_n D(a, n)`` across all
              negatives in the batch so every ``(a, p)`` pair yields a triplet.
            - ``'none'``: Skips the ``(a, p)`` pair (strict FaceNet semi-hard mining).

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
        is the number of mined triplets. Returns ``(0, d)`` tensors if no valid triplets
        can be formed.

    Raises:
        ValueError: If ``margin <= 0``, ``fallback`` is invalid, or batch dimensions mismatch.

    Notes:
        - **Three regimes of negatives for an anchor-positive pair ``(a, p)``:**
          1. *Hard negatives* (``D(a, n) <= D(a, p)``): Closer to the anchor than the
             positive is. Produces large gradients, which can destabilize early training
             if driven by mislabeled or heavily occluded faces.
          2. *Semi-hard negatives* (``D(a, p) < D(a, n) < D(a, p) + margin``): Further
             than the positive, yet still violating the margin. Provides steady, informative
             gradients without collapse.
          3. *Easy negatives* (``D(a, n) >= D(a, p) + margin``): Already satisfy the margin
             and produce zero loss/gradient in ``TripletMarginLoss``.
        - **Why PK sampling matters:** A batch needs at least two samples per identity
          (``K >= 2``) and at least two distinct identities (``P >= 2``) so that both
          ``pos_mask`` and ``neg_mask`` are non-empty.
        - Using loops here is acceptable.
    """
    if fallback not in ("hardest", "none"):
        raise ValueError("wrong fallback value")

    if margin <= 0:
        raise ValueError("margin cannot be <= 0 ")

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings and labels shapes dont match")

    pos, neg = get_anchor_positive_and_negative_masks(labels)
    dist = compute_pairwise_distances(embeddings)

    a_list, p_list, n_list = [], [], []

    b, _ = embeddings.shape

    for a in range(b):
        for p in range(b):
            if not pos[a, p]:
                continue
            band = (neg[a]) & (dist[a] > dist[a, p]) & (dist[a] < dist[a, p] + margin)
            if any(band):
                n = int(torch.where(band, dist[a], torch.inf).argmin())

            elif fallback == "hardest":
                n = int(torch.where(neg[a], dist[a], torch.inf).argmin())
            else:
                continue

            a_list.append(a)
            p_list.append(p)
            n_list.append(n)

    if a_list == []:
        return embeddings[:0], embeddings[:0], embeddings[:0]

    return embeddings[a_list], embeddings[p_list], embeddings[n_list]


def mine_batch_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online batch-hard triplets from a mini-batch.

    For every anchor ``a`` in the batch, selects the hardest positive (the
    same-identity sample farthest from ``a``) and the hardest negative (the
    different-identity sample closest to ``a``), yielding at most one triplet
    per anchor:

        p = argmax_{p: y_p = y_a, p != a} D(a, p)
        n = argmin_{n: y_n != y_a} D(a, n)

    where ``D(., .)`` is the squared Euclidean distance.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where
        ``M <= B`` is the number of anchors with at least one positive and one
        negative in the batch. Returns ``(0, d)`` tensors if no valid triplets can
        be formed.

    Raises:
        ValueError: If ``embeddings`` and ``labels`` have mismatched batch dimensions.

    Notes:
        - Batch-hard mining (Hermans et al., 2017) focuses on the most violating
          triplet per anchor, which gives strong gradients but can be unstable
          early in training or with mislabeled samples.
    """

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings and labels shapes dont match")

    pos, neg = get_anchor_positive_and_negative_masks(labels)
    dist = compute_pairwise_distances(embeddings)

    a_list, p_list, n_list = [], [], []

    b, _ = embeddings.shape

    for a in range(b):
        if not any(pos[a]) or not any(neg[a]):
            continue

        p = int(torch.where(pos[a], dist[a], -torch.inf).argmax())
        n = int(torch.where(neg[a], dist[a], torch.inf).argmin())

        a_list.append(a)
        p_list.append(p)
        n_list.append(n)

    if a_list == []:
        return embeddings[:0], embeddings[:0], embeddings[:0]

    return embeddings[a_list], embeddings[p_list], embeddings[n_list]


def mine_random_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online random-negative triplets from a mini-batch.

    Triplets ``(anchor, positive, negative)=(a,p,n)`` are formed by iterating over
    all ordered positive pairs ``(a,p)`` in the provided batch and pairing each with
    a negative ``n`` drawn uniformly at random from the samples whose identity
    differs from the anchor's. No distances are used, so this strategy serves as an
    uninformed baseline for comparison with semi-hard and batch-hard mining.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
        is the number of ordered positive pairs in the batch. Returns ``(0, d)`` tensors
        if no valid triplets can be formed.

    Raises:
        ValueError: If ``embeddings`` and ``labels`` have mismatched batch dimensions.

    Notes:
        - Most randomly drawn negatives are easy (already beyond the margin), so a large
          fraction of triplets yields zero loss and zero gradient.
        - Reproducibility relies on the global PyTorch seed (``torch.manual_seed``).
    """
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings and labels shapes dont match")

    pos, neg = get_anchor_positive_and_negative_masks(labels)
    a_list, p_list, n_list = [], [], []

    b, _ = embeddings.shape

    for a in range(b):
        for p in range(b):
            if not pos[a, p]:
                continue

            n_candidates = neg[a].nonzero().flatten()

            if n_candidates == []:
                continue

            n = int(n_candidates[torch.randint(len(n_candidates), (1,))])
            a_list.append(a)
            p_list.append(p)
            n_list.append(n)

    if a_list == [] or p_list == [] or n_list == []:
        return embeddings[:0], embeddings[:0], embeddings[:0]

    return embeddings[a_list], embeddings[p_list], embeddings[n_list]
