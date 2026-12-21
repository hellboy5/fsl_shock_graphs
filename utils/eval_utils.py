# utils/eval_utils.py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from data.samplers import EpisodicBatchSampler
from .collate import collate_multimodal
from .seed import seed_worker


def per_vector_center_l2(x: torch.Tensor) -> torch.Tensor:
    """
    Stateless, domain-agnostic per-vector channel centering + L2 normalization
    (DeepEMD / SimpleShot-free CL2N alternative).
    """
    x = x - x.mean(dim=-1, keepdim=True)
    return F.normalize(x, p=2, dim=-1)


def build_locked_episodic_loader(
    dataset,
    n_way: int = 5,
    k_shot: int = 1,
    q_query: int = 15,
    n_episodes: int = 600,
    seed: int = 42,
    num_workers: int = 4,
):
    """
    Pre-generates and locks `n_episodes` fixed episodes so validation accuracy
    is 100% comparable across epochs (eliminates Winner's Curse selection bias).
    """
    rng_state = np.random.get_state()
    np.random.seed(seed)
    sampler = EpisodicBatchSampler(
        labels=dataset.labels,
        base_names=dataset.base_names,
        n_way=n_way,
        k_shot=k_shot,
        q_query=q_query,
        episodes_per_epoch=n_episodes,
    )
    locked_episodes = list(sampler)
    np.random.set_state(rng_state)

    return DataLoader(
        dataset,
        batch_sampler=locked_episodes,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_multimodal,
        worker_init_fn=seed_worker,
    )


def _derange_graphs_cross_class(
    graphs: Batch,
    n_way: int,
    k_shot: int,
    q_query: int,
    rng: np.random.RandomState,
) -> Batch:
    """
    Cross-class graph derangement for Null-Graph causal evaluation.
    Support draws from other-class support graphs (no duplicates); queries draw
    independently from other-class query graphs (0% same-class or support-query leakage).
    """
    data_list = graphs.to_data_list()
    expected = n_way * (k_shot + q_query)
    if len(data_list) != expected or n_way < 2:
        raise ValueError(
            f"Expected {expected} graphs (n_way={n_way}, k_shot={k_shot}, q_query={q_query}), "
            f"got {len(data_list)}."
        )

    n_s = n_way * k_shot
    qry_cls = [c for c in range(n_way) for _ in range(q_query)]

    while True:
        perm = rng.permutation(n_way)
        if not (perm == np.arange(n_way)).any():
            break
    sup_src = [
        int(perm[c]) * k_shot + int(j)
        for c in range(n_way)
        for j in rng.permutation(k_shot)
    ]

    other_qry_pool = {
        c: [n_s + i for i, k in enumerate(qry_cls) if k != c]
        for c in range(n_way)
    }
    qry_src = [int(rng.choice(other_qry_pool[c])) for c in qry_cls]

    return Batch.from_data_list([data_list[i] for i in sup_src + qry_src])


@torch.no_grad()
def evaluate_1nn(
    model,
    loader,
    n_way: int,
    k_shot: int,
    q_query: int,
    device,
    shuffle_graphs: bool = False,
):
    """
    Strictly inductive Global 1-NN (nearest class centroid) evaluation using
    `per_vector_center_l2`. Supports `shuffle_graphs=True` for Null-Graph tests.

    Returns:
        (mean_acc_pct, ci95_pct)
    """
    model.eval()
    accs = []
    n_support = n_way * k_shot
    rng = np.random.RandomState(0)
    query_targets = (
        torch.arange(n_way, device=device)
        .unsqueeze(1)
        .repeat(1, q_query)
        .view(-1)
    )

    for imgs, graphs, _ in loader:
        if imgs is not None:
            imgs = imgs.to(device, non_blocking=True)
        if graphs is not None:
            if shuffle_graphs:
                graphs = _derange_graphs_cross_class(graphs, n_way, k_shot, q_query, rng)
            graphs = graphs.to(device, non_blocking=True)

        feats = model.forward_features(imgs=imgs, graphs=graphs)
        feats = per_vector_center_l2(feats)

        support = feats[:n_support].view(n_way, k_shot, -1)
        prototypes = F.normalize(support.mean(dim=1), p=2, dim=-1)  # [N, D]
        queries = feats[n_support:]  # [N * Q, D]

        logits = queries @ prototypes.t()
        preds = logits.argmax(dim=-1)
        accs.append((preds == query_targets).float().mean().item() * 100.0)

    accs = np.asarray(accs, dtype=np.float64)
    mean_acc = float(accs.mean())
    ci95 = float(1.96 * accs.std(ddof=1) / np.sqrt(len(accs))) if len(accs) > 1 else 0.0
    return mean_acc, ci95
