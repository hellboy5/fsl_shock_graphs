# utils/collate.py
import torch
from torch_geometric.data import Batch


def collate_multimodal(batch):
    """
    Unified, modality-agnostic collation for both Stage-1 pretraining and
    Stage-2 episodic batches.

    Returns:
        imgs:   Tensor [B, 3, H, W] or None (when modality == 'graph')
        graphs: PyG Batch or None (when modality == 'vision')
        labels: Tensor [B]
    """
    has_img = hasattr(batch[0], "x_img") and batch[0].x_img is not None
    has_graph = hasattr(batch[0], "x") and batch[0].x is not None

    imgs = torch.stack([d.x_img for d in batch], dim=0) if has_img else None
    graphs = (
        Batch.from_data_list(batch, exclude_keys=["x_img"])
        if has_graph
        else None
    )
    labels = torch.cat([d.y for d in batch], dim=0)
    return imgs, graphs, labels
