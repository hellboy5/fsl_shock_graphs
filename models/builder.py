# models/builder.py
import math
import torch
from omegaconf import OmegaConf

from models.encoders.gnn_encoder import GraphEncoder
from models.encoders.vision_encoder import VisionEncoder
from models.multimodal_network import MultimodalNetwork


def build_model(model_cfg):
    """Instantiates GraphEncoder, VisionEncoder, or MultimodalNetwork from `cfg.model`."""
    modality = model_cfg.modality
    if modality == "graph":
        return GraphEncoder(
            node_in_dim=model_cfg.node_in_dim,
            edge_in_dim=model_cfg.edge_in_dim,
            hidden_dim=model_cfg.hidden_dim,
            num_layers=model_cfg.num_layers,
            edge_prop_mode=model_cfg.edge_prop_mode,
            dropout=model_cfg.dropout,
        )
    if modality == "vision":
        return VisionEncoder(
            dropblock_keep_prob=model_cfg.dropblock_keep_prob,
        )
    if modality == "multimodal":
        return MultimodalNetwork(
            g1_ckpt=model_cfg.g1_ckpt,
            gnn_drop_p=model_cfg.gnn_drop_p,
            min_sigma_cells=model_cfg.min_sigma_cells,
            dropblock_keep_prob=model_cfg.dropblock_keep_prob,
            unfreeze_gnn_epoch=model_cfg.unfreeze_gnn_epoch,
            gnn_node_in_dim=model_cfg.gnn.node_in_dim,
            gnn_edge_in_dim=model_cfg.gnn.edge_in_dim,
            gnn_hidden_dim=model_cfg.gnn.hidden_dim,
            gnn_num_layers=model_cfg.gnn.num_layers,
            gnn_edge_prop_mode=model_cfg.gnn.edge_prop_mode,
        )
    raise ValueError(f"Unsupported model.modality: '{modality}'")


def build_optimizers(stage_cfg, model, head):
    """
    Builds `(main_opt, main_sched, aux_opt, aux_sched)`.
    `aux_opt` is created only when `stage_cfg.gnn_lr > 0` on a multimodal model.
    """
    main_params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())

    if stage_cfg.optimizer == "sgd":
        main_opt = torch.optim.SGD(
            main_params,
            lr=stage_cfg.lr,
            momentum=stage_cfg.momentum,
            weight_decay=stage_cfg.weight_decay,
            nesterov=True,
        )
    elif stage_cfg.optimizer == "adamw":
        main_opt = torch.optim.AdamW(
            main_params,
            lr=stage_cfg.lr,
            weight_decay=stage_cfg.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported stage.optimizer: '{stage_cfg.optimizer}'")

    epochs = int(stage_cfg.epochs)
    warmup = int(stage_cfg.warmup_epochs)

    def _lr_lambda(ep):
        if warmup > 0 and ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    main_sched = torch.optim.lr_scheduler.LambdaLR(main_opt, lr_lambda=_lr_lambda)

    aux_opt, aux_sched = None, None
    if hasattr(model, "gnn") and stage_cfg.gnn_lr > 0.0:
        aux_opt = torch.optim.AdamW(
            model.gnn.parameters(),
            lr=stage_cfg.gnn_lr,
            weight_decay=stage_cfg.gnn_weight_decay,
        )
        aux_sched = torch.optim.lr_scheduler.CosineAnnealingLR(aux_opt, T_max=epochs)

    return main_opt, main_sched, aux_opt, aux_sched


def load_checkpoint(ckpt_path: str, device):
    """
    Reconstructs a self-describing Gold checkpoint directly from `ckpt["model_cfg"]`.
    Returns `(model, ckpt)`.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = OmegaConf.create(ckpt["model_cfg"])
    if model_cfg.modality == "multimodal":
        model_cfg.g1_ckpt = ""  # G1 weights are already inside model_state_dict
    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model, ckpt
