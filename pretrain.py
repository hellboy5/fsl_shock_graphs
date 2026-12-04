# pretrain.py
import math
import os
import random
from data.dataset import MultimodalFSLDataset
from data.samplers import BaseImageRandomAugSampler, EpisodicBatchSampler
from data.transforms import get_graph_transform, get_vision_transform
from models.encoders.cnn_encoder import VisionEncoder
from models.encoders.gnn_encoder import GraphEncoder
from models.multimodal_network import MultimodalFewShotNetwork
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from tqdm import tqdm


def seed_worker(worker_id):
  worker_seed = torch.initial_seed() % (2**32)
  np.random.seed(worker_seed)
  random.seed(worker_seed)


def pretrain_collate(data_list):
  targets = torch.tensor([d.y.item() for d in data_list], dtype=torch.long)
  vision_batch = (
      torch.stack([d.x_img for d in data_list], dim=0)
      if hasattr(data_list[0], "x_img") and data_list[0].x_img is not None
      else None
  )
  for d in data_list:
    if hasattr(d, "x_img"):
      del d.x_img
  return vision_batch, Batch.from_data_list(data_list), targets


def val_episodic_collate(data_list):
  vision_batch = (
      torch.stack([d.x_img for d in data_list], dim=0)
      if hasattr(data_list[0], "x_img") and data_list[0].x_img is not None
      else None
  )
  for d in data_list:
    if hasattr(d, "x_img"):
      del d.x_img
  return vision_batch, Batch.from_data_list(data_list)


class NormalizedLinear(nn.Module):
  """Enforces cosine/angular classification during supervised pre-training."""

  def __init__(self, in_features, out_features, scale=10.0):
    super().__init__()
    self.scale = scale
    self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
    nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

  def forward(self, x):
    x_norm = F.normalize(x, p=2, dim=-1)
    w_norm = F.normalize(self.weight, p=2, dim=-1)
    return self.scale * F.linear(x_norm, w_norm)


class GraphClassificationModel(nn.Module):

  def __init__(self, cfg, app_feat_dim=0):
    super().__init__()
    _stage_ch = {1: 64, 2: 160, 3: 320, 4: 640}
    app_stage_dims = (
        tuple(_stage_ch[int(s)] for s in cfg.model.hc_layers)
        if app_feat_dim > 0
        else None
    )
    self.encoder = GraphEncoder(
        node_feat_dim=cfg.model.node_feat_dim,
        edge_feat_dim=cfg.model.edge_feat_dim,
        hidden_dim=cfg.model.graph_hidden_dim,
        edge_prop_mode=cfg.model.edge_prop_mode,
        num_layers=cfg.model.num_layers,
        gnn_dropout=cfg.model.gnn_dropout,
        use_global_dist=cfg.model.use_global_dist,
        app_feat_dim=app_feat_dim,
        app_mlp_dim=cfg.model.app_mlp_dim,
        app_proj_mode=getattr(cfg.model, "app_proj_mode", "flat"),
        app_stage_dims=app_stage_dims,
        app_graph_dropout=cfg.model.app_graph_dropout,
        use_app_node_input=cfg.model.use_app_node_input,
        use_app_edges=cfg.model.use_app_edges,
    )
    self.classifier = NormalizedLinear(
        self.encoder.out_dim,
        int(cfg.dataset.num_classes),
        scale=float(cfg.pretrain.cosine_scale),
    )

  def forward(self, graph_batch):
    z_pool = self.encoder(graph_batch)
    return self.classifier(z_pool)


def _build_frozen_vision_encoder(cfg, device):
  vision_encoder = VisionEncoder(
      drop_rate=cfg.model.gnn_dropout,
      hc_layers=cfg.model.hc_layers,
      hc_radius_mode=cfg.model.hc_radius_mode,
  ).to(device)
  if cfg.model.vision_checkpoint:
    MultimodalFewShotNetwork.load_checkpoint(
        None, vision_encoder.cnn, cfg.model.vision_checkpoint, "vision_encoder.cnn"
    )
  vision_encoder.eval()
  for p in vision_encoder.parameters():
    p.requires_grad = False
  return vision_encoder


@torch.no_grad()
def _attach_hypercolumns(vision_encoder, vision_batch, graph_batch):
  if vision_encoder is None or vision_batch is None:
    return graph_batch
  graph_batch.x_app = vision_encoder.extract_hypercolumns(
      vision_batch, graph_batch.pos_xyr, graph_batch.batch
  )
  return graph_batch


@torch.no_grad()
def validate_few_shot(
    encoder, val_loader, n_way, n_shot, n_query, device, vision_encoder=None
):
  encoder.eval()
  targets = torch.arange(n_way).repeat_interleave(n_query).long().to(
      device, non_blocking=True
  )
  episode_accs = []
  n_support = n_way * n_shot

  for vision_batch, graph_batch in val_loader:
    graph_batch = graph_batch.to(device, non_blocking=True)
    if vision_batch is not None:
      vision_batch = vision_batch.to(device, non_blocking=True)
      graph_batch = _attach_hypercolumns(vision_encoder, vision_batch, graph_batch)

    embeddings = F.normalize(encoder(graph_batch), p=2, dim=-1)
    support = embeddings[:n_support].view(n_way, n_shot, -1).mean(dim=1)
    prototypes = F.normalize(support, p=2, dim=-1)
    queries = embeddings[n_support:]
    preds = torch.mm(queries, prototypes.t()).argmax(dim=-1)
    episode_accs.append((preds == targets).float().mean().item() * 100.0)

  mean_acc = float(np.mean(episode_accs))
  ci = float(1.96 * (np.std(episode_accs) / np.sqrt(len(episode_accs))))
  return mean_acc, ci


def _dkd_loss(logits_s, logits_t, targets, alpha=1.0, beta=8.0, temp=4.0):
  """Decoupled Knowledge Distillation (Zhao et al., CVPR 2022)."""
  gt_mask = torch.zeros_like(logits_s, dtype=torch.bool).scatter_(
      1, targets.unsqueeze(1), True
  )
  other_mask = ~gt_mask

  pred_s = F.softmax(logits_s / temp, dim=1)
  pred_t = F.softmax(logits_t / temp, dim=1)

  p_s_cat = torch.cat(
      [(pred_s * gt_mask).sum(1, keepdim=True), (pred_s * other_mask).sum(1, keepdim=True)],
      dim=1,
  ).clamp(min=1e-7)
  p_t_cat = torch.cat(
      [(pred_t * gt_mask).sum(1, keepdim=True), (pred_t * other_mask).sum(1, keepdim=True)],
      dim=1,
  ).clamp(min=1e-7)
  tckd = F.kl_div(p_s_cat.log(), p_t_cat, reduction="batchmean") * (temp ** 2)

  log_pred_s_n = F.log_softmax(logits_s / temp - 1000.0 * gt_mask.float(), dim=1)
  pred_t_n = F.softmax(logits_t / temp - 1000.0 * gt_mask.float(), dim=1)
  nckd = F.kl_div(log_pred_s_n, pred_t_n, reduction="batchmean") * (temp ** 2)

  return alpha * tckd + beta * nckd


def run_pretraining(cfg, device):
  cfg.model.fsl_method = "protonet"
  save_dir = cfg.training.save_dir
  os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)

  modality = str(cfg.model.modality).lower()
  if modality == "vision":
    raise ValueError(
        "pretrain.py supports modality='graph' or 'multimodal' (ResNet-12 is already pretrained)."
    )

  epochs = int(cfg.training.epochs)
  batch_size = int(cfg.training.batch_size)
  num_workers = int(cfg.training.num_workers)
  val_every = max(1, int(cfg.pretrain.val_every))
  val_n_way, val_n_shot, val_n_query = (
      int(cfg.task.n_way), int(cfg.task.n_shot), int(cfg.task.n_query)
  )
  val_episodes = int(cfg.task.val_episodes)

  g_transform = get_graph_transform(cfg)
  v_transform = get_vision_transform(cfg) if modality == "multimodal" else None
  vision_encoder = (
      _build_frozen_vision_encoder(cfg, device) if modality == "multimodal" else None
  )
  app_feat_dim = vision_encoder.hc_out_dim if vision_encoder is not None else 0

  train_set = MultimodalFSLDataset(
      cfg.dataset, modality=modality, split="train",
      vision_transform=v_transform, graph_transform=g_transform,
  )
  val_set = MultimodalFSLDataset(
      cfg.dataset, modality=modality, split="val",
      vision_transform=v_transform, graph_transform=g_transform,
  )

  train_sampler = BaseImageRandomAugSampler(
      train_set.labels, train_set.base_names, shuffle=True
  )
  train_loader = DataLoader(
      train_set, batch_size=batch_size, sampler=train_sampler, drop_last=True,
      num_workers=num_workers, collate_fn=pretrain_collate, pin_memory=True,
      persistent_workers=(num_workers > 0), worker_init_fn=seed_worker,
  )
  print(
      f"--> [Sampler] BaseImageRandomAugSampler ({len(train_sampler):,} unique base images/ep)"
  )

  # Lock fixed validation episodes across all epochs (eliminates Winner's Curse)
  val_sampler = EpisodicBatchSampler(
      val_set.labels, val_set.base_names, val_n_way, val_n_shot, val_n_query, val_episodes
  )
  rng_state_np = np.random.get_state()
  rng_state_py = random.getstate()
  np.random.seed(cfg.seed + 10000)
  random.seed(cfg.seed + 10000)
  fixed_val_episodes = list(val_sampler)
  np.random.set_state(rng_state_np)
  random.setstate(rng_state_py)
  print(
      f"--> [Validation] Locked {len(fixed_val_episodes)} fixed validation episodes across all epochs."
  )

  val_loader = DataLoader(
      val_set, batch_sampler=fixed_val_episodes, collate_fn=val_episodic_collate,
      num_workers=num_workers, pin_memory=True,
  )

  model = GraphClassificationModel(cfg, app_feat_dim=app_feat_dim).to(device)

  # Optional Pure-Shape Warm-Start (e.g., G1 -> G3 Multimodal Pretraining)
  if cfg.pretrain.warm_start_path:
    ws_ckpt = torch.load(
        cfg.pretrain.warm_start_path, map_location="cpu", weights_only=False
    )
    ws_state = {
        k.replace("graph_encoder.", ""): v
        for k, v in ws_ckpt["model_state_dict"].items()
    }
    missing, unexpected = model.encoder.load_state_dict(ws_state, strict=False)
    print(
        f"--> [Warm-Start] Loaded encoder from {cfg.pretrain.warm_start_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )

  # Optional Born-Again Self-Distillation (DKD) Teacher
  teacher = None
  distill_alpha = float(cfg.pretrain.distill_alpha)
  distill_temp = float(cfg.pretrain.distill_temp)
  distill_dkd_beta = float(cfg.pretrain.distill_dkd_beta)
  if cfg.pretrain.distill_teacher_path:
    t_ckpt = torch.load(
        cfg.pretrain.distill_teacher_path, map_location="cpu", weights_only=False
    )
    teacher = GraphClassificationModel(cfg, app_feat_dim=app_feat_dim).to(device)
    enc_state = {
        k.replace("graph_encoder.", ""): v
        for k, v in t_ckpt["model_state_dict"].items()
    }
    teacher.encoder.load_state_dict(enc_state, strict=False)
    teacher.classifier.load_state_dict(t_ckpt["classifier_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
      p.requires_grad = False
    print(
        f"--> [DKD Self-Distillation] Loaded frozen teacher from "
        f"{cfg.pretrain.distill_teacher_path} "
        f"(alpha={distill_alpha}, T={distill_temp}, beta={distill_dkd_beta})"
    )

  base_lr = float(cfg.training.lr)
  ws_backbone_lr = getattr(cfg.pretrain, "warm_start_backbone_lr", None)
  if ws_backbone_lr is not None:
    backbone_params, fresh_params = [], []
    for name, p in model.named_parameters():
      if not p.requires_grad:
        continue
      if name.startswith("encoder.") and not name.startswith("encoder.app_"):
        backbone_params.append(p)
      else:
        fresh_params.append(p)
    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": float(ws_backbone_lr)},
            {"params": fresh_params, "lr": base_lr},
        ],
        weight_decay=float(cfg.training.weight_decay),
    )
    print(
        f"--> [Optimizer] Differential LR: backbone={float(ws_backbone_lr):.1e} "
        f"({len(backbone_params)} tensors) | app+cls={base_lr:.1e} ({len(fresh_params)} tensors)"
    )
  else:
    optimizer = optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(cfg.training.weight_decay),
    )

  scheduler = optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=epochs, eta_min=1e-6
  )
  criterion = nn.CrossEntropyLoss()

  best_val_acc = 0.0
  ckpt_path = os.path.join(save_dir, "checkpoints", "best_model.pth")

  print("\n" + "=" * 80)
  print(
      f"  STAGE-1 PRETRAINING ({modality.upper()} | {epochs} Ep | val_every={val_every} | "
      f"Batch {batch_size} | DKD={teacher is not None})"
  )
  print("=" * 80)

  for epoch in range(1, epochs + 1):
    model.train()
    train_losses, train_accs = [], []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs:03d} [Train]")
    for vision_batch, graphs, targets in pbar:
      graphs = graphs.to(device, non_blocking=True)
      targets = targets.to(device, non_blocking=True)
      if vision_batch is not None:
        vision_batch = vision_batch.to(device, non_blocking=True)
        graphs = _attach_hypercolumns(vision_encoder, vision_batch, graphs)

      optimizer.zero_grad(set_to_none=True)
      logits = model(graphs)
      ce_loss = criterion(logits, targets)

      if teacher is not None:
        with torch.no_grad():
          t_logits = teacher(graphs)
        kd_loss = _dkd_loss(
            logits, t_logits, targets,
            alpha=1.0, beta=distill_dkd_beta, temp=distill_temp,
        )
        loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kd_loss
      else:
        loss = ce_loss

      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
      optimizer.step()

      acc = (logits.argmax(dim=-1) == targets).float().mean().item() * 100.0
      train_losses.append(loss.item())
      train_accs.append(acc)
      pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{acc:.2f}%"})

    scheduler.step()
    if (epoch % val_every == 0) or (epoch == epochs):
      val_acc, val_ci = validate_few_shot(
          model.encoder, val_loader, val_n_way, val_n_shot, val_n_query,
          device, vision_encoder=vision_encoder,
      )
      print(
          f"Epoch {epoch:03d}/{epochs:03d} | Loss: {np.mean(train_losses):.4f} | "
          f"Train Acc: {np.mean(train_accs):.2f}% | "
          f"Novel Val Global 1-NN: {val_acc:.2f}% ± {val_ci:.2f}% | "
          f"LR: {optimizer.param_groups[0]['lr']:.6f}"
      )

      if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": {
                    f"graph_encoder.{k}": v
                    for k, v in model.encoder.state_dict().items()
                },
                "classifier_state_dict": model.classifier.state_dict(),
                "best_val_acc": best_val_acc,
                "cfg": cfg,
            },
            ckpt_path,
        )
        print(f"  -> [SAVED NEW BEST] Novel Val Global 1-NN: {best_val_acc:.2f}%\n")

  print("\n" + "=" * 80)
  print(f"Pre-Training Complete! Peak Val Global 1-NN: {best_val_acc:.2f}%")
  print(f"Best Model Saved to: {ckpt_path}")
  print("=" * 80)
