# pretrain.py
import copy
import math
import os
import random
from data.dataset import MultimodalFSLDataset
from data.samplers import (
    BaseImageRandomAugSampler,
    ClassBalancedAugSampler,
    EpisodicBatchSampler,
)
from data.transforms import get_graph_transform, get_vision_transform
from models.encoders.cnn_encoder import VisionEncoder
from models.encoders.gnn_encoder import (
    GraphEncoder,
    compute_cross_transformer_reconstruction_distance,
)
from models.multimodal_network import MultimodalFewShotNetwork
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch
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
  batched_graphs = Batch.from_data_list(data_list)
  return vision_batch, batched_graphs, targets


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


class NodeBDCPool(nn.Module):
  """Brownian Distance Covariance pooling over variable-size shock graphs."""

  def __init__(self, in_dim, proj_dim=64):
    super().__init__()
    self.proj = nn.Linear(in_dim, proj_dim, bias=False)
    self.proj_dim = proj_dim
    self.out_dim = proj_dim * (proj_dim + 1) // 2
    triu_r, triu_c = torch.triu_indices(proj_dim, proj_dim)
    self.register_buffer("triu_r", triu_r)
    self.register_buffer("triu_c", triu_c)

  def forward(self, h_nodes, batch):
    B = int(batch.max().item() + 1)
    H, M = to_dense_batch(self.proj(h_nodes), batch, batch_size=B)  # [B, N, D]
    # Transpose to [B, D, N] so pairwise distances are between channel profiles
    X = H.transpose(1, 2)
    X = X * M.unsqueeze(1).type_as(X)
    xx = (X * X).sum(dim=-1, keepdim=True)
    dist_sq = (
        xx + xx.transpose(1, 2) - 2.0 * torch.bmm(X, X.transpose(1, 2))
    ).clamp(min=1e-6)
    eye = torch.eye(self.proj_dim, dtype=torch.bool, device=X.device).unsqueeze(0)
    A = torch.sqrt(dist_sq).masked_fill(eye, 0.0)
    # Double centering
    row_mean = A.mean(dim=-1, keepdim=True)
    col_mean = A.mean(dim=-2, keepdim=True)
    tot_mean = A.mean(dim=(-1, -2), keepdim=True)
    B_mat = -(A - row_mean - col_mean + tot_mean)
    return B_mat[:, self.triu_r, self.triu_c]


class SupConLoss(nn.Module):
  """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)."""

  def __init__(self, temperature=0.1):
    super().__init__()
    self.temperature = float(temperature)

  def forward(self, features, labels):
    z = F.normalize(features, p=2, dim=-1)
    B = z.size(0)
    sim = torch.matmul(z, z.t()) / self.temperature
    logits_mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & logits_mask

    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim) * logits_mask.float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))

    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
      return z.sum() * 0.0
    mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_cnt[valid]
    return -mean_log_prob_pos.mean()


class ModelEMA:
  """Exponential Moving Average of model weights."""

  def __init__(self, model, decay=0.995):
    self.ema = copy.deepcopy(model).eval()
    self.decay = float(decay)
    for p in self.ema.parameters():
      p.requires_grad = False

  @torch.no_grad()
  def update(self, model):
    for ema_p, p in zip(self.ema.parameters(), model.parameters()):
      ema_p.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)
    for ema_b, b in zip(self.ema.buffers(), model.buffers()):
      ema_b.data.copy_(b.data)


class GraphClassificationModel(nn.Module):

  def __init__(self, cfg, app_feat_dim=0):
    super().__init__()
    num_classes = int(cfg.dataset.num_classes)
    p_cfg = cfg.get("pretrain", {})
    self.use_bdc = bool(p_cfg.get("use_bdc", False))
    self.use_supcon = bool(p_cfg.get("use_supcon", False))
    self.use_mae = bool(p_cfg.get("use_mae", False))
    self.mae_mask_ratio = float(p_cfg.get("mae_mask_ratio", 0.20))
    self.mae_gamma = float(p_cfg.get("mae_gamma", 2.0))

    self.encoder = GraphEncoder(
        node_feat_dim=cfg.model.node_feat_dim,
        edge_feat_dim=cfg.model.edge_feat_dim,
        hidden_dim=cfg.model.graph_hidden_dim,
        edge_prop_mode=cfg.model.edge_prop_mode,
        num_layers=cfg.model.num_layers,
        gnn_dropout=cfg.model.gnn_dropout,
        norm_type=cfg.model.norm_type,
        pooling_method=cfg.model.pooling_method,
        train_eps=cfg.model.train_eps,
        use_input_mlp=cfg.model.use_input_mlp,
        use_jk=cfg.model.use_jk,
        use_reconstruction_dist=cfg.model.use_reconstruction_dist,
        use_global_dist=cfg.model.use_global_dist,
        app_feat_dim=app_feat_dim,
        app_mlp_dim=cfg.model.app_mlp_dim,
        app_graph_dropout=cfg.model.app_graph_dropout,
        use_app_node_input=cfg.model.use_app_node_input,
        use_app_edges=cfg.model.use_app_edges,
        gnn_center_mode=cfg.model.get("gnn_center_mode", "ema"),
    )

    if self.use_bdc:
      bdc_dim = int(p_cfg.get("bdc_dim", 64))
      self.bdc_pool = NodeBDCPool(self.encoder.out_dim, proj_dim=bdc_dim)
      cls_in_dim = self.bdc_pool.out_dim
    else:
      self.bdc_pool = None
      cls_in_dim = self.encoder.out_dim

    scale = float(cfg.model.pretrain_cosine_scale)
    self.classifier = NormalizedLinear(cls_in_dim, num_classes, scale=scale)

    # Throwaway 2-layer MLP for SupCon (discarded before Stage 2)
    if self.use_supcon:
      self.supcon_proj = nn.Sequential(
          nn.Linear(self.encoder.out_dim, self.encoder.out_dim),
          nn.ReLU(),
          nn.Linear(self.encoder.out_dim, 128),
      )
    else:
      self.supcon_proj = None

    # Throwaway GraphMAE mask token + 2-layer MLP decoder (0 test-time params)
    if self.use_mae:
      node_dim = int(cfg.model.node_feat_dim)
      self.mae_mask_token = nn.Parameter(torch.zeros(1, node_dim))
      nn.init.normal_(self.mae_mask_token, std=0.02)
      self.mae_decoder = nn.Sequential(
          nn.Linear(self.encoder.out_dim, self.encoder.out_dim),
          nn.ReLU(),
          nn.Linear(self.encoder.out_dim, node_dim),
      )
    else:
      self.mae_mask_token = None
      self.mae_decoder = None

  def forward(self, graph_batch):
    mae_loss = None
    if self.use_mae and self.training and self.mae_mask_ratio > 0.0:
      x_orig = graph_batch.x
      mask = torch.rand(x_orig.size(0), device=x_orig.device) < self.mae_mask_ratio
      if mask.any():
        x_masked = x_orig.clone()
        x_masked[mask] = self.mae_mask_token.expand(int(mask.sum().item()), -1).type_as(x_masked)
        graph_batch.x = x_masked
        z_pool, h_nodes = self.encoder(graph_batch, return_nodes=True)
        graph_batch.x = x_orig
        x_pred = self.mae_decoder(h_nodes[mask])
        cos_sim = F.cosine_similarity(x_pred, x_orig[mask], dim=-1)
        mae_loss = ((1.0 - cos_sim).clamp(min=0.0) ** self.mae_gamma).mean()
      else:
        z_pool, h_nodes = self.encoder(graph_batch, return_nodes=True)
        mae_loss = h_nodes.sum() * 0.0
    else:
      z_pool, h_nodes = self.encoder(graph_batch, return_nodes=True)

    cls_feat = (
        self.bdc_pool(h_nodes, graph_batch.batch) if self.use_bdc else z_pool
    )
    logits = self.classifier(cls_feat)
    z_con = self.supcon_proj(z_pool) if self.use_supcon else None
    return logits, z_pool, z_con, mae_loss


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
    encoder, val_loader, n_way, n_shot, n_query, device,
    vision_encoder=None, use_dist_recon=False,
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

    if use_dist_recon:
      _, h_nodes = encoder(graph_batch, return_nodes=True)
      b_idx = graph_batch.batch
      s_mask = b_idx < n_support
      q_mask = ~s_mask
      dist = compute_cross_transformer_reconstruction_distance(
          h1_final=h_nodes[q_mask],
          h2_final=h_nodes[s_mask],
          batch1=b_idx[q_mask] - n_support,
          batch2=b_idx[s_mask],
          N_query=n_way * n_query,
          N_support=n_support,
          use_global_dist=encoder.use_global_dist,
          paired=False,
      )
      if n_shot > 1:
        dist = dist.view(dist.size(0), n_way, n_shot).mean(dim=-1)
      preds = (-dist).argmax(dim=-1)
    else:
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
  p_cfg = cfg.get("pretrain", {})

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
  val_every = max(1, int(p_cfg.get("val_every", 1)))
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

  use_supcon = bool(p_cfg.get("use_supcon", False))
  use_base_sampler = bool(p_cfg.get("use_base_image_sampler", True))

  if use_supcon:
    k_per_class = int(p_cfg.get("supcon_k", 4))
    batch_sampler = ClassBalancedAugSampler(
        train_set.labels, train_set.base_names,
        batch_size=batch_size, k_per_class=k_per_class,
    )
    train_loader = DataLoader(
        train_set, batch_sampler=batch_sampler, num_workers=num_workers,
        collate_fn=pretrain_collate, pin_memory=True,
        persistent_workers=(num_workers > 0), worker_init_fn=seed_worker,
    )
    print(
        f"--> [Sampler] ClassBalancedAugSampler (P={batch_size // k_per_class}, "
        f"K={k_per_class}, {len(batch_sampler)} batches/ep)"
    )
  elif use_base_sampler:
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
  else:
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        collate_fn=pretrain_collate, pin_memory=True,
        persistent_workers=(num_workers > 0), worker_init_fn=seed_worker, generator=g,
    )

  val_sampler = EpisodicBatchSampler(
      val_set.labels, val_set.base_names, val_n_way, val_n_shot, val_n_query, val_episodes
  )
  val_loader = DataLoader(
      val_set, batch_sampler=val_sampler, collate_fn=val_episodic_collate,
      num_workers=num_workers, pin_memory=True,
  )

  model = GraphClassificationModel(cfg, app_feat_dim=app_feat_dim).to(device)
  model_ema = (
      ModelEMA(model, decay=float(p_cfg.get("ema_decay", 0.995)))
      if bool(p_cfg.get("use_ema", False))
      else None
  )

  # Optional Born-Again Self-Distillation (BAN / DKD / CosFeat) Teacher
  teacher = None
  distill_path = p_cfg.get("distill_teacher_path", None)
  distill_mode = str(p_cfg.get("distill_mode", "kl")).lower()
  distill_alpha = float(p_cfg.get("distill_alpha", 0.5))
  distill_temp = float(p_cfg.get("distill_temp", 2.0))
  distill_dkd_beta = float(p_cfg.get("distill_dkd_beta", 8.0))
  distill_feat_weight = float(p_cfg.get("distill_feat_weight", 0.5))
  if distill_path:
    t_ckpt = torch.load(distill_path, map_location="cpu", weights_only=False)
    t_cfg = t_ckpt.get("cfg", cfg)
    teacher = GraphClassificationModel(t_cfg, app_feat_dim=app_feat_dim).to(device)
    enc_state = {
        k.replace("graph_encoder.", ""): v
        for k, v in t_ckpt["model_state_dict"].items()
    }
    teacher.encoder.load_state_dict(enc_state, strict=False)
    if "classifier_state_dict" not in t_ckpt:
      raise KeyError(
          f"Teacher checkpoint {distill_path} missing 'classifier_state_dict'!"
      )
    teacher.classifier.load_state_dict(t_ckpt["classifier_state_dict"])
    if teacher.bdc_pool is not None and "bdc_pool_state_dict" in t_ckpt:
      teacher.bdc_pool.load_state_dict(t_ckpt["bdc_pool_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
      p.requires_grad = False
    print(
        f"--> [BAN Self-Distillation] Loaded frozen teacher from {distill_path} "
        f"(mode={distill_mode}, alpha={distill_alpha}, T={distill_temp})"
    )

  lr = float(cfg.training.lr)
  wd = float(cfg.training.weight_decay)
  optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
  scheduler = optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=epochs, eta_min=1e-6
  )

  label_smoothing = float(p_cfg.get("label_smoothing", 0.0))
  criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
  supcon_criterion = (
      SupConLoss(temperature=float(p_cfg.get("supcon_temp", 0.1)))
      if use_supcon
      else None
  )
  supcon_weight = float(p_cfg.get("supcon_weight", 0.5))
  mae_weight = float(p_cfg.get("mae_weight", 0.25))

  best_val_acc = 0.0
  ckpt_path = os.path.join(save_dir, "checkpoints", "best_model.pth")

  print("\n" + "=" * 80)
  print(
      f"  STAGE-1 PRETRAINING ({modality.upper()} | {epochs} Ep | val_every={val_every} | "
      f"Batch {batch_size} | Center={cfg.model.get('gnn_center_mode', 'ema')})"
  )
  print(
      f"  LS={label_smoothing} | EMA={model_ema is not None} | SupCon={use_supcon} | "
      f"BDC={model.use_bdc} | MAE={model.use_mae} (m={model.mae_mask_ratio}, w={mae_weight}) | "
      f"BAN={teacher is not None} ({distill_mode if teacher is not None else 'off'})"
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
      logits, z_pool, z_con, mae_loss = model(graphs)
      ce_loss = criterion(logits, targets)

      if teacher is not None:
        with torch.no_grad():
          t_logits, t_z_pool, _, _ = teacher(graphs)
        if distill_mode == "dkd":
          kd_loss = _dkd_loss(
              logits, t_logits, targets,
              alpha=1.0, beta=distill_dkd_beta, temp=distill_temp,
          )
          loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kd_loss
        else:
          kl_loss = F.kl_div(
              F.log_softmax(logits / distill_temp, dim=-1),
              F.softmax(t_logits / distill_temp, dim=-1),
              reduction="batchmean",
          ) * (distill_temp ** 2)
          loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kl_loss
          if distill_mode == "kl_feat":
            feat_loss = (1.0 - F.cosine_similarity(z_pool, t_z_pool, dim=-1)).mean()
            loss = loss + distill_feat_weight * feat_loss
      else:
        loss = ce_loss

      if mae_loss is not None:
        loss = loss + mae_weight * mae_loss

      if supcon_criterion is not None and z_con is not None:
        loss = loss + supcon_weight * supcon_criterion(z_con, targets)

      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
      optimizer.step()
      if model_ema is not None:
        model_ema.update(model)

      acc = (logits.argmax(dim=-1) == targets).float().mean().item() * 100.0
      train_losses.append(loss.item())
      train_accs.append(acc)
      pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{acc:.2f}%"})

    scheduler.step()
    should_val = (epoch % val_every == 0) or (epoch == epochs)

    if should_val:
      eval_model = model_ema.ema if model_ema is not None else model
      val_acc, val_ci = validate_few_shot(
          eval_model.encoder, val_loader, val_n_way, val_n_shot, val_n_query,
          device, vision_encoder=vision_encoder, use_dist_recon=False,
      )
      print(
          f"Epoch {epoch:03d}/{epochs:03d} | Loss: {np.mean(train_losses):.4f} | "
          f"Train Acc: {np.mean(train_accs):.2f}% | "
          f"Novel Val Global 1-NN: {val_acc:.2f}% ± {val_ci:.2f}% | "
          f"LR: {optimizer.param_groups[0]['lr']:.6f}"
      )

      if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_dict = {
            "epoch": epoch,
            "model_state_dict": {
                f"graph_encoder.{k}": v
                for k, v in eval_model.encoder.state_dict().items()
            },
            "classifier_state_dict": eval_model.classifier.state_dict(),
            "best_val_acc": best_val_acc,
            "cfg": cfg,
        }
        if eval_model.bdc_pool is not None:
          save_dict["bdc_pool_state_dict"] = eval_model.bdc_pool.state_dict()
        torch.save(save_dict, ckpt_path)
        print(f"  -> [SAVED NEW BEST] Novel Val Global 1-NN: {best_val_acc:.2f}%\n")

  # Final Dual Eval on Best Checkpoint (Global 1-NN + Zero-Shot dist_recon)
  best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  model.encoder.load_state_dict(
      {k.replace("graph_encoder.", ""): v for k, v in best_ckpt["model_state_dict"].items()},
      strict=False,
  )
  zs_acc, zs_ci = validate_few_shot(
      model.encoder, val_loader, val_n_way, val_n_shot, val_n_query,
      device, vision_encoder=vision_encoder, use_dist_recon=True,
  )
  print("\n" + "=" * 80)
  print(
      f"Pre-Training Complete! Peak Val Global 1-NN: {best_val_acc:.2f}% | "
      f"Zero-Shot dist_recon: {zs_acc:.2f}% ± {zs_ci:.2f}%"
  )
  print(f"Best Model Saved to: {ckpt_path}")
  print("=" * 80)
