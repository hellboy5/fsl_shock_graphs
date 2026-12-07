# train.py
import os
import random
from data.dataset import MultimodalFSLDataset
from data.samplers import EpisodicBatchSampler
from data.transforms import get_graph_transform, get_vision_transform
from models.multimodal_network import MultimodalFewShotNetwork
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.data import Batch


def seed_worker(worker_id):
  worker_seed = torch.initial_seed() % (2**32)
  np.random.seed(worker_seed)
  random.seed(worker_seed)


def collate_fn(data_list):
  has_images = (
      hasattr(data_list[0], 'x_img') and data_list[0].x_img is not None
  )

  if has_images:
    images = torch.stack([data.x_img for data in data_list])
    for data in data_list:
      del data.x_img
  else:
    images = None

  batched_graphs = Batch.from_data_list(data_list)
  return {'image': images, 'graph': batched_graphs}


def calculate_accuracy(logits, targets):
  pred = logits.argmax(dim=1)
  return (pred == targets).float().mean().item() * 100.0


def _build_vision_sgd(model, cfg):
  """Routes unfrozen vision_encoder Conv2d params into SGD with optional layer-wise LRs."""
  vision_named = [
      (n, p)
      for n, p in model.named_parameters()
      if p.requires_grad and 'vision_encoder' in n
  ]
  if not vision_named:
    return None, None, {}

  stage_lrs = getattr(cfg.training, 'vision_stage_lrs', None)
  base_v_lr = float(cfg.training.vision_lr)
  if stage_lrs is not None:
    stage_lrs = [float(x) for x in stage_lrs]
    buckets = {1: [], 2: [], 3: [], 4: [], 0: []}
    for n, p in vision_named:
      if '.layer1.' in n:
        buckets[1].append(p)
      elif '.layer2.' in n:
        buckets[2].append(p)
      elif '.layer3.' in n:
        buckets[3].append(p)
      elif '.layer4.' in n:
        buckets[4].append(p)
      else:
        buckets[0].append(p)
    v_groups = []
    for s in (1, 2, 3, 4):
      if buckets[s]:
        v_groups.append({'params': buckets[s], 'lr': stage_lrs[s - 1]})
    if buckets[0]:
      v_groups.append({'params': buckets[0], 'lr': base_v_lr})
  else:
    v_groups = [{'params': [p for _, p in vision_named], 'lr': base_v_lr}]

  v_opt = optim.SGD(v_groups, momentum=0.9, weight_decay=0.0)
  v_warmup = int(getattr(cfg.training, 'vision_warmup_epochs', 0))
  v_sched = optim.lr_scheduler.CosineAnnealingLR(
      v_opt, T_max=max(1, cfg.training.epochs - v_warmup), eta_min=1e-6
  )
  v1_anchor = {n: p.detach().clone() for n, p in vision_named}
  print(
      f'--> [Vision Optimizer: SGD] tensors={len(vision_named)} | '
      f'stage_lrs={stage_lrs if stage_lrs is not None else base_v_lr} | '
      f'l2_sp={float(getattr(cfg.training, "vision_l2_sp", 0.0))} | '
      f'warmup_epochs={v_warmup}'
  )
  return v_opt, v_sched, v1_anchor


def run_training(cfg, device):
  save_dir = cfg.training.save_dir
  os.makedirs(os.path.join(save_dir, 'checkpoints'), exist_ok=True)

  use_jitter = bool(getattr(cfg.training, 'train_jitter', False))
  v_train_transform = get_vision_transform(cfg, train_jitter=use_jitter)
  v_val_transform = get_vision_transform(cfg, train_jitter=False)
  g_transform = get_graph_transform(cfg)

  train_set = MultimodalFSLDataset(
      cfg.dataset,
      modality=cfg.model.modality,
      split='train',
      vision_transform=v_train_transform,
      graph_transform=g_transform,
  )
  val_set = MultimodalFSLDataset(
      cfg.dataset,
      modality=cfg.model.modality,
      split='val',
      vision_transform=v_val_transform,
      graph_transform=g_transform,
  )

  n_way, n_shot, n_query = cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query

  train_n_way = cfg.task.train_n_way or n_way
  train_n_query = cfg.task.train_n_query or n_query

  train_sampler = EpisodicBatchSampler(
      train_set.labels,
      train_set.base_names,
      train_n_way,
      n_shot,
      train_n_query,
      cfg.task.train_episodes,
  )
  val_sampler = EpisodicBatchSampler(
      val_set.labels,
      val_set.base_names,
      n_way,
      n_shot,
      n_query,
      cfg.task.val_episodes,
  )

  # Pre-generate fixed integer index batches for validation (~0.38 MB RAM for 600 episodes)
  rng_state_np = np.random.get_state()
  rng_state_py = random.getstate()
  np.random.seed(cfg.seed + 10000)
  random.seed(cfg.seed + 10000)
  fixed_val_episodes = list(val_sampler)
  np.random.set_state(rng_state_np)
  random.setstate(rng_state_py)
  print(
      f'--> [Validation] Locked {len(fixed_val_episodes)} fixed validation'
      ' episodes (indices only) across all epochs.'
  )

  num_workers = int(cfg.training.num_workers)
  g = torch.Generator()
  g.manual_seed(cfg.seed)

  train_loader = DataLoader(
      train_set,
      batch_sampler=train_sampler,
      collate_fn=collate_fn,
      num_workers=num_workers,
      pin_memory=True,
      persistent_workers=(num_workers > 0),
      prefetch_factor=2 if num_workers > 0 else None,
      worker_init_fn=seed_worker,
      generator=g,
  )
  val_loader = DataLoader(
      val_set,
      batch_sampler=fixed_val_episodes,
      collate_fn=collate_fn,
      num_workers=num_workers,
      pin_memory=True,
      persistent_workers=(num_workers > 0),
      prefetch_factor=2 if num_workers > 0 else None,
      worker_init_fn=seed_worker,
      generator=g,
  )

  model = MultimodalFewShotNetwork(cfg).to(device)

  # --- Warm-Start Checkpoint Loading ---
  ckpt_path = cfg.checkpoint_path
  has_loaded_checkpoint = False

  if ckpt_path:
    print(f'--> [Warm-Start] Loading pre-trained weights from: {ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    state_dict = {
        k: v for k, v in state_dict.items() if not k.startswith('classifier')
    }

    model_dict = model.state_dict()
    matched_dict = {}
    for k, v in state_dict.items():
      if k in model_dict and v.shape == model_dict[k].shape:
        matched_dict[k] = v
      elif (
          f'graph_encoder.{k}' in model_dict
          and v.shape == model_dict[f'graph_encoder.{k}'].shape
      ):
        matched_dict[f'graph_encoder.{k}'] = v
      elif (
          k.replace('graph_encoder.', '') in model_dict
          and v.shape == model_dict[k.replace('graph_encoder.', '')].shape
      ):
        matched_dict[k.replace('graph_encoder.', '')] = v

    model_dict.update(matched_dict)
    model.load_state_dict(model_dict, strict=False)
    has_loaded_checkpoint = len(matched_dict) > 0
    print(
        f'--> [Warm-Start] Successfully loaded {len(matched_dict)} /'
        f' {len(model_dict)} tensors.'
    )

  # --- Optimizer Routing (GNN = AdamW, Unfrozen Vision = SGD + L2-SP) ---
  wd = float(cfg.training.weight_decay)
  vision_optimizer, vision_scheduler, v1_anchor = _build_vision_sgd(model, cfg)
  vision_l2_sp = float(getattr(cfg.training, 'vision_l2_sp', 0.0))
  vision_warmup = int(getattr(cfg.training, 'vision_warmup_epochs', 0))
  vision_named_params = [
      (n, p)
      for n, p in model.named_parameters()
      if p.requires_grad and 'vision_encoder' in n
  ]

  if has_loaded_checkpoint and cfg.model.fsl_method == 'gmn':
    backbone_params = []
    matching_params = []

    for name, param in model.named_parameters():
      if not param.requires_grad or 'vision_encoder' in name:
        continue
      if 'app_' in name or 'pair_match_' in name:
        matching_params.append(param)
      else:
        backbone_params.append(param)

    b_lr = float(cfg.training.backbone_lr)
    m_lr = float(cfg.training.matching_lr)
    param_groups = [
        {'params': backbone_params, 'lr': b_lr, 'weight_decay': wd},
    ]
    if len(matching_params) > 0:
      param_groups.append(
          {'params': matching_params, 'lr': m_lr, 'weight_decay': wd}
      )
    optimizer = optim.AdamW(param_groups)
    print(
        '--> [Optimizer: Disentangled GMN AdamW] '
        f'backbone_lr={b_lr}, matching_head_lr={m_lr} '
        f'(matching_tensors={len(matching_params)}), '
        f'weight_decay={wd} | Scheduler: CosineAnnealingLR'
    )
  else:
    trainable_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and 'vision_encoder' not in n
    ]
    optimizer = (
        optim.AdamW(trainable_params, lr=cfg.training.lr, weight_decay=wd)
        if trainable_params
        else None
    )
    print(
        f'--> [Optimizer: AdamW] lr={cfg.training.lr}, '
        f'weight_decay={wd} | Scheduler: CosineAnnealingLR'
    )

  scheduler = (
      optim.lr_scheduler.CosineAnnealingLR(
          optimizer, T_max=cfg.training.epochs, eta_min=1e-6
      )
      if optimizer is not None
      else None
  )

  train_targets = (
      torch.arange(train_n_way)
      .repeat_interleave(train_n_query)
      .long()
      .to(device, non_blocking=True)
  )
  targets = (
      torch.arange(n_way)
      .repeat_interleave(n_query)
      .long()
      .to(device, non_blocking=True)
  )
  best_val_acc = 0.0
  co_train_alpha = float(cfg.training.co_train_alpha)

  criterion = nn.CrossEntropyLoss().to(device)

  print(
      f'--- Starting Training: {cfg.model.modality} modality | Seed: {cfg.seed}'
      f' | Co-Train Alpha: {co_train_alpha} | Jitter: {use_jitter}'
      f' | Workers: {num_workers} ---'
  )

  for epoch in range(1, cfg.training.epochs + 1):
    model.train()
    train_accs, train_losses = [], []
    step_vision = vision_optimizer is not None and epoch > vision_warmup

    for batch in train_loader:
      if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
      if vision_optimizer is not None:
        vision_optimizer.zero_grad(set_to_none=True)

      img_batch = (
          batch['image'].to(device, non_blocking=True)
          if batch['image'] is not None
          else None
      )
      graph_batch = (
          batch['graph'].to(device, non_blocking=True)
          if batch['graph'] is not None
          else None
      )

      logits = model(img_batch, graph_batch, train_n_way, n_shot)
      loss = criterion(logits, train_targets)

      # Dual-Loss Co-Training: Direct auxiliary supervision on the GNN branch
      gnn_logits = model.last_gnn_logits
      if co_train_alpha > 0.0 and gnn_logits is not None:
        gnn_loss = criterion(gnn_logits, train_targets)
        loss = loss + co_train_alpha * gnn_loss

      # L2-SP Weight Tether for unfrozen ResNet-12 Conv2d layers
      if step_vision and vision_l2_sp > 0.0:
        l2_sp_loss = sum(
            (p - v1_anchor[n]).pow(2).sum() for n, p in vision_named_params
        )
        loss = loss + 0.5 * vision_l2_sp * l2_sp_loss

      loss.backward()

      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
      if optimizer is not None:
        optimizer.step()
      if step_vision:
        vision_optimizer.step()

      train_losses.append(loss.item())
      train_accs.append(calculate_accuracy(logits, train_targets))

    model.eval()
    val_accs, gnn_val_accs = [], []
    with torch.no_grad():
      for batch in val_loader:
        img_batch = (
            batch['image'].to(device, non_blocking=True)
            if batch['image'] is not None
            else None
        )
        graph_batch = (
            batch['graph'].to(device, non_blocking=True)
            if batch['graph'] is not None
            else None
        )

        logits = model(img_batch, graph_batch, n_way, n_shot)
        val_accs.append(calculate_accuracy(logits, targets))
        if model.last_gnn_logits is not None:
          gnn_val_accs.append(
              calculate_accuracy(model.last_gnn_logits, targets)
          )

    mean_val_acc = float(np.mean(val_accs))
    current_lr = (
        optimizer.param_groups[0]['lr']
        if optimizer is not None
        else vision_optimizer.param_groups[-1]['lr']
    )
    v_lr_str = (
        f' | V-LR: {vision_optimizer.param_groups[-1]["lr"]:.6f}'
        if step_vision
        else (' | V-LR: WARMUP' if vision_optimizer is not None else '')
    )
    gnn_val_str = (
        f' | GNN Val: {np.mean(gnn_val_accs):.2f}%' if gnn_val_accs else ''
    )
    print(
        f'Epoch {epoch:03d} | Train Loss: {np.mean(train_losses):.4f} | Train'
        f' Acc: {np.mean(train_accs):.2f}%{gnn_val_str} | Val Acc:'
        f' {mean_val_acc:.2f}% | LR: {current_lr:.6f}{v_lr_str}',
        flush=True,
    )

    if mean_val_acc > best_val_acc:
      best_val_acc = mean_val_acc
      torch.save(
          {
              'epoch': epoch,
              'model_state_dict': model.state_dict(),
              'best_val_acc': best_val_acc,
              'cfg': cfg,
          },
          os.path.join(save_dir, 'checkpoints', 'best_model.pth'),
      )
      print(f' -> New Best Model Saved! ({best_val_acc:.2f}%)', flush=True)

    if scheduler is not None:
      scheduler.step()
    if step_vision:
      vision_scheduler.step()
