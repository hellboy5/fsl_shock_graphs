# models/multimodal_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from models.encoders.cnn_encoder import VisionEncoder
from models.encoders.gnn_encoder import GraphEncoder
from models.heads import FewShotClassifier


class MultimodalFewShotNetwork(nn.Module):
  """Top-level Few-Shot Network for Shock Graphs & Visual Hypercolumns."""

  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.modality = cfg.model.modality
    self.fsl_method = cfg.model.fsl_method
    self.last_gnn_logits = None

    # --- 1. Vision Pathway ---
    self.hc_unfreeze_layers = [int(s) for s in cfg.model.hc_unfreeze_layers]
    if self.modality in ['vision', 'multimodal']:
      self.vision_encoder = VisionEncoder(
          drop_rate=cfg.model.gnn_dropout,
          hc_layers=cfg.model.hc_layers,
          hc_radius_mode=cfg.model.hc_radius_mode,
      )
      if cfg.model.vision_checkpoint:
        self.load_checkpoint(
            self.vision_encoder.cnn, cfg.model.vision_checkpoint, 'vision_encoder.cnn'
        )
      self.vision_encoder.eval()
      for p in self.vision_encoder.parameters():
        p.requires_grad = False

      if len(self.hc_unfreeze_layers) > 0:
        stage_blocks = {
            1: self.vision_encoder.cnn.layer1,
            2: self.vision_encoder.cnn.layer2,
            3: self.vision_encoder.cnn.layer3,
            4: self.vision_encoder.cnn.layer4,
        }
        unfrozen_cnt = 0
        for s in self.hc_unfreeze_layers:
          for _, m in stage_blocks[s].named_modules():
            if isinstance(m, nn.Conv2d):
              for p in m.parameters():
                p.requires_grad = True
                unfrozen_cnt += 1
        print(
            f'--> [MultimodalNetwork] Vision BN frozen; unfroze {unfrozen_cnt} '
            f'Conv2d tensors in stages {self.hc_unfreeze_layers}.'
        )
      else:
        print('--> [MultimodalNetwork] Vision encoder frozen.')

    # --- 2. Graph / GMN Pathway ---
    if self.modality in ['graph', 'multimodal']:
      app_feat_dim = (
          self.vision_encoder.hc_out_dim if self.modality == 'multimodal' else 0
      )
      _stage_ch = {1: 64, 2: 160, 3: 320, 4: 640}
      app_stage_dims = (
          tuple(_stage_ch[int(s)] for s in cfg.model.hc_layers)
          if self.modality == 'multimodal'
          else None
      )
      self.graph_encoder = GraphEncoder(
          node_feat_dim=cfg.model.node_feat_dim,
          edge_feat_dim=cfg.model.edge_feat_dim,
          hidden_dim=cfg.model.graph_hidden_dim,
          edge_prop_mode=cfg.model.edge_prop_mode,
          num_layers=cfg.model.num_layers,
          gnn_dropout=cfg.model.gnn_dropout,
          use_global_dist=cfg.model.use_global_dist,
          use_pairwise_gmn=cfg.model.use_pairwise_gmn,
          pairwise_start_layer=cfg.model.pairwise_start_layer,
          app_feat_dim=app_feat_dim,
          app_mlp_dim=cfg.model.app_mlp_dim,
          app_proj_mode=getattr(cfg.model, 'app_proj_mode', 'flat'),
          app_stage_dims=app_stage_dims,
          app_graph_dropout=cfg.model.app_graph_dropout,
          use_app_node_input=cfg.model.use_app_node_input,
          use_app_edges=cfg.model.use_app_edges,
      )

    # --- 3. Few-Shot Metric Head ---
    self.scale = float(cfg.model.gmn_dist_scale)
    self.cnn_scale = float(cfg.model.cnn_dist_scale)
    self.chamfer_scale = float(cfg.model.chamfer_dist_scale)
    self.mm_cnn_weight = float(cfg.model.mm_cnn_weight)
    self.mm_chamfer_weight = float(cfg.model.mm_chamfer_weight)

    if self.fsl_method == 'gmn':
      if self.modality not in ['graph', 'multimodal']:
        raise ValueError(
            "fsl_method='gmn' requires graph inputs (modality='graph' or 'multimodal')."
        )
      classifier_method = 'protonet'
    else:
      classifier_method = self.fsl_method

    self.classifier = FewShotClassifier(
        method=classifier_method,
        distance='cosine',
        scale=self.scale,
    )

  def train(self, mode: bool = True):
    """Keeps frozen vision encoder BatchNorm and DropBlock in eval mode during training."""
    super().train(mode)
    if self.modality in ['vision', 'multimodal']:
      self.vision_encoder.eval()
    return self

  def load_checkpoint(self, module, path, target_name):
    print(f'--> [MultimodalNetwork] Loading {target_name} weights from: {path}')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
      for key in ('model_state_dict', 'params', 'model', 'state_dict', 'encoder'):
        if key in ckpt and isinstance(ckpt[key], dict):
          state = ckpt[key]
          break

    prefixes = (
        f'{target_name}.', 'vision_encoder.cnn.', 'vision_encoder.',
        'graph_encoder.', 'feature_extractor.', 'model.', 'module.',
        'encoder.', 'features.', 'cnn.', 'backbone.',
    )

    raw_clean = {}
    for k, v in state.items():
      if any(skip in k for skip in ('classifier', 'fc', 'linear', 'num_batches_tracked')):
        continue
      clean_k = k
      changed = True
      while changed:
        changed = False
        for prefix in prefixes:
          if clean_k.startswith(prefix):
            clean_k = clean_k[len(prefix):]
            changed = True
      raw_clean[clean_k] = v

    target_dict = {
        k: v for k, v in module.state_dict().items() if 'num_batches_tracked' not in k
    }

    matched = {}
    for clean_k, v in raw_clean.items():
      if clean_k in target_dict and v.shape == target_dict[clean_k].shape:
        matched[clean_k] = v
      elif f'cnn.{clean_k}' in target_dict and v.shape == target_dict[f'cnn.{clean_k}'].shape:
        matched[f'cnn.{clean_k}'] = v

    if len(matched) < len(target_dict):
      raw_vals = list(raw_clean.values())
      tgt_keys = list(target_dict.keys())
      if len(raw_vals) == len(tgt_keys) and all(
          raw_vals[i].shape == target_dict[tgt_keys[i]].shape
          for i in range(len(tgt_keys))
      ):
        matched = dict(zip(tgt_keys, raw_vals))

    module.load_state_dict(matched, strict=False)
    print(
        f'--> [MultimodalNetwork] Loaded {len(matched)} / {len(target_dict)}'
        f' layers for {target_name}.'
    )

  @staticmethod
  def _per_vector_center(x):
    """Stateless, cross-domain-safe per-vector channel centering."""
    return x - x.mean(dim=-1, keepdim=True)

  def _compute_chamfer_max_dist(self, batch_q, batch_s, n_query, n_support):
    """Bidirectional Top-1 ChamferMax cosine distance on centered shock hypercolumns."""
    x_q_c = self._per_vector_center(batch_q.x_app)
    x_s_c = self._per_vector_center(batch_s.x_app)
    X_q, M_q = to_dense_batch(x_q_c, batch_q.batch, batch_size=n_query)
    X_s, M_s = to_dense_batch(x_s_c, batch_s.batch, batch_size=n_support)

    X_q_n = F.normalize(X_q, p=2, dim=-1)
    X_s_n = F.normalize(X_s, p=2, dim=-1)
    cos_sim = torch.einsum('qid, sjd -> qsij', X_q_n, X_s_n)

    max_q2s = cos_sim.masked_fill(~M_s.unsqueeze(0).unsqueeze(2), -1e9).max(dim=-1).values
    err_q = (2.0 - 2.0 * max_q2s).masked_fill(~M_q.unsqueeze(1), 0.0)
    d_q2s = err_q.sum(dim=-1) / M_q.sum(dim=-1, keepdim=True).clamp(min=1.0)

    max_s2q = cos_sim.masked_fill(~M_q.unsqueeze(1).unsqueeze(3), -1e9).max(dim=-2).values
    err_s = (2.0 - 2.0 * max_s2q).masked_fill(~M_s.unsqueeze(0), 0.0)
    d_s2q = err_s.sum(dim=-1) / M_s.sum(dim=-1, keepdim=True).t().clamp(min=1.0)
    return 0.5 * (d_q2s + d_s2q)

  def attach_node_hypercolumns(self, vision_batch, graph_batch):
    """Samples (x, y, r) hypercolumns from vision_batch onto graph_batch."""
    need_grad = len(self.hc_unfreeze_layers) > 0
    with torch.set_grad_enabled(need_grad and self.training):
      x_app = self.vision_encoder.extract_hypercolumns(
          vision_batch, graph_batch.pos_xyr, graph_batch.batch
      )

    graph_batch.x_app = x_app
    if hasattr(graph_batch, '_slice_dict') and 'x' in graph_batch._slice_dict:
      graph_batch._slice_dict['x_app'] = graph_batch._slice_dict['x'].clone()
      graph_batch._inc_dict['x_app'] = torch.zeros_like(graph_batch._inc_dict['x'])
    return graph_batch

  def extract_fused_features(self, vision_batch, graph_batch):
    """Extracts feature embeddings for unimodal/multimodal ProtoNet evaluation."""
    if self.modality == 'vision':
      return self._per_vector_center(self.vision_encoder(vision_batch))
    if self.modality == 'multimodal':
      graph_batch = self.attach_node_hypercolumns(vision_batch, graph_batch)
    return self.graph_encoder(graph_batch)

  def forward(self, vision_batch, graph_batch, n_way, k_shot):
    # --- GMN Branch: Decoupled 3-Way (CNN-C + ChamferMax + MM-GNN) ---
    if self.fsl_method == 'gmn':
      if self.modality == 'multimodal':
        graph_batch = self.attach_node_hypercolumns(vision_batch, graph_batch)

      num_support = n_way * k_shot
      graph_list = graph_batch.to_data_list()
      device = graph_batch.x.device
      batch_s = Batch.from_data_list(graph_list[:num_support]).to(device)
      batch_q = Batch.from_data_list(graph_list[num_support:]).to(device)

      gnn_dist, _, _ = self.graph_encoder.forward_gmn(batch_q, batch_s)
      if k_shot > 1:
        gnn_dist = gnn_dist.view(gnn_dist.size(0), n_way, k_shot).mean(dim=-1)
      gnn_logits = -self.scale * gnn_dist

      if self.modality == 'multimodal' and vision_batch is not None:
        need_grad = len(self.hc_unfreeze_layers) > 0
        with torch.set_grad_enabled(need_grad and self.training):
          v_feat = self.vision_encoder(vision_batch)
        v_feat = self._per_vector_center(v_feat)
        v_s = F.normalize(v_feat[:num_support].view(n_way, k_shot, -1).mean(dim=1), p=2, dim=-1)
        v_q = F.normalize(v_feat[num_support:], p=2, dim=-1)
        cnn_dist = 2.0 - 2.0 * torch.matmul(v_q, v_s.t())
        cnn_logits = -self.cnn_scale * cnn_dist

        self.last_gnn_logits = gnn_logits
        w_cnn = self.mm_cnn_weight
        w_ch = self.mm_chamfer_weight
        w_gnn = max(0.0, 1.0 - w_cnn - w_ch)

        log_p = w_cnn * F.log_softmax(cnn_logits, dim=-1) + w_gnn * F.log_softmax(
            gnn_logits, dim=-1
        )
        if w_ch > 0.0:
          n_q = len(graph_list) - num_support
          ch_dist = self._compute_chamfer_max_dist(batch_q, batch_s, n_q, num_support)
          if k_shot > 1:
            ch_dist = ch_dist.view(ch_dist.size(0), n_way, k_shot).mean(dim=-1)
          ch_logits = -self.chamfer_scale * ch_dist
          log_p = log_p + w_ch * F.log_softmax(ch_logits, dim=-1)
        return log_p

      self.last_gnn_logits = None
      return gnn_logits

    # --- Standard ProtoNet Branch ---
    self.last_gnn_logits = None
    features = self.extract_fused_features(vision_batch, graph_batch)
    k_total = n_way * k_shot
    return self.classifier(features[:k_total], features[k_total:], n_way, k_shot)
