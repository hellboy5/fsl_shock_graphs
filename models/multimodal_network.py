# models/multimodal_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from models.encoders.cnn_encoder import VisionEncoder
from models.encoders.gnn_encoder import GraphEncoder
from models.heads import FewShotClassifier


class MultimodalFewShotNetwork(nn.Module):
  """Top-level Few-Shot Network for Shock Graphs & Visual Hypercolumns.

  Supports:
  - Stage 2 Graph Matching Network (fsl_method='gmn')
  - Stage 1 / Unimodal ProtoNet evaluation (fsl_method='protonet')
  """

  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.modality = cfg.model.modality
    self.fsl_method = cfg.model.fsl_method
    self.last_gnn_logits = None

    # --- 1. Vision Pathway (Used for vision baseline or frozen RFS/DeepEMD hypercolumns) ---
    self.hc_unfreeze_layers = [
        int(s) for s in cfg.model.hc_unfreeze_layers
    ]
    if self.modality in ['vision', 'multimodal']:
      self.vision_encoder = VisionEncoder(
          drop_rate=cfg.model.gnn_dropout,
          hc_layers=cfg.model.hc_layers,
          hc_radius_mode=cfg.model.hc_radius_mode,
      )
      v_ckpt = cfg.model.vision_checkpoint
      if v_ckpt:
        self.load_checkpoint(
            self.vision_encoder.cnn, v_ckpt, 'vision_encoder.cnn'
        )
      if len(self.hc_unfreeze_layers) > 0:
        self.vision_encoder.eval()
        for p in self.vision_encoder.parameters():
          p.requires_grad = False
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
            f'--> [MultimodalNetwork] Vision BN frozen; unfroze {unfrozen_cnt} Conv2d tensors in stages {self.hc_unfreeze_layers}.'
        )
      else:
        self.vision_encoder.eval()
        for p in self.vision_encoder.parameters():
          p.requires_grad = False
        print('--> [MultimodalNetwork] Vision encoder frozen.')

    # --- 2. Graph / GMN Pathway ---
    if self.modality in ['graph', 'multimodal']:
      g_hidden_dim = cfg.model.graph_hidden_dim
      app_feat_dim = (
          self.vision_encoder.hc_out_dim if self.modality == 'multimodal' else 0
      )

      self.graph_encoder = GraphEncoder(
          node_feat_dim=cfg.model.node_feat_dim,
          edge_feat_dim=cfg.model.edge_feat_dim,
          hidden_dim=g_hidden_dim,
          edge_prop_mode=cfg.model.edge_prop_mode,
          num_layers=cfg.model.num_layers,
          gnn_dropout=cfg.model.gnn_dropout,
          norm_type=cfg.model.norm_type,
          pooling_method=cfg.model.pooling_method,
          train_eps=cfg.model.train_eps,
          use_input_mlp=cfg.model.use_input_mlp,
          use_jk=cfg.model.use_jk,
          use_reconstruction_dist=cfg.model.use_reconstruction_dist,
          use_full_app_prop=cfg.model.use_full_app_prop,
          use_center_norm=cfg.model.use_center_norm,
          center_vis_edge=cfg.model.center_vis_edge,
          use_global_dist=cfg.model.use_global_dist,
          use_edge_matching=cfg.model.get('use_edge_matching', False),
          edge_match_vis_mode=cfg.model.get('edge_match_vis_mode', 'both'),
          edge_match_diff_gamma=cfg.model.get('edge_match_diff_gamma', 0.25),
          use_pairwise_gmn=cfg.model.get('use_pairwise_gmn', False),
          pairwise_start_layer=cfg.model.get('pairwise_start_layer', 1),
          app_feat_dim=app_feat_dim,
          app_mlp_dim=cfg.model.app_mlp_dim,
          app_graph_dropout=cfg.model.app_graph_dropout,
          use_app_node_input=cfg.model.use_app_node_input,
          use_app_edges=cfg.model.use_app_edges,
          use_app_recon_fusion=cfg.model.use_app_recon_fusion,
      )

    # --- 3. Few-Shot Metric Head ---
    self.scale = float(cfg.model.gmn_dist_scale)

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
        distance=cfg.model.distance_metric,
        scale=self.scale,
    )

  def train(self, mode: bool = True):
    """Keeps frozen vision encoder BatchNorm and DropBlock in eval mode during training."""
    super().train(mode)
    if self.modality in ['vision', 'multimodal']:
      self.vision_encoder.eval()
    return self

  def load_checkpoint(self, module, path, target_name):
    print(
        f'--> [MultimodalNetwork] Loading {target_name} weights from: {path}'
    )
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
      for key in ('model_state_dict', 'params', 'model', 'state_dict', 'encoder'):
        if key in ckpt and isinstance(ckpt[key], dict):
          state = ckpt[key]
          break

    prefixes = (
        f'{target_name}.',
        'vision_encoder.cnn.',
        'vision_encoder.',
        'graph_encoder.',
        'feature_extractor.',
        'model.',
        'module.',
        'encoder.',
        'features.',
        'cnn.',
        'backbone.',
    )

    raw_clean = {}
    for k, v in state.items():
      if any(
          skip in k
          for skip in ('classifier', 'fc', 'linear', 'num_batches_tracked')
      ):
        continue
      clean_k = k
      changed = True
      while changed:
        changed = False
        for prefix in prefixes:
          if clean_k.startswith(prefix):
            clean_k = clean_k[len(prefix) :]
            changed = True
      raw_clean[clean_k] = v

    target_dict = {
        k: v
        for k, v in module.state_dict().items()
        if 'num_batches_tracked' not in k
    }

    matched = {}
    # Pass 1: Direct key-name match
    for clean_k, v in raw_clean.items():
      if clean_k in target_dict and v.shape == target_dict[clean_k].shape:
        matched[clean_k] = v
      elif (
          f'cnn.{clean_k}' in target_dict
          and v.shape == target_dict[f'cnn.{clean_k}'].shape
      ):
        matched[f'cnn.{clean_k}'] = v

    # Pass 2: Ordered tensor shape match fallback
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

  def attach_node_hypercolumns(self, vision_batch, graph_batch):
    """Samples (x, y, r) hypercolumns from vision_batch onto graph_batch."""
    need_grad = len(self.hc_unfreeze_layers) > 0
    with torch.set_grad_enabled(need_grad and self.training):
      x_app = self.vision_encoder.extract_hypercolumns(
          vision_batch,
          graph_batch.pos_xyr,
          graph_batch.batch,
      )

    graph_batch.x_app = x_app
    if hasattr(graph_batch, '_slice_dict') and 'x' in graph_batch._slice_dict:
      graph_batch._slice_dict['x_app'] = graph_batch._slice_dict['x'].clone()
      graph_batch._inc_dict['x_app'] = torch.zeros_like(
          graph_batch._inc_dict['x']
      )
    return graph_batch

  def extract_fused_features(self, vision_batch, graph_batch):
    """Extracts feature embeddings for unimodal/multimodal ProtoNet evaluation."""
    if self.modality == 'vision':
      return self.vision_encoder(vision_batch)
    if self.modality == 'multimodal':
      graph_batch = self.attach_node_hypercolumns(vision_batch, graph_batch)
    return self.graph_encoder(graph_batch)

  def forward(self, vision_batch, graph_batch, n_way, k_shot):
    # --- GMN Branch: Pairwise Cross-Graph Matching & Set Reconstruction ---
    if self.fsl_method == 'gmn':
      if self.modality == 'multimodal':
        graph_batch = self.attach_node_hypercolumns(vision_batch, graph_batch)

      num_support = n_way * k_shot
      graph_list = graph_batch.to_data_list()

      device = graph_batch.x.device
      batch_s = Batch.from_data_list(graph_list[:num_support]).to(device)
      batch_q = Batch.from_data_list(graph_list[num_support:]).to(device)

      dist_matrix, _, _ = self.graph_encoder.forward_gmn(batch_q, batch_s)
      gnn_dist = self.graph_encoder.last_gnn_dist

      if k_shot > 1:
        dist_matrix = dist_matrix.view(
            dist_matrix.size(0), n_way, k_shot
        ).mean(dim=-1)
        if gnn_dist is not None:
          gnn_dist = gnn_dist.view(
              gnn_dist.size(0), n_way, k_shot
          ).mean(dim=-1)

      self.last_gnn_logits = (
          (-self.scale * gnn_dist) if gnn_dist is not None else None
      )
      return -self.scale * dist_matrix

    # --- Standard ProtoNet / Matching Siamese Branch ---
    self.last_gnn_logits = None
    features = self.extract_fused_features(vision_batch, graph_batch)
    k_total = n_way * k_shot
    support_features = features[:k_total]
    query_features = features[k_total:]
    return self.classifier(support_features, query_features, n_way, k_shot)
