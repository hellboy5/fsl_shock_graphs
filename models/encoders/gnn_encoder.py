# models/encoders/gnn_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, GraphNorm, global_mean_pool
from torch_geometric.utils import degree, scatter, to_dense_batch


def _build_rev_edge_index(edge_index, num_nodes):
  """Finds reverse edge indices (v -> u) for each directed edge (u -> v)."""
  if edge_index.numel() == 0 or num_nodes <= 0:
    return None, None
  src, dst = edge_index[0].long(), edge_index[1].long()
  key_uv = src * num_nodes + dst
  key_vu = dst * num_nodes + src
  perm = torch.argsort(key_uv)
  sorted_keys = key_uv[perm]
  pos = torch.searchsorted(sorted_keys, key_vu).clamp(
      max=sorted_keys.numel() - 1
  )
  has_rev = sorted_keys[pos] == key_vu
  rev_idx = perm[pos]
  return rev_idx, has_rev


def _cross_graph_attention(H_q, H_s, M_q, M_s, scale=10.0, paired=False):
  """Shared bidirectional cross-graph attention for Siamese (3D) and Pairwise (4D) tensors."""
  H_q_n = F.normalize(H_q, p=2, dim=-1)
  H_s_n = F.normalize(H_s, p=2, dim=-1)
  if paired:
    cos_sim = torch.einsum("qsid, qsjd -> qsij", H_q_n, H_s_n)
    mask_s = ~M_s.unsqueeze(2)
    mask_q = ~M_q.unsqueeze(3)
  else:
    cos_sim = torch.einsum("qid, sjd -> qsij", H_q_n, H_s_n)
    mask_s = ~M_s.unsqueeze(0).unsqueeze(2)
    mask_q = ~M_q.unsqueeze(1).unsqueeze(3)
  scores = cos_sim * scale
  A_q2s = torch.nan_to_num(
      F.softmax(scores.masked_fill(mask_s, -1e9), dim=-1), nan=0.0
  )
  A_s2q = torch.nan_to_num(
      F.softmax(scores.masked_fill(mask_q, -1e9), dim=-2), nan=0.0
  )
  return cos_sim, A_q2s, A_s2q


def _expand_batch_graphs(
    x, edge_index, edge_attr, batch, rev_idx, has_rev, num_graphs, repeat_count
):
  """Expands a PyG batch into (N_query * N_support) isolated pairs."""
  dev = x.device
  N, E = x.size(0), edge_index.size(1)
  x_p = x.repeat(repeat_count, 1)
  e_p = edge_attr.repeat(repeat_count, 1)
  r_idx = torch.arange(repeat_count, device=dev)
  if E > 0:
    ei_p = (
        (edge_index.unsqueeze(0) + (r_idx * N).view(repeat_count, 1, 1))
        .permute(1, 0, 2)
        .reshape(2, repeat_count * E)
    )
  else:
    ei_p = edge_index.repeat(1, repeat_count)
  batch_p = (
      batch.unsqueeze(0) + (r_idx * num_graphs).view(repeat_count, 1)
  ).reshape(repeat_count * N)
  if rev_idx is not None and has_rev is not None:
    rev_p = (
        rev_idx.unsqueeze(0) + (r_idx * E).view(repeat_count, 1)
    ).reshape(repeat_count * E)
    has_p = has_rev.repeat(repeat_count)
  else:
    rev_p, has_p = None, None
  return x_p, ei_p, e_p, batch_p, rev_p, has_p


def compute_cross_transformer_reconstruction_distance(
    h1_final,
    h2_final,
    batch1,
    batch2,
    N_query,
    N_support,
    use_global_dist=True,
    paired=False,
):
  """Computes unpooled Bidirectional CrossTransformers Set-to-Set Keypoint Distance."""
  if paired:
    P = N_query * N_support
    H_q_p, M_q_p = to_dense_batch(h1_final, batch1, batch_size=P)
    H_s_p, M_s_p = to_dense_batch(h2_final, batch2, batch_size=P)
    H_q = H_q_p.view(
        N_support, N_query, H_q_p.size(1), H_q_p.size(2)
    ).transpose(0, 1)
    H_s = H_s_p.view(N_query, N_support, H_s_p.size(1), H_s_p.size(2))
    M_q = M_q_p.view(N_support, N_query, M_q_p.size(1)).transpose(0, 1)
    M_s = M_s_p.view(N_query, N_support, M_s_p.size(1))
    h_q_global = F.normalize((H_q * M_q.unsqueeze(-1)).sum(dim=2), p=2, dim=-1)
    h_s_global = F.normalize((H_s * M_s.unsqueeze(-1)).sum(dim=2), p=2, dim=-1)
    global_cos = (h_q_global * h_s_global).sum(dim=-1)
  else:
    H_q, M_q = to_dense_batch(h1_final, batch1, batch_size=N_query)
    H_s, M_s = to_dense_batch(h2_final, batch2, batch_size=N_support)
    h_q_global = F.normalize((H_q * M_q.unsqueeze(-1)).sum(dim=1), p=2, dim=-1)
    h_s_global = F.normalize((H_s * M_s.unsqueeze(-1)).sum(dim=1), p=2, dim=-1)
    global_cos = torch.matmul(h_q_global, h_s_global.t())

  global_dist = 2.0 - 2.0 * global_cos

  cos_sim, A_q2s, A_s2q = _cross_graph_attention(
      H_q, H_s, M_q, M_s, scale=10.0, paired=paired
  )
  K_q = (
      M_q.sum(dim=-1).clamp(min=1.0)
      if paired
      else M_q.sum(dim=-1, keepdim=True).clamp(min=1.0)
  )
  K_s = (
      M_s.sum(dim=-1).clamp(min=1.0)
      if paired
      else M_s.sum(dim=-1, keepdim=True).t().clamp(min=1.0)
  )
  M_q_err = M_q if paired else M_q.unsqueeze(1)
  M_s_err = M_s if paired else M_s.unsqueeze(0)

  err_q = (2.0 - 2.0 * (A_q2s * cos_sim).sum(dim=-1)).masked_fill(~M_q_err, 0.0)
  dist_q2s = err_q.sum(dim=-1) / K_q

  err_s = (2.0 - 2.0 * (A_s2q * cos_sim).sum(dim=-2)).masked_fill(~M_s_err, 0.0)
  dist_s2q = err_s.sum(dim=-1) / K_s
  local_dist = 0.5 * (dist_q2s + dist_s2q)

  if use_global_dist:
    return 0.85 * local_dist + 0.15 * global_dist
  return local_dist


class PerStageAppProjector(nn.Module):
  """Grouped per-stage hypercolumn adapter (S2/S3/S4 -> 64-D each -> 128-D)."""

  def __init__(self, stage_dims, hidden_dim, per_stage_dim=64, dropout=0.1):
    super().__init__()
    self.stage_dims = tuple(int(d) for d in stage_dims)
    self.stage_projs = nn.ModuleList([
        nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, per_stage_dim),
            nn.GELU(),
            nn.LayerNorm(per_stage_dim),
        )
        for d in self.stage_dims
    ])
    self.fuse = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(per_stage_dim * len(self.stage_dims), hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
    )

  def forward(self, x_app):
    chunks = torch.split(x_app, self.stage_dims, dim=-1)
    projected = [proj(c) for proj, c in zip(self.stage_projs, chunks)]
    return self.fuse(torch.cat(projected, dim=-1))


class GraphEncoder(nn.Module):
  """4L GINE Backbone with Non-Backtracking Edge Propagation, per_vector Centering & Set Matching."""

  VALID_EDGE_MODES = ("none", "co_update", "nb_co_update")

  def __init__(
      self,
      node_feat_dim=11,
      edge_feat_dim=14,
      hidden_dim=128,
      edge_prop_mode="nb_co_update",
      num_layers=4,
      gnn_dropout=0.1,
      use_global_dist=True,
      use_pairwise_gmn=False,
      pairwise_start_layer=1,
      app_feat_dim=0,
      app_mlp_dim=None,
      app_proj_mode="flat",
      app_stage_dims=None,
      app_graph_dropout=0.35,
      use_app_node_input=True,
      use_app_edges=False,
  ):
    super().__init__()
    self.num_layers = num_layers
    self.hidden_dim = hidden_dim
    self.edge_prop_mode = str(edge_prop_mode).lower()
    if self.edge_prop_mode not in self.VALID_EDGE_MODES:
      raise ValueError(f"Unknown edge_prop_mode: {self.edge_prop_mode}")

    self.use_edge_co_update = self.edge_prop_mode in ("co_update", "nb_co_update")
    self.use_nb_relay = self.edge_prop_mode == "nb_co_update"
    self.gnn_dropout = float(gnn_dropout)
    self.use_global_dist = bool(use_global_dist)
    self.use_pairwise_gmn = bool(use_pairwise_gmn)
    self.pairwise_start_layer = int(pairwise_start_layer)

    self.app_feat_dim = int(app_feat_dim)
    self.app_mlp_dim = (
        int(app_mlp_dim) if app_mlp_dim is not None else int(hidden_dim)
    )
    self.app_proj_mode = str(app_proj_mode).lower()
    self.app_stage_dims = (
        tuple(int(d) for d in app_stage_dims)
        if app_stage_dims is not None
        else None
    )
    self.app_graph_dropout = float(app_graph_dropout)
    self.use_app_node_input = bool(use_app_node_input) and self.app_feat_dim > 0
    self.use_app_edges = bool(use_app_edges) and self.app_feat_dim > 0
    self.out_dim = hidden_dim * num_layers

    print(
        f"--> [GraphEncoder] edge_prop_mode={self.edge_prop_mode} | "
        f"use_global_dist={self.use_global_dist} | "
        f"use_pairwise_gmn={self.use_pairwise_gmn} (start={self.pairwise_start_layer}) | "
        f"app_proj={self.app_proj_mode}"
    )

    # 1. Input Encoders (Node & Edge 2-Layer MLPs)
    self.node_encoder = nn.Sequential(
        nn.Linear(node_feat_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
    )
    self.edge_encoder = nn.Sequential(
        nn.Linear(edge_feat_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
    )

    # 2. GINE Message Passing & Dynamic Edge Co-Update Layers
    self.layers = nn.ModuleList()
    self.norms = nn.ModuleList()
    for _ in range(num_layers):
      nn_mlp = nn.Sequential(
          nn.Linear(hidden_dim, hidden_dim),
          nn.ReLU(),
          nn.Linear(hidden_dim, hidden_dim),
      )
      self.layers.append(GINEConv(nn_mlp, edge_dim=hidden_dim, train_eps=True))
      self.norms.append(GraphNorm(hidden_dim))

    if self.use_edge_co_update:
      num_edge_layers = max(num_layers - 1, 1)
      edge_in_dim = hidden_dim * 4 if self.use_nb_relay else hidden_dim * 3
      self.edge_updaters = nn.ModuleList()
      self.edge_norms = nn.ModuleList()
      for _ in range(num_edge_layers):
        self.edge_updaters.append(
            nn.Sequential(
                nn.Linear(edge_in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        )
        self.edge_norms.append(GraphNorm(hidden_dim))

    # 3. Optional Per-Layer Pairwise GMN (kept for 351-class tieredImageNet)
    if self.use_pairwise_gmn:
      self.pair_match_mlps = nn.ModuleList(
          [
              nn.Sequential(
                  nn.Linear(hidden_dim * 2, hidden_dim),
                  nn.LayerNorm(hidden_dim),
                  nn.ReLU(),
                  nn.Linear(hidden_dim, hidden_dim),
              )
              for _ in range(num_layers)
          ]
      )
      self.pair_match_alphas = nn.ParameterList(
          [nn.Parameter(torch.zeros(1)) for _ in range(num_layers)]
      )

    # 4. Visual Appearance Input Heads (All prefixed with `app_` for LR routing)
    if self.use_app_node_input or self.use_app_edges:
      if self.app_proj_mode == "per_stage":
        stage_dims = self.app_stage_dims or (
            (160, 320, 640) if self.app_feat_dim == 1120 else None
        )
        if stage_dims is None or sum(stage_dims) != self.app_feat_dim:
          raise ValueError(
              f"per_stage requires sum(app_stage_dims) == app_feat_dim "
              f"(got {stage_dims} vs {self.app_feat_dim})."
          )
        self.app_input_mlp = PerStageAppProjector(
            stage_dims=stage_dims,
            hidden_dim=hidden_dim,
            per_stage_dim=64,
            dropout=self.gnn_dropout,
        )
      elif self.app_proj_mode == "flat":
        self.app_input_mlp = nn.Sequential(
            nn.LayerNorm(self.app_feat_dim),
            nn.Linear(self.app_feat_dim, self.app_mlp_dim),
            nn.GELU(),
            nn.Dropout(self.gnn_dropout),
            nn.Linear(self.app_mlp_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
      else:
        raise ValueError(f"Unknown app_proj_mode: {self.app_proj_mode}")

    if self.use_app_node_input:
      self.app_node_gate = nn.Sequential(
          nn.Linear(hidden_dim, hidden_dim, bias=False),
          nn.LayerNorm(hidden_dim, elementwise_affine=False),
      )
      self.app_node_alpha = nn.Parameter(torch.zeros(1, hidden_dim))

    if self.use_app_edges:
      self.app_edge_mlp = nn.Sequential(
          nn.Linear(hidden_dim * 2, hidden_dim),
          nn.LayerNorm(hidden_dim),
          nn.GELU(),
          nn.Linear(hidden_dim, hidden_dim, bias=False),
          nn.LayerNorm(hidden_dim, elementwise_affine=False),
      )
      self.app_edge_alpha = nn.Parameter(torch.zeros(1, hidden_dim))

  @staticmethod
  def _center_gnn_nodes(h_nodes):
    """Stateless, cross-domain-safe per-vector channel centering."""
    return h_nodes - h_nodes.mean(dim=-1, keepdim=True)

  def _apply_pairwise_match(
      self, h1, h2, batch1, batch2, N_query, N_support, layer_idx
  ):
    P = N_query * N_support
    H_q, M_q = to_dense_batch(h1, batch1, batch_size=P)
    H_s, M_s = to_dense_batch(h2, batch2, batch_size=P)
    K_q, K_s, D = H_q.size(1), H_s.size(1), H_q.size(2)
    H_q_4d = H_q.view(N_support, N_query, K_q, D).transpose(0, 1)
    H_s_4d = H_s.view(N_query, N_support, K_s, D)
    M_q_3d = M_q.view(N_support, N_query, K_q).transpose(0, 1)
    M_s_3d = M_s.view(N_query, N_support, K_s)

    _, A_q2s, A_s2q = _cross_graph_attention(
        H_q_4d, H_s_4d, M_q_3d, M_s_3d, scale=10.0, paired=True
    )
    mu_q = (
        torch.einsum("qsij, qsjd -> qsid", A_q2s, H_s_4d)
        .transpose(0, 1)
        .reshape(P, K_q, D)[M_q]
    )
    mu_s = torch.einsum("qsij, qsid -> qsjd", A_s2q, H_q_4d).reshape(P, K_s, D)[
        M_s
    ]

    gate = torch.tanh(self.pair_match_alphas[layer_idx])
    h1 = h1 + gate * self.pair_match_mlps[layer_idx](
        torch.cat([h1, h1 - mu_q], dim=-1)
    )
    h2 = h2 + gate * self.pair_match_mlps[layer_idx](
        torch.cat([h2, h2 - mu_s], dim=-1)
    )
    return h1, h2

  def _update_edge_state(
      self, e, x, edge_index, batch, layer_idx, rev_idx=None, has_rev=None
  ):
    if edge_index.numel() == 0:
      return e
    src, dst = edge_index[0], edge_index[1]
    h_sum = x[src] + x[dst]
    h_diff = x[dst] - x[src]
    if self.use_nb_relay and rev_idx is not None and has_rev is not None:
      num_nodes = x.size(0)
      in_sum = scatter(e, dst, dim=0, dim_size=num_nodes, reduce="sum")
      in_deg = degree(dst, num_nodes=num_nodes, dtype=e.dtype).unsqueeze(-1)
      rev_mask = has_rev.unsqueeze(-1).type_as(e)
      nb_sum = in_sum[src] - e[rev_idx] * rev_mask
      nb_deg = (in_deg[src] - rev_mask).clamp(min=1.0)
      nb_msg = nb_sum / nb_deg
      edge_in = torch.cat([e, h_sum, h_diff, nb_msg], dim=-1)
    else:
      edge_in = torch.cat([e, h_sum, h_diff], dim=-1)

    e_upd = self.edge_updaters[layer_idx](edge_in)
    edge_batch = batch[src] if batch is not None else None
    e_upd = F.relu(self.edge_norms[layer_idx](e_upd, edge_batch))
    if layer_idx < self.num_layers - 1 and self.gnn_dropout > 0.0:
      e_upd = F.dropout(e_upd, p=self.gnn_dropout, training=self.training)
    return e + e_upd

  def _encode_appearance(self, data, batch=None):
    if (
        not (self.use_app_node_input or self.use_app_edges)
        or not hasattr(data, "x_app")
        or data.x_app is None
    ):
      return None

    x_app = data.x_app
    if self.training and self.app_graph_dropout > 0.0 and batch is not None:
      num_graphs = int(batch.max().item() + 1) if batch.numel() > 0 else 0
      if num_graphs > 0:
        keep_prob = 1.0 - self.app_graph_dropout
        graph_keep = (
            torch.rand(num_graphs, 1, device=x_app.device) < keep_prob
        ).type_as(x_app)
        x_app = x_app * graph_keep[batch]

    return self.app_input_mlp(x_app)

  def _compute_edge_appearance(self, a, edge_index):
    src, dst = edge_index[0], edge_index[1]
    a_mean = 0.5 * (a[src] + a[dst])
    a_diff = torch.abs(a[src] - a[dst])
    return torch.tanh(self.app_edge_alpha) * self.app_edge_mlp(
        torch.cat([a_mean, a_diff], dim=-1)
    )

  def forward(self, data, return_nodes=False):
    x, edge_index, edge_attr, batch = (
        data.x,
        data.edge_index,
        data.edge_attr,
        data.batch,
    )

    a = self._encode_appearance(data, batch=batch)
    x = self.node_encoder(x)
    edge_attr = self.edge_encoder(edge_attr)

    if self.use_app_node_input and a is not None:
      x = x + torch.tanh(self.app_node_alpha) * self.app_node_gate(a)
    if self.use_app_edges and a is not None:
      edge_attr = edge_attr + self._compute_edge_appearance(a, edge_index)

    rev_idx, has_rev = (
        _build_rev_edge_index(edge_index, x.size(0))
        if self.use_nb_relay
        else (None, None)
    )

    layer_outputs = []
    for i, layer in enumerate(self.layers):
      x_in = x
      x = F.relu(self.norms[i](layer(x, edge_index, edge_attr=edge_attr), batch))
      if i < self.num_layers - 1 and self.gnn_dropout > 0.0:
        x = F.dropout(x, p=self.gnn_dropout, training=self.training)
      x = x + x_in

      if self.use_edge_co_update and i < self.num_layers - 1:
        edge_attr = self._update_edge_state(
            edge_attr, x, edge_index, batch, i, rev_idx=rev_idx, has_rev=has_rev
        )
      layer_outputs.append(x)

    x_final = self._center_gnn_nodes(torch.cat(layer_outputs, dim=-1))
    pooled = global_mean_pool(x_final, batch)
    if return_nodes:
      return pooled, x_final
    return pooled

  def forward_gmn(self, g1, g2):
    x1, edge_index1, edge_attr1 = g1.x, g1.edge_index, g1.edge_attr
    x2, edge_index2, edge_attr2 = g2.x, g2.edge_index, g2.edge_attr

    batch1 = (
        g1.batch
        if hasattr(g1, "batch") and g1.batch is not None
        else torch.zeros(x1.size(0), dtype=torch.long, device=x1.device)
    )
    batch2 = (
        g2.batch
        if hasattr(g2, "batch") and g2.batch is not None
        else torch.zeros(x2.size(0), dtype=torch.long, device=x2.device)
    )

    N_query = (
        g1.num_graphs if hasattr(g1, "num_graphs") else int(batch1.max().item() + 1)
    )
    N_support = (
        g2.num_graphs if hasattr(g2, "num_graphs") else int(batch2.max().item() + 1)
    )

    h1 = self.node_encoder(x1)
    h2 = self.node_encoder(x2)
    e1 = self.edge_encoder(edge_attr1)
    e2 = self.edge_encoder(edge_attr2)

    a1 = self._encode_appearance(g1, batch=batch1)
    a2 = self._encode_appearance(g2, batch=batch2)

    if self.use_app_node_input and a1 is not None and a2 is not None:
      gate_node = torch.tanh(self.app_node_alpha)
      h1 = h1 + gate_node * self.app_node_gate(a1)
      h2 = h2 + gate_node * self.app_node_gate(a2)

    if self.use_app_edges and a1 is not None and a2 is not None:
      e1 = e1 + self._compute_edge_appearance(a1, edge_index1)
      e2 = e2 + self._compute_edge_appearance(a2, edge_index2)

    rev_idx1, has_rev1 = (
        _build_rev_edge_index(edge_index1, h1.size(0))
        if self.use_nb_relay
        else (None, None)
    )
    rev_idx2, has_rev2 = (
        _build_rev_edge_index(edge_index2, h2.size(0))
        if self.use_nb_relay
        else (None, None)
    )

    layer_outputs1, layer_outputs2 = [], []
    paired_active = False

    for i, layer in enumerate(self.layers):
      if (
          self.use_pairwise_gmn
          and not paired_active
          and i == self.pairwise_start_layer
      ):
        h1, edge_index1, e1, batch1, rev_idx1, has_rev1 = _expand_batch_graphs(
            h1, edge_index1, e1, batch1, rev_idx1, has_rev1, N_query, N_support
        )
        h2, edge_index2, e2, batch2, rev_idx2, has_rev2 = _expand_batch_graphs(
            h2, edge_index2, e2, batch2, rev_idx2, has_rev2, N_support, N_query
        )
        layer_outputs1 = [t.repeat(N_support, 1) for t in layer_outputs1]
        layer_outputs2 = [t.repeat(N_query, 1) for t in layer_outputs2]
        paired_active = True

      h1_in, h2_in = h1, h2
      h1 = F.relu(self.norms[i](layer(h1, edge_index1, edge_attr=e1), batch1))
      h2 = F.relu(self.norms[i](layer(h2, edge_index2, edge_attr=e2), batch2))
      if i < self.num_layers - 1 and self.gnn_dropout > 0.0:
        h1 = F.dropout(h1, p=self.gnn_dropout, training=self.training)
        h2 = F.dropout(h2, p=self.gnn_dropout, training=self.training)
      h1 = h1 + h1_in
      h2 = h2 + h2_in

      if paired_active:
        h1, h2 = self._apply_pairwise_match(
            h1, h2, batch1, batch2, N_query, N_support, i
        )

      if self.use_edge_co_update and i < self.num_layers - 1:
        e1 = self._update_edge_state(
            e1, h1, edge_index1, batch1, i, rev_idx=rev_idx1, has_rev=has_rev1
        )
        e2 = self._update_edge_state(
            e2, h2, edge_index2, batch2, i, rev_idx=rev_idx2, has_rev=has_rev2
        )

      layer_outputs1.append(h1)
      layer_outputs2.append(h2)

    h1_final = self._center_gnn_nodes(torch.cat(layer_outputs1, dim=-1))
    h2_final = self._center_gnn_nodes(torch.cat(layer_outputs2, dim=-1))

    dist = compute_cross_transformer_reconstruction_distance(
        h1_final=h1_final,
        h2_final=h2_final,
        batch1=batch1,
        batch2=batch2,
        N_query=N_query,
        N_support=N_support,
        use_global_dist=self.use_global_dist,
        paired=paired_active,
    )
    return dist, None, None
