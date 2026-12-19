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
    pos = torch.searchsorted(sorted_keys, key_vu).clamp(max=sorted_keys.numel() - 1)
    has_rev = sorted_keys[pos] == key_vu
    rev_idx = perm[pos]
    return rev_idx, has_rev


class GraphEncoder(nn.Module):
    """
    Pure-shape 4-layer GINE backbone with Non-Backtracking Edge Propagation
    (`nb_co_update`) and stateless per-vector node centering.
    """
    VALID_EDGE_MODES = ("none", "co_update", "nb_co_update")
    supports_null_graph: bool = False

    def __init__(
        self,
        node_in_dim: int = 11,
        edge_in_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 4,
        edge_prop_mode: str = "nb_co_update",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.edge_prop_mode = str(edge_prop_mode).lower()
        if self.edge_prop_mode not in self.VALID_EDGE_MODES:
            raise ValueError(f"Unknown edge_prop_mode: {self.edge_prop_mode}")

        self.use_edge_co_update = self.edge_prop_mode in ("co_update", "nb_co_update")
        self.use_nb_relay = self.edge_prop_mode == "nb_co_update"
        self.dropout = float(dropout)
        self.out_dim = self.hidden_dim * self.num_layers

        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(self.num_layers):
            nn_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.layers.append(GINEConv(nn_mlp, edge_dim=hidden_dim, train_eps=True))
            self.norms.append(GraphNorm(hidden_dim))

        if self.use_edge_co_update:
            edge_in = hidden_dim * 4 if self.use_nb_relay else hidden_dim * 3
            self.edge_updaters = nn.ModuleList()
            self.edge_norms = nn.ModuleList()
            for _ in range(max(self.num_layers - 1, 1)):
                self.edge_updaters.append(
                    nn.Sequential(
                        nn.Linear(edge_in, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                )
                self.edge_norms.append(GraphNorm(hidden_dim))

    @staticmethod
    def _center_nodes(h_nodes: torch.Tensor) -> torch.Tensor:
        return h_nodes - h_nodes.mean(dim=-1, keepdim=True)

    def _update_edge_state(self, e, x, edge_index, batch, layer_idx, rev_idx, has_rev):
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
            nb_msg = (in_sum[src] - e[rev_idx] * rev_mask) / (in_deg[src] - rev_mask).clamp(min=1.0)
            edge_in = torch.cat([e, h_sum, h_diff, nb_msg], dim=-1)
        else:
            edge_in = torch.cat([e, h_sum, h_diff], dim=-1)

        e_upd = self.edge_updaters[layer_idx](edge_in)
        edge_batch = batch[src] if batch is not None else None
        e_upd = F.relu(self.edge_norms[layer_idx](e_upd, edge_batch))
        if layer_idx < self.num_layers - 1 and self.dropout > 0.0:
            e_upd = F.dropout(e_upd, p=self.dropout, training=self.training)
        return e + e_upd

    def encode_nodes(self, graphs):
        """Returns (global_emb [B, out_dim], node_embs [N_total, out_dim])."""
        x, edge_index, edge_attr, batch = (
            graphs.x,
            graphs.edge_index,
            graphs.edge_attr,
            graphs.batch,
        )
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)

        rev_idx, has_rev = (
            _build_rev_edge_index(edge_index, x.size(0))
            if self.use_nb_relay
            else (None, None)
        )

        layer_outputs = []
        for i, layer in enumerate(self.layers):
            x_in = x
            x = F.relu(self.norms[i](layer(x, edge_index, edge_attr=edge_attr), batch))
            if i < self.num_layers - 1 and self.dropout > 0.0:
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + x_in

            if self.use_edge_co_update and i < self.num_layers - 1:
                edge_attr = self._update_edge_state(
                    edge_attr, x, edge_index, batch, i, rev_idx, has_rev
                )
            layer_outputs.append(x)

        node_embs = self._center_nodes(torch.cat(layer_outputs, dim=-1))
        global_emb = global_mean_pool(node_embs, batch)
        return global_emb, node_embs

    def forward_features(self, imgs=None, graphs=None, return_local: bool = False):
        global_emb, node_embs = self.encode_nodes(graphs)
        if not return_local:
            return global_emb
        tokens, mask = to_dense_batch(node_embs, graphs.batch, batch_size=global_emb.size(0))
        return global_emb, tokens, mask

    def on_epoch_start(self, epoch: int) -> bool:
        return False

    def log_summary(self) -> str:
        return ""
