# models/multimodal_network.py
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from models.backbones.resnet12 import resnet12
from models.encoders.gnn_encoder import GraphEncoder


class MedialGridFusion(nn.Module):
    """
    Graph <-> Grid spatial fusion layer using each shock node's medial disk (x_u, y_u, r_u):
      - `forward`  (Graph -> Grid): Density-normalized Gaussian splatting + CNN-guided
        foreground gate (`fg_gate`) + learnable residual scalar `alpha`.
      - `un_splat` (Grid -> Graph): Transpose pooling (`W^T`) for Stage-2 Shock-Node
        local matching at any CNN spatial resolution (e.g., f4 5x5 or f3 10x10).
    """
    def __init__(
        self,
        gnn_dim: int,
        cnn_channels: int,
        min_sigma_cells: float = 1.0,
        alpha_init: float = 0.1
    ):
        super().__init__()
        self.min_sigma_cells = float(min_sigma_cells)
        self.proj = nn.Sequential(
            nn.Conv2d(gnn_dim, cnn_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=cnn_channels),
            nn.GELU(),
        )
        self.fg_gate = nn.Conv2d(cnn_channels * 2, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.fg_gate.weight)
        nn.init.zeros_(self.fg_gate.bias)  # sigmoid(0) = 0.5 at init
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))

    def _compute_disk_weights(self, pos_xyr, batch_idx, B: int, H: int, W: int, device):
        P_dense, mask = to_dense_batch(pos_xyr, batch_idx, batch_size=B)  # [B, N, 3]
        ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device)
        xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")

        ux = P_dense[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        uy = P_dense[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        ur = P_dense[:, :, 2].abs().unsqueeze(-1).unsqueeze(-1)

        min_sigma = (2.0 / float(max(H, W))) * self.min_sigma_cells
        sigma = ur.clamp(min=min_sigma)

        d2 = (gx.view(1, 1, H, W) - ux) ** 2 + (gy.view(1, 1, H, W) - uy) ** 2
        w = torch.exp(-0.5 * d2 / (sigma ** 2))
        w = w * mask.unsqueeze(-1).unsqueeze(-1).type_as(w)  # [B, N, H, W]
        return w, mask

    def forward(self, fmap, h_nodes, pos_xyr, batch_idx, drop_mask=None):
        B, _, H, W = fmap.shape
        H_dense, _ = to_dense_batch(h_nodes, batch_idx, batch_size=B)  # [B, N, Dg]
        w, _ = self._compute_disk_weights(pos_xyr, batch_idx, B, H, W, fmap.device)

        w_sum = w.sum(dim=1, keepdim=True)
        w_norm = w / w_sum.clamp(min=1e-6)
        has_nodes = (w_sum > 1e-6).type_as(w)

        s_raw = torch.einsum("bnhw, bnd -> bdhw", w_norm, H_dense) * has_nodes
        s_map = self.proj(s_raw)

        fg = torch.sigmoid(self.fg_gate(torch.cat([fmap, s_map], dim=1)))  # [B, 1, H, W]
        delta = torch.tanh(self.alpha) * (fg * s_map)
        if drop_mask is not None:
            delta = delta * drop_mask
        return fmap + delta, fg

    def un_splat(self, fmap, pos_xyr, batch_idx):
        """Pools a 2D feature map [B, C, H, W] onto shock nodes -> (tokens [B, N, C], mask [B, N])."""
        B, _, H, W = fmap.shape
        w, mask = self._compute_disk_weights(pos_xyr, batch_idx, B, H, W, fmap.device)
        w_node_sum = w.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w_t = w / w_node_sum  # [B, N, H, W]
        tokens = torch.einsum("bnhw, bchw -> bnc", w_t, fmap)
        return tokens, mask


class MultimodalNetwork(nn.Module):
    """
    Unified From-Scratch ResNet-12 + Pre-Stage-4 MedialGridFusion(G1).
    """
    supports_null_graph: bool = True

    def __init__(
        self,
        g1_ckpt: str,
        gnn_drop_p: float = 0.65,
        min_sigma_cells: float = 1.0,
        dropblock_keep_prob: float = 0.9,
        unfreeze_gnn_epoch: int = 0,
        gnn_node_in_dim: int = 11,
        gnn_edge_in_dim: int = 14,
        gnn_hidden_dim: int = 128,
        gnn_num_layers: int = 4,
        gnn_edge_prop_mode: str = "nb_co_update",
    ):
        super().__init__()
        self.gnn_drop_p = float(gnn_drop_p)
        self.unfreeze_gnn_epoch = int(unfreeze_gnn_epoch)
        self.gnn_unfrozen = False
        self.out_dim = 640

        # 1. From-scratch ResNet-12 backbone
        self.cnn = resnet12(keep_prob=float(dropblock_keep_prob))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 2. Pure-shape Shock Graph Encoder (G1)
        self.gnn = GraphEncoder(
            node_in_dim=gnn_node_in_dim,
            edge_in_dim=gnn_edge_in_dim,
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            edge_prop_mode=gnn_edge_prop_mode,
            dropout=0.0,
        )
        if g1_ckpt:
            ckpt = torch.load(g1_ckpt, map_location="cpu", weights_only=False)
            self.gnn.load_state_dict(ckpt["model_state_dict"], strict=True)
            print(f"--> [MultimodalNetwork] Loaded G1 from {g1_ckpt}")

        self.gnn.eval()
        for p in self.gnn.parameters():
            p.requires_grad = False

        # 3. Pre-Stage-4 Medial-Radius Spatial Fusion (320 x 10 x 10)
        self.fusion = MedialGridFusion(
            gnn_dim=self.gnn.out_dim,
            cnn_channels=320,
            min_sigma_cells=min_sigma_cells,
        )

    def on_epoch_start(self, epoch: int) -> bool:
        """Unfreezes G1 at `unfreeze_gnn_epoch` (keeping G1 BN in .eval())."""
        if self.unfreeze_gnn_epoch > 0 and epoch == self.unfreeze_gnn_epoch and not self.gnn_unfrozen:
            for p in self.gnn.parameters():
                p.requires_grad = True
            self.gnn_unfrozen = True
            print(f"--> [MultimodalNetwork] Unfroze G1 at epoch {epoch} (G1 BN kept in .eval()).")
            return True
        return False

    def train(self, mode: bool = True):
        """Keeps G1 BatchNorm/GraphNorm stats in .eval() even when G1 is unfrozen."""
        super().train(mode)
        self.gnn.eval()
        return self

    def log_summary(self) -> str:
        return f" | fusion={torch.tanh(self.fusion.alpha).item():.3f}"

    @staticmethod
    def _center(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True)

    def forward_features(self, imgs=None, graphs=None, return_local: bool = False):
        B = imgs.size(0)
        if self.gnn_unfrozen and self.training:
            _, h_nodes = self.gnn.encode_nodes(graphs)
        else:
            with torch.no_grad():
                _, h_nodes = self.gnn.encode_nodes(graphs)

        drop_mask = None
        if self.training and self.gnn_drop_p > 0.0:
            drop_mask = (torch.rand(B, 1, 1, 1, device=imgs.device) >= self.gnn_drop_p).to(imgs.dtype)

        f1 = self.cnn.layer1(imgs)
        f2 = self.cnn.layer2(f1)
        f3 = self.cnn.layer3(f2)
        f3_fused, _ = self.fusion(f3, h_nodes, graphs.pos_xyr, graphs.batch, drop_mask=drop_mask)
        f4 = self.cnn.layer4(f3_fused)

        global_emb = self._center(self.avgpool(f4).flatten(1))
        if not return_local:
            return global_emb

        tokens, mask = self.fusion.un_splat(f4, graphs.pos_xyr, graphs.batch)
        tokens = self._center(tokens)
        return global_emb, tokens, mask
