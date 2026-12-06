# models/shapify.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from models.backbones.resnet12 import DropBlock, resnet12
from models.encoders.gnn_encoder import GraphEncoder
from models.multimodal_network import MultimodalFewShotNetwork


class MedialRadiusSplatAdapter(nn.Module):
    """
    Splats shock-graph node features h_u onto a 2D CNN feature map (C, H, W)
    using each node's exact medial disk radius r_u, followed by a CNN-guided
    Spatial Foreground Gate and a zero-initialized residual scalar alpha.
    """
    def __init__(self, gnn_dim: int, cnn_channels: int, min_sigma_cells: float = 1.0):
        super().__init__()
        self.min_sigma_cells = float(min_sigma_cells)
        self.proj = nn.Sequential(
            nn.Conv2d(gnn_dim, cnn_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=cnn_channels),
            nn.GELU(),
        )
        # Foreground gate: suppresses 60-80% background shock clutter using F
        self.fg_gate = nn.Conv2d(cnn_channels * 2, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.fg_gate.weight)
        nn.init.zeros_(self.fg_gate.bias)  # sigmoid(0) = 0.5 at init

        # Zero-init residual scale: guarantees Epoch 0 == exact pretrained CNN
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, fmap, h_nodes, pos_xyr, batch_idx):
        B, C, H, W = fmap.shape
        device = fmap.device

        H_dense, mask = to_dense_batch(h_nodes, batch_idx, batch_size=B)  # [B, N, Dg]
        P_dense, _ = to_dense_batch(pos_xyr, batch_idx, batch_size=B)     # [B, N, 3]

        # Grid centers in [-1, 1] matching F.grid_sample(align_corners=False)
        ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device)
        xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")                    # [H, W]

        ux = P_dense[:, :, 0].unsqueeze(-1).unsqueeze(-1)                 # [B, N, 1, 1]
        uy = P_dense[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        ur = P_dense[:, :, 2].abs().unsqueeze(-1).unsqueeze(-1)

        min_sigma = (2.0 / float(max(H, W))) * self.min_sigma_cells
        sigma = ur.clamp(min=min_sigma)

        d2 = (gx.view(1, 1, H, W) - ux) ** 2 + (gy.view(1, 1, H, W) - uy) ** 2
        w = torch.exp(-0.5 * d2 / (sigma ** 2))
        w = w * mask.unsqueeze(-1).unsqueeze(-1).type_as(w)               # [B, N, H, W]

        # Density-normalized splatting (prevents dense background clusters dominating)
        w_sum = w.sum(dim=1, keepdim=True)                                # [B, 1, H, W]
        w_norm = w / w_sum.clamp(min=1e-6)
        has_nodes = (w_sum > 1e-6).type_as(w)

        s_raw = torch.einsum("bnhw, bnd -> bdhw", w_norm, H_dense) * has_nodes
        s_map = self.proj(s_raw)                                          # [B, C, H, W]

        g = torch.sigmoid(self.fg_gate(torch.cat([fmap, s_map], dim=1)))  # [B, 1, H, W]
        return fmap + torch.tanh(self.alpha) * (g * s_map)


class GlobalFiLMAdapter(nn.Module):
    """Channel-only Global FiLM ablation (pooled G1 -> scale/shift, no spatial grid)."""
    def __init__(self, gnn_dim: int, cnn_channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(gnn_dim, cnn_channels),
            nn.LayerNorm(cnn_channels),
            nn.GELU(),
            nn.Linear(cnn_channels, cnn_channels * 2),
        )
        self.alpha_gamma = nn.Parameter(torch.zeros(1))
        self.alpha_beta = nn.Parameter(torch.zeros(1))

    def forward(self, fmap, h_pool):
        B, C, _, _ = fmap.shape
        gb = self.mlp(h_pool).view(B, 2 * C, 1, 1)
        gamma, beta = gb[:, :C], gb[:, C:]
        return (1.0 + torch.tanh(self.alpha_gamma) * gamma) * fmap + torch.tanh(self.alpha_beta) * beta


class ShapifyVisionModel(nn.Module):
    """
    Pretrained ResNet-12 with late-stage unfreezing + optional frozen G1 injection:
      - mode='ctrl'         : No G1 (unfrozen CNN control)
      - mode='post_s4_splat': Medial-Radius Splat after Stage 4 (640 x 5 x 5)
      - mode='pre_s4_splat' : Medial-Radius Splat after Stage 3 (320 x 10 x 10) -> Stage 4
      - mode='pre_s4_film'  : Global FiLM after Stage 3 (320 x 10 x 10) -> Stage 4
    """
    VALID_MODES = ("ctrl", "post_s4_splat", "pre_s4_splat", "pre_s4_film")

    def __init__(
        self,
        cfg,
        mode: str = "pre_s4_splat",
        unfreeze_stages=(4,),
        g1_ckpt_path: str = None,
    ):
        super().__init__()
        self.mode = str(mode).lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"Unknown shapify mode: {self.mode}")
        self.unfreeze_stages = tuple(int(s) for s in unfreeze_stages)

        # 1. Pretrained Vision Backbone (ResNet-12)
        self.cnn = resnet12(keep_prob=1.0)  # DropBlock off for stable fine-tuning
        if cfg.model.vision_checkpoint:
            MultimodalFewShotNetwork.load_checkpoint(
                None, self.cnn, cfg.model.vision_checkpoint, "vision_encoder.cnn"
            )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 640

        # Freeze entire CNN first, then unfreeze Conv2d in requested stages only
        for p in self.cnn.parameters():
            p.requires_grad = False

        stage_map = {
            1: self.cnn.layer1,
            2: self.cnn.layer2,
            3: self.cnn.layer3,
            4: self.cnn.layer4,
        }
        self.anchor_params = {}
        unfrozen_cnt = 0
        for s in self.unfreeze_stages:
            for name, m in stage_map[s].named_modules():
                if isinstance(m, nn.Conv2d):
                    for pname, p in m.named_parameters():
                        p.requires_grad = True
                        full_name = f"layer{s}.{name}.{pname}"
                        self.anchor_params[full_name] = p.detach().clone()
                        unfrozen_cnt += 1
        print(
            f"--> [Shapify] mode={self.mode} | Unfroze {unfrozen_cnt} Conv2d tensors "
            f"in stages {self.unfreeze_stages} (all BN frozen)."
        )

        # 2. Frozen Pure-Shape G1 + Shapify Bridge
        self.gnn = None
        self.adapter = None
        if self.mode != "ctrl":
            if not g1_ckpt_path:
                raise ValueError(f"mode='{self.mode}' requires g1_ckpt_path.")
            self.gnn = GraphEncoder(
                node_feat_dim=cfg.model.node_feat_dim,
                edge_feat_dim=cfg.model.edge_feat_dim,
                hidden_dim=cfg.model.graph_hidden_dim,
                edge_prop_mode=cfg.model.edge_prop_mode,
                num_layers=cfg.model.num_layers,
                gnn_dropout=0.0,
                use_global_dist=cfg.model.use_global_dist,
                app_feat_dim=0,
                use_app_node_input=False,
                use_app_edges=False,
            )
            ckpt = torch.load(g1_ckpt_path, map_location="cpu", weights_only=False)
            state = {
                k.replace("graph_encoder.", ""): v
                for k, v in ckpt["model_state_dict"].items()
            }
            missing, unexpected = self.gnn.load_state_dict(state, strict=False)
            self.gnn.eval()
            for p in self.gnn.parameters():
                p.requires_grad = False
            print(
                f"--> [Shapify] Loaded FROZEN G1 from {g1_ckpt_path} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )

            gnn_dim = self.gnn.out_dim  # 512
            if self.mode == "pre_s4_splat":
                self.adapter = MedialRadiusSplatAdapter(gnn_dim=gnn_dim, cnn_channels=320)
            elif self.mode == "post_s4_splat":
                self.adapter = MedialRadiusSplatAdapter(gnn_dim=gnn_dim, cnn_channels=640)
            elif self.mode == "pre_s4_film":
                self.adapter = GlobalFiLMAdapter(gnn_dim=gnn_dim, cnn_channels=320)

    def train(self, mode: bool = True):
        """Keeps G1 and all CNN BatchNorm2d / DropBlock layers strictly in .eval()."""
        super().train(mode)
        if self.gnn is not None:
            self.gnn.eval()
        for m in self.cnn.modules():
            if isinstance(m, (nn.BatchNorm2d, DropBlock)):
                m.eval()
        return self

    def l2_sp_loss(self):
        """Elastic L2-SP tether pulling unfrozen Conv2d weights toward pretrained theta^(0)."""
        stage_map = {
            1: self.cnn.layer1,
            2: self.cnn.layer2,
            3: self.cnn.layer3,
            4: self.cnn.layer4,
        }
        loss = torch.zeros((), device=next(self.cnn.parameters()).device)
        for s in self.unfreeze_stages:
            for name, m in stage_map[s].named_modules():
                if isinstance(m, nn.Conv2d):
                    for pname, p in m.named_parameters():
                        full_name = f"layer{s}.{name}.{pname}"
                        ref = self.anchor_params[full_name].to(p.device)
                        loss = loss + F.mse_loss(p, ref, reduction="sum")
        return 0.5 * loss

    @staticmethod
    def _per_vector_center(x):
        return x - x.mean(dim=-1, keepdim=True)

    def forward_features(self, images, graph_batch=None):
        f1 = self.cnn.layer1(images)
        f2 = self.cnn.layer2(f1)
        f3 = self.cnn.layer3(f2)

        if self.mode in ("pre_s4_splat", "pre_s4_film"):
            with torch.no_grad():
                h_pool, h_nodes = self.gnn(graph_batch, return_nodes=True)
            if self.mode == "pre_s4_splat":
                f3 = self.adapter(f3, h_nodes, graph_batch.pos_xyr, graph_batch.batch)
            else:
                f3 = self.adapter(f3, h_pool)

        f4 = self.cnn.layer4(f3)

        if self.mode == "post_s4_splat":
            with torch.no_grad():
                _, h_nodes = self.gnn(graph_batch, return_nodes=True)
            f4 = self.adapter(f4, h_nodes, graph_batch.pos_xyr, graph_batch.batch)

        pooled = self.avgpool(f4).flatten(1)
        return self._per_vector_center(pooled)
