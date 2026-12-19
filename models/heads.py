# models/heads.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class NormalizedLinear(nn.Module):
    """Cosine-similarity classifier head for Stage-1 CE and DKD pretraining."""
    def __init__(self, in_dim: int, num_classes: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = F.normalize(x, p=2, dim=-1)
        w_n = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_n, w_n)


class DistReconHead(nn.Module):
    """
    Stage-2 Bidirectional Local Set-to-Set Reconstruction Distance Head.
    Supports optional DeepEMD pairwise cross-reference foreground weighting.
    Works identically on shock nodes (graph / multimodal) and 5x5 grids (vision).
    """
    def __init__(
        self,
        attn_scale: float = 10.0,
        logit_scale: float = 10.0,
        use_deepemd_weights: bool = True,
    ):
        super().__init__()
        self.attn_scale = float(attn_scale)
        self.logit_scale = float(logit_scale)
        self.use_deepemd_weights = bool(use_deepemd_weights)

    @staticmethod
    def _pairwise_weights(tokens_a, mask_a, global_b):
        """DeepEMD cross-reference foreground weighting: ReLU(z_u . s_bar) + 1e-3."""
        # tokens_a: [A, K, D], global_b: [B, D] -> weights: [A, B, K]
        w = torch.einsum("akd, bd -> abk", tokens_a, global_b)
        w = F.relu(w) + 1e-3
        w = w.masked_fill(~mask_a.unsqueeze(1), 0.0)
        return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    def forward(self, global_emb, tokens, mask, n_way: int, k_shot: int):
        """
        Args:
            global_emb: [N_s + N_q, D]
            tokens:     [N_s + N_q, K, D]
            mask:       [N_s + N_q, K] bool
        Returns:
            logits: [N_q, n_way]
        """
        n_support = n_way * k_shot
        g_s = F.normalize(global_emb[:n_support], p=2, dim=-1)
        g_q = F.normalize(global_emb[n_support:], p=2, dim=-1)
        T_s = F.normalize(tokens[:n_support], p=2, dim=-1)
        T_q = F.normalize(tokens[n_support:], p=2, dim=-1)
        M_s = mask[:n_support]
        M_q = mask[n_support:]

        cos_sim = torch.einsum("qid, sjd -> qsij", T_q, T_s)
        scores = cos_sim * self.attn_scale

        A_q2s = torch.nan_to_num(
            F.softmax(scores.masked_fill(~M_s.unsqueeze(0).unsqueeze(2), -1e9), dim=-1),
            nan=0.0,
        )
        A_s2q = torch.nan_to_num(
            F.softmax(scores.masked_fill(~M_q.unsqueeze(1).unsqueeze(3), -1e9), dim=-2),
            nan=0.0,
        )

        err_q = (2.0 - 2.0 * (A_q2s * cos_sim).sum(dim=-1)).masked_fill(~M_q.unsqueeze(1), 0.0)
        err_s = (2.0 - 2.0 * (A_s2q * cos_sim).sum(dim=-2)).masked_fill(~M_s.unsqueeze(0), 0.0)

        if self.use_deepemd_weights:
            w_q = self._pairwise_weights(T_q, M_q, g_s)          # [Q, S, K_q]
            w_s = self._pairwise_weights(T_s, M_s, g_q).transpose(0, 1)  # [Q, S, K_s]
            d_q2s = (w_q * err_q).sum(dim=-1)
            d_s2q = (w_s * err_s).sum(dim=-1)
        else:
            d_q2s = err_q.sum(dim=-1) / M_q.sum(dim=-1, keepdim=True).clamp(min=1.0)
            d_s2q = err_s.sum(dim=-1) / M_s.sum(dim=-1, keepdim=True).t().clamp(min=1.0)

        dist = 0.5 * (d_q2s + d_s2q)  # [Q, S]
        if k_shot > 1:
            dist = dist.view(dist.size(0), n_way, k_shot).mean(dim=-1)
        return -self.logit_scale * dist
