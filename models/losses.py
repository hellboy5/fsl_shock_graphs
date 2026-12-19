# models/losses.py
import torch
import torch.nn.functional as F


def dkd_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 8.0,
    temperature: float = 4.0,
) -> torch.Tensor:
    """
    Decoupled Knowledge Distillation (Zhao et al., CVPR 2022).
    """
    gt_mask = torch.zeros_like(logits_student, dtype=torch.bool).scatter_(
        1, target.unsqueeze(1), True
    )
    other_mask = ~gt_mask

    pred_s = F.softmax(logits_student / temperature, dim=1)
    pred_t = F.softmax(logits_teacher / temperature, dim=1)

    p_s_gt = (pred_s * gt_mask).sum(dim=1, keepdim=True)
    p_s_other = (pred_s * other_mask).sum(dim=1, keepdim=True)
    p_t_gt = (pred_t * gt_mask).sum(dim=1, keepdim=True)
    p_t_other = (pred_t * other_mask).sum(dim=1, keepdim=True)

    cat_s = torch.cat([p_s_gt, p_s_other], dim=1).clamp(min=1e-7)
    cat_t = torch.cat([p_t_gt, p_t_other], dim=1).clamp(min=1e-7)
    tckd = F.kl_div(cat_s.log(), cat_t, reduction="batchmean") * (temperature ** 2)

    log_pred_s_nc = F.log_softmax(
        logits_student / temperature - 1e4 * gt_mask.float(), dim=1
    )
    pred_t_nc = F.softmax(
        logits_teacher / temperature - 1e4 * gt_mask.float(), dim=1
    )
    nckd = F.kl_div(log_pred_s_nc, pred_t_nc, reduction="batchmean") * (temperature ** 2)

    return alpha * tckd + beta * nckd


def l2_sp_loss(model: torch.nn.Module, anchor_params: dict) -> torch.Tensor:
    """Elastic L2-SP weight tether to pretrained anchor parameters (Stage 2)."""
    device = next(model.parameters()).device
    loss = torch.zeros((), device=device)
    for name, p in model.named_parameters():
        if p.requires_grad and name in anchor_params:
            loss = loss + F.mse_loss(p, anchor_params[name].to(p.device), reduction="sum")
    return 0.5 * loss
