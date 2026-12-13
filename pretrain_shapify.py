# pretrain_shapify.py
import math
import os
import random
import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Batch
from tqdm import tqdm

from data.dataset import MultimodalFSLDataset
from data.samplers import BaseImageRandomAugSampler, EpisodicBatchSampler
from data.transforms import get_dual_crop_transform, get_graph_transform, get_vision_transform
from models.shapify import ShapifyVisionModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def collate_pretrain(data_list):
    targets = torch.tensor([d.y.item() for d in data_list], dtype=torch.long)
    imgs = torch.stack([d.x_img for d in data_list], dim=0)
    has_crop = hasattr(data_list[0], "x_img_crop")
    imgs_crop = torch.stack([d.x_img_crop for d in data_list], dim=0) if has_crop else None
    for d in data_list:
        del d.x_img
        if has_crop:
            del d.x_img_crop
    graphs = Batch.from_data_list(data_list) if hasattr(data_list[0], "edge_index") else None
    return imgs, imgs_crop, graphs, targets


def collate_episodic(data_list):
    imgs = torch.stack([d.x_img for d in data_list], dim=0)
    for d in data_list:
        del d.x_img
    graphs = Batch.from_data_list(data_list) if hasattr(data_list[0], "edge_index") else None
    return imgs, graphs


class NormalizedLinear(nn.Module):
    def __init__(self, in_features, out_features, scale=16.0):
        super().__init__()
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        return self.scale * F.linear(F.normalize(x, p=2, dim=-1), F.normalize(self.weight, p=2, dim=-1))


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


@torch.no_grad()
def init_classifier_from_v1_means(model, classifier, train_loader, num_classes, device):
    """Initializes 64-way cosine classifier weights with base-class centroids."""
    model.eval()
    sums = torch.zeros(num_classes, model.out_dim, device=device)
    counts = torch.zeros(num_classes, 1, device=device)
    for imgs, _, graphs, targets in tqdm(train_loader, desc="Init Class Means", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if graphs is not None:
            graphs = graphs.to(device, non_blocking=True)
        feats = F.normalize(model.forward_features(imgs, graphs), p=2, dim=-1)
        sums.index_add_(0, targets, feats)
        counts.index_add_(0, targets, torch.ones(targets.size(0), 1, device=device))
    means = F.normalize(sums / counts.clamp(min=1.0), p=2, dim=-1)
    classifier.weight.data.copy_(means)
    print("--> [Init] Initialized 64-way cosine classifier from base-class centroids.")


def fit_teacher_classifier(teacher_model, teacher_classifier, train_loader, num_classes, device, epochs=15):
    """Fits a frozen teacher's 64-way cosine head on cached embeddings (~15s) when not saved in ckpt."""
    teacher_model.eval()
    all_feats, all_targets = [], []
    with torch.no_grad():
        for imgs, _, graphs, targets in tqdm(train_loader, desc="Cache Teacher Feats", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            if graphs is not None:
                graphs = graphs.to(device, non_blocking=True)
            feats = F.normalize(teacher_model.forward_features(imgs, graphs), p=2, dim=-1)
            all_feats.append(feats.cpu())
            all_targets.append(targets.cpu())

    feats_t = torch.cat(all_feats, dim=0)
    targets_t = torch.cat(all_targets, dim=0)

    # Warm-start head with exact class centroids
    sums = torch.zeros(num_classes, teacher_model.out_dim)
    counts = torch.zeros(num_classes, 1)
    sums.index_add_(0, targets_t, feats_t)
    counts.index_add_(0, targets_t, torch.ones(targets_t.size(0), 1))
    teacher_classifier.weight.data.copy_(F.normalize(sums / counts.clamp(min=1.0), p=2, dim=-1).to(device))

    ds = TensorDataset(feats_t, targets_t)
    loader = DataLoader(ds, batch_size=512, shuffle=True)
    opt = optim.AdamW(teacher_classifier.parameters(), lr=1e-2, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss()

    teacher_classifier.train()
    last_acc = 0.0
    for _ in range(epochs):
        correct, total = 0, 0
        for f_b, y_b in loader:
            f_b, y_b = f_b.to(device), y_b.to(device)
            opt.zero_grad(set_to_none=True)
            logits = teacher_classifier(f_b)
            loss = crit(logits, y_b)
            loss.backward()
            opt.step()
            correct += (logits.argmax(dim=-1) == y_b).sum().item()
            total += y_b.size(0)
        sched.step()
        last_acc = 100.0 * correct / max(1, total)

    teacher_classifier.eval()
    for p in teacher_classifier.parameters():
        p.requires_grad = False
    print(f"--> [DKD Teacher] Fitted missing 64-way head on cached features ({epochs} ep, Train Acc: {last_acc:.2f}%).")


@torch.no_grad()
def evaluate_1nn(model, loader, n_way, n_shot, n_query, device, shuffle_graphs=False):
    model.eval()
    targets = torch.arange(n_way).repeat_interleave(n_query).long().to(device)
    n_support = n_way * n_shot
    accs = []
    for imgs, graphs in loader:
        imgs = imgs.to(device, non_blocking=True)
        if graphs is not None:
            if shuffle_graphs:
                g_list = graphs.to_data_list()
                perm = torch.randperm(len(g_list)).tolist()
                graphs = Batch.from_data_list([g_list[i] for i in perm])
            graphs = graphs.to(device, non_blocking=True)
        emb = F.normalize(model.forward_features(imgs, graphs), p=2, dim=-1)
        proto = F.normalize(emb[:n_support].view(n_way, n_shot, -1).mean(dim=1), p=2, dim=-1)
        preds = torch.mm(emb[n_support:], proto.t()).argmax(dim=-1)
        accs.append((preds == targets).float().mean().item() * 100.0)
    mean_acc = float(np.mean(accs))
    ci = float(1.96 * np.std(accs) / np.sqrt(len(accs)))
    return mean_acc, ci


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    set_seed(int(cfg.seed))
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Read Shapify CLI overrides (+shapify.*)
    sh_mode = str(OmegaConf.select(cfg, "shapify.mode", default="pre_s4_splat")).lower()
    from_scratch = bool(OmegaConf.select(cfg, "shapify.from_scratch", default=False))
    unfreeze = OmegaConf.select(cfg, "shapify.unfreeze_stages", default=[4])
    g1_ckpt = OmegaConf.select(
        cfg,
        "shapify.g1_ckpt",
        default="experiments/ps_repro_clean_600ep/stage1_gen1_ce/checkpoints/best_model.pth",
    )
    gnn_drop_p = float(OmegaConf.select(cfg, "shapify.gnn_drop_p", default=0.0))
    alpha_init = float(
        OmegaConf.select(cfg, "shapify.alpha_init", default=0.1 if from_scratch else 0.0)
    )
    min_sigma_cells = float(OmegaConf.select(cfg, "shapify.min_sigma_cells", default=1.0))
    cnn_lr = float(
        OmegaConf.select(cfg, "shapify.cnn_lr", default=0.1 if from_scratch else 1e-4)
    )
    adapter_lr = float(
        OmegaConf.select(cfg, "shapify.adapter_lr", default=0.1 if from_scratch else 1e-3)
    )
    weight_decay = float(OmegaConf.select(cfg, "shapify.weight_decay", default=5e-4))
    l2_sp_lambda = float(
        OmegaConf.select(cfg, "shapify.l2_sp", default=0.0 if from_scratch else 1e-2)
    )
    cosine_scale = float(OmegaConf.select(cfg, "shapify.cosine_scale", default=16.0))
    use_jitter = bool(OmegaConf.select(cfg, "shapify.train_jitter", default=True))
    use_re = bool(OmegaConf.select(cfg, "shapify.random_erasing", default=False))
    use_dual_crop = bool(OmegaConf.select(cfg, "shapify.dual_batch_crop", default=False))
    unfreeze_gnn_epoch = int(OmegaConf.select(cfg, "shapify.unfreeze_gnn_epoch", default=0))
    gnn_lr = float(OmegaConf.select(cfg, "shapify.gnn_lr", default=2e-5))
    val_every = int(
        OmegaConf.select(cfg, "shapify.val_every", default=2 if from_scratch else 1)
    )
    warmup_epochs = int(
        OmegaConf.select(cfg, "shapify.warmup_epochs", default=5 if from_scratch else 0)
    )

    # Optional Born-Again Self-Distillation (DKD) overrides
    distill_teacher_path = OmegaConf.select(cfg, "shapify.distill_teacher_path", default=None)
    distill_alpha = float(OmegaConf.select(cfg, "shapify.distill_alpha", default=0.3))
    distill_temp = float(OmegaConf.select(cfg, "shapify.distill_temp", default=4.0))
    distill_dkd_beta = float(OmegaConf.select(cfg, "shapify.distill_dkd_beta", default=8.0))
    teacher_g1_ckpt = OmegaConf.select(cfg, "shapify.teacher_g1_ckpt", default=None) or g1_ckpt

    epochs = int(cfg.training.epochs)
    batch_size = int(cfg.training.batch_size)
    num_workers = int(cfg.training.num_workers)
    num_classes = int(cfg.dataset.num_classes)
    save_dir = cfg.training.save_dir
    os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)
    ckpt_path = os.path.join(save_dir, "checkpoints", "best_model.pth")

    ds_modality = "vision" if sh_mode == "ctrl" else "multimodal"
    g_tf = get_graph_transform(cfg) if ds_modality == "multimodal" else None
    v_tf_train = get_vision_transform(cfg, train_jitter=use_jitter, random_erasing=use_re)
    v_tf_crop = (
        get_dual_crop_transform(cfg, train_jitter=use_jitter, random_erasing=use_re)
        if use_dual_crop
        else None
    )
    v_tf_eval = get_vision_transform(cfg, train_jitter=False, random_erasing=False)

    train_set = MultimodalFSLDataset(
        cfg.dataset,
        modality=ds_modality,
        split="train",
        vision_transform=v_tf_train,
        graph_transform=g_tf,
        crop_vision_transform=v_tf_crop,
    )
    val_set = MultimodalFSLDataset(cfg.dataset, modality=ds_modality, split="val", vision_transform=v_tf_eval, graph_transform=g_tf)
    test_set = MultimodalFSLDataset(cfg.dataset, modality=ds_modality, split="test", vision_transform=v_tf_eval, graph_transform=g_tf)

    train_sampler = BaseImageRandomAugSampler(train_set.labels, train_set.base_names, shuffle=True)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, sampler=train_sampler, drop_last=True,
        num_workers=num_workers, collate_fn=collate_pretrain, pin_memory=True,
        persistent_workers=(num_workers > 0), worker_init_fn=seed_worker,
    )

    n_way, n_shot, n_query = int(cfg.task.n_way), int(cfg.task.n_shot), int(cfg.task.n_query)

    # Locked 600 validation episodes
    val_sampler = EpisodicBatchSampler(val_set.labels, val_set.base_names, n_way, n_shot, n_query, int(cfg.task.val_episodes))
    rng_np, rng_py = np.random.get_state(), random.getstate()
    np.random.seed(int(cfg.seed) + 10000)
    random.seed(int(cfg.seed) + 10000)
    fixed_val_eps = list(val_sampler)
    np.random.set_state(rng_np)
    random.setstate(rng_py)
    val_loader = DataLoader(val_set, batch_sampler=fixed_val_eps, collate_fn=collate_episodic, num_workers=num_workers, pin_memory=True)

    model = ShapifyVisionModel(
        cfg,
        mode=sh_mode,
        unfreeze_stages=unfreeze,
        g1_ckpt_path=g1_ckpt,
        from_scratch=from_scratch,
        gnn_drop_p=gnn_drop_p,
        alpha_init=alpha_init,
        min_sigma_cells=min_sigma_cells,
    ).to(device)
    classifier = NormalizedLinear(model.out_dim, num_classes, scale=cosine_scale).to(device)

    # Optional clean train loader (used for V1 centroid init or fitting missing teacher head)
    clean_init_loader = None
    if (not from_scratch) or (distill_teacher_path is not None):
        train_set_clean = MultimodalFSLDataset(
            cfg.dataset, modality=ds_modality, split="train",
            vision_transform=v_tf_eval, graph_transform=g_tf,
        )
        clean_init_loader = DataLoader(
            train_set_clean, batch_size=batch_size,
            sampler=BaseImageRandomAugSampler(train_set_clean.labels, train_set_clean.base_names, shuffle=False),
            num_workers=num_workers, collate_fn=collate_pretrain, pin_memory=True,
        )

    if not from_scratch:
        init_classifier_from_v1_means(model, classifier, clean_init_loader, num_classes, device)

    # Optional Frozen DKD Teacher
    teacher_model, teacher_classifier = None, None
    if distill_teacher_path:
        t_ckpt = torch.load(distill_teacher_path, map_location="cpu", weights_only=False)
        teacher_model = ShapifyVisionModel(
            cfg,
            mode=sh_mode,
            unfreeze_stages=unfreeze,
            g1_ckpt_path=teacher_g1_ckpt,
            from_scratch=from_scratch,
            gnn_drop_p=0.0,
            alpha_init=alpha_init,
            min_sigma_cells=min_sigma_cells,
        ).to(device)
        teacher_model.load_state_dict(t_ckpt["model_state_dict"], strict=True)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False

        teacher_classifier = NormalizedLinear(teacher_model.out_dim, num_classes, scale=cosine_scale).to(device)
        if "classifier_state_dict" in t_ckpt:
            teacher_classifier.load_state_dict(t_ckpt["classifier_state_dict"])
            teacher_classifier.eval()
            for p in teacher_classifier.parameters():
                p.requires_grad = False
            print(f"--> [DKD Teacher] Loaded frozen teacher + saved head from {distill_teacher_path}")
        else:
            print(f"--> [DKD Teacher] Loaded frozen teacher from {distill_teacher_path} (no saved head; fitting...)")
            fit_teacher_classifier(teacher_model, teacher_classifier, clean_init_loader, num_classes, device, epochs=15)

        print(
            f"--> [DKD Self-Distillation] alpha={distill_alpha}, T={distill_temp}, beta={distill_dkd_beta}"
        )

    cnn_params = [p for p in model.cnn.parameters() if p.requires_grad]
    fresh_params = list(classifier.parameters()) + [
        p for p in model.adapters.parameters() if p.requires_grad
    ]

    if from_scratch:
        optimizer = optim.SGD(
            [{"params": cnn_params + fresh_params, "lr": cnn_lr, "weight_decay": weight_decay}],
            momentum=0.9,
            nesterov=True,
        )
        if warmup_epochs > 0:
            warmup_sched = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-5
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    else:
        optimizer = optim.SGD(
            [
                {"params": cnn_params, "lr": cnn_lr, "weight_decay": 0.0},
                {"params": fresh_params, "lr": adapter_lr, "weight_decay": weight_decay},
            ],
            momentum=0.9,
            nesterov=True,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    gnn_optimizer, gnn_scheduler = None, None
    if unfreeze_gnn_epoch > 0 and model.gnn is not None:
        gnn_optimizer = optim.AdamW(model.gnn.parameters(), lr=gnn_lr, weight_decay=1e-4)
        gnn_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            gnn_optimizer, T_max=max(1, epochs - unfreeze_gnn_epoch + 1), eta_min=1e-6
        )

    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    print("=" * 80)
    print(
        f"  SHAPIFY PRETRAIN | mode={sh_mode} | from_scratch={from_scratch} | "
        f"gnn_drop={gnn_drop_p} | min_sigma={min_sigma_cells} | dual_crop={use_dual_crop} | "
        f"unfreeze_gnn_ep={unfreeze_gnn_epoch} | DKD={teacher_model is not None} | "
        f"jitter={use_jitter} | rand_erase={use_re} | L2-SP={l2_sp_lambda}"
    )
    if not from_scratch:
        ep0_val, ep0_ci = evaluate_1nn(model, val_loader, n_way, n_shot, n_query, device)
        best_val_acc = ep0_val
        torch.save(
            {
                "epoch": 0,
                "model_state_dict": model.state_dict(),
                "classifier_state_dict": classifier.state_dict(),
                "best_val_acc": best_val_acc,
            },
            ckpt_path,
        )
        print(f"  Epoch 000/{epochs:03d} | Locked Val Global 1-NN: {ep0_val:.2f}% ± {ep0_ci:.2f}% (V1 Baseline)")
    print("=" * 80)

    for epoch in range(1, epochs + 1):
        if unfreeze_gnn_epoch > 0 and epoch == unfreeze_gnn_epoch:
            model.unfreeze_gnn()

        model.train()
        classifier.train()
        losses, accs = [], []

        for imgs, imgs_crop, graphs, targets in tqdm(train_loader, desc=f"Ep {epoch:03d}/{epochs:03d}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            imgs_crop = imgs_crop.to(device, non_blocking=True) if imgs_crop is not None else None
            targets = targets.to(device, non_blocking=True)
            if graphs is not None:
                graphs = graphs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if gnn_optimizer is not None and model.gnn_unfrozen:
                gnn_optimizer.zero_grad(set_to_none=True)

            feats = model.forward_features(imgs, graphs, images_crop=imgs_crop)
            logits = classifier(feats)
            ce_loss = criterion(logits, targets)

            if teacher_model is not None:
                with torch.no_grad():
                    t_feats = teacher_model.forward_features(imgs, graphs)
                    t_logits = teacher_classifier(t_feats)
                kd_loss = _dkd_loss(
                    logits, t_logits, targets,
                    alpha=1.0, beta=distill_dkd_beta, temp=distill_temp,
                )
                base_loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kd_loss
            else:
                base_loss = ce_loss

            loss = base_loss + (l2_sp_lambda * model.l2_sp_loss() if l2_sp_lambda > 0.0 else 0.0)
            loss.backward()

            if not from_scratch:
                torch.nn.utils.clip_grad_norm_(cnn_params + fresh_params, max_norm=2.0)
            optimizer.step()

            if gnn_optimizer is not None and model.gnn_unfrozen:
                torch.nn.utils.clip_grad_norm_(model.gnn.parameters(), max_norm=1.0)
                gnn_optimizer.step()

            losses.append(base_loss.item())
            accs.append((logits.argmax(dim=-1) == targets).float().mean().item() * 100.0)

        scheduler.step()
        if gnn_scheduler is not None and model.gnn_unfrozen:
            gnn_scheduler.step()

        do_val = (epoch % val_every == 0) or (epoch == epochs)
        if do_val:
            val_acc, val_ci = evaluate_1nn(model, val_loader, n_way, n_shot, n_query, device)
            loss_label = "Loss" if teacher_model is not None else "CE"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | {loss_label}: {np.mean(losses):.4f} | "
                f"Train: {np.mean(accs):.2f}% | Locked Val: {val_acc:.2f}% ± {val_ci:.2f}% | "
                f"LR: {optimizer.param_groups[0]['lr']:.5f}{model.alpha_summary()}"
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "classifier_state_dict": classifier.state_dict(),
                        "best_val_acc": best_val_acc,
                    },
                    ckpt_path,
                )
                print(f"  -> [SAVED NEW BEST] Locked Val: {best_val_acc:.2f}%")
        elif epoch % 10 == 0:
            loss_label = "Loss" if teacher_model is not None else "CE"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | {loss_label}: {np.mean(losses):.4f} | "
                f"Train: {np.mean(accs):.2f}% | LR: {optimizer.param_groups[0]['lr']:.5f}"
            )

    # --- Final 10,000-Episode Test Evaluation ---
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    print(f"\n>>> Evaluating Best Checkpoint (Epoch {best_ckpt['epoch']}, Val {best_ckpt['best_val_acc']:.2f}%) on 10k Test...")

    test_sampler = EpisodicBatchSampler(test_set.labels, test_set.base_names, n_way, n_shot, n_query, int(cfg.task.test_episodes))
    test_loader = DataLoader(test_set, batch_sampler=test_sampler, collate_fn=collate_episodic, num_workers=num_workers, pin_memory=True)
    test_acc, test_ci = evaluate_1nn(model, test_loader, n_way, n_shot, n_query, device, shuffle_graphs=False)
    print(f"FINAL 10k TEST ({sh_mode}): {test_acc:.2f}% ± {test_ci:.2f}%")

    if sh_mode != "ctrl":
        null_acc, null_ci = evaluate_1nn(model, test_loader, n_way, n_shot, n_query, device, shuffle_graphs=True)
        print(f"NULL-GRAPH 10k TEST ({sh_mode}, shuffled G1): {null_acc:.2f}% ± {null_ci:.2f}% (Delta: {null_acc - test_acc:+.2f}%)")


if __name__ == "__main__":
    main()
