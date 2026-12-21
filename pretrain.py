# pretrain.py
import os
import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import MultimodalFSLDataset
from data.samplers import BaseImageRandomAugSampler
from data.transforms import get_graph_transform, get_vision_transform
from models import (
    NormalizedLinear,
    build_model,
    build_optimizers,
    dkd_loss,
    load_checkpoint,
)
from utils import (
    build_locked_episodic_loader,
    collate_multimodal,
    evaluate_1nn,
    seed_everything,
    seed_worker,
)


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(cfg.save_dir, "checkpoints")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
    if os.path.exists(ckpt_path) and not OmegaConf.select(cfg, "overwrite", default=False):
        raise FileExistsError(
            f"Checkpoint already exists at {ckpt_path}. "
            "Pass +overwrite=true or set a new save_dir to avoid clobbering."
        )
    os.makedirs(ckpt_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(cfg.save_dir, "config.yaml"))

    modality = cfg.model.modality
    g_tf = get_graph_transform(cfg) if modality in ("graph", "multimodal") else None
    v_tf_train = (
        get_vision_transform(
            cfg,
            train_jitter=cfg.stage.train_jitter,
            random_erasing=cfg.stage.random_erasing,
        )
        if modality in ("vision", "multimodal")
        else None
    )
    v_tf_eval = (
        get_vision_transform(cfg, train_jitter=False, random_erasing=False)
        if modality in ("vision", "multimodal")
        else None
    )

    train_set = MultimodalFSLDataset(
        cfg.dataset, modality=modality, split="train",
        vision_transform=v_tf_train, graph_transform=g_tf,
    )
    val_set = MultimodalFSLDataset(
        cfg.dataset, modality=modality, split="val",
        vision_transform=v_tf_eval, graph_transform=g_tf,
    )
    test_set = MultimodalFSLDataset(
        cfg.dataset, modality=modality, split="test",
        vision_transform=v_tf_eval, graph_transform=g_tf,
    )

    train_sampler = BaseImageRandomAugSampler(
        train_set.labels, train_set.base_names, shuffle=True
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.stage.batch_size,
        sampler=train_sampler,
        drop_last=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_multimodal,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
        worker_init_fn=seed_worker,
    )
    val_loader = build_locked_episodic_loader(
        val_set,
        n_way=cfg.task.n_way,
        k_shot=cfg.task.n_shot,
        q_query=cfg.task.n_query,
        n_episodes=cfg.task.val_episodes,
        seed=cfg.seed + 10000,
        num_workers=cfg.num_workers,
    )

    model = build_model(cfg.model).to(device)
    classifier = NormalizedLinear(
        model.out_dim, cfg.dataset.num_classes, scale=cfg.stage.cls_scale
    ).to(device)

    # Optional Frozen DKD Teacher (self-describing Gold checkpoint)
    teacher, teacher_head = None, None
    if cfg.stage.distill.teacher_ckpt:
        teacher, t_ckpt = load_checkpoint(cfg.stage.distill.teacher_ckpt, device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        teacher_head = NormalizedLinear(
            teacher.out_dim, cfg.dataset.num_classes, scale=cfg.stage.cls_scale
        ).to(device)
        teacher_head.load_state_dict(t_ckpt["classifier_state_dict"], strict=True)
        teacher_head.eval()
        for p in teacher_head.parameters():
            p.requires_grad = False
        print(
            f"--> [DKD] Loaded frozen teacher from {cfg.stage.distill.teacher_ckpt} "
            f"(alpha={cfg.stage.distill.alpha}, T={cfg.stage.distill.temp}, "
            f"beta={cfg.stage.distill.beta})"
        )

    main_opt, main_sched, aux_opt, aux_sched = build_optimizers(
        cfg.stage, model, classifier
    )
    if getattr(model, "unfreeze_gnn_epoch", 0) > 0 and aux_opt is None:
        raise ValueError(
            f"unfreeze_gnn_epoch={model.unfreeze_gnn_epoch} requires stage.gnn_lr > 0 "
            "so aux_opt is constructed."
        )
    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0.0

    print("=" * 80)
    print(
        f"  PRETRAIN | modality={modality} | epochs={cfg.stage.epochs} | "
        f"opt={cfg.stage.optimizer} (lr={cfg.stage.lr}) | DKD={teacher is not None}"
    )
    print("=" * 80)

    for epoch in range(1, cfg.stage.epochs + 1):
        model.on_epoch_start(epoch)
        if hasattr(model, "gnn") and aux_opt is not None:
            expected_grad = bool(model.gnn_unfrozen)
            if any(p.requires_grad != expected_grad for p in model.gnn.parameters()):
                raise RuntimeError(
                    f"Epoch {epoch}: GNN requires_grad state does not match gnn_unfrozen={expected_grad}."
                )
        model.train()
        classifier.train()
        losses, accs = [], []

        for imgs, graphs, targets in tqdm(
            train_loader, desc=f"Ep {epoch:03d}/{cfg.stage.epochs:03d}", leave=False
        ):
            if imgs is not None:
                imgs = imgs.to(device, non_blocking=True)
            if graphs is not None:
                graphs = graphs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            main_opt.zero_grad(set_to_none=True)
            if aux_opt is not None and model.gnn_unfrozen:
                aux_opt.zero_grad(set_to_none=True)

            feats = model.forward_features(imgs=imgs, graphs=graphs)
            logits = classifier(feats)
            ce_loss = criterion(logits, targets)

            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher_head(
                        teacher.forward_features(imgs=imgs, graphs=graphs)
                    )
                kd = dkd_loss(
                    logits, t_logits, targets,
                    alpha=1.0,
                    beta=cfg.stage.distill.beta,
                    temperature=cfg.stage.distill.temp,
                )
                loss = (
                    (1.0 - cfg.stage.distill.alpha) * ce_loss
                    + cfg.stage.distill.alpha * kd
                )
            else:
                loss = ce_loss

            loss.backward()
            if cfg.stage.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.stage.grad_clip)
            main_opt.step()

            if aux_opt is not None and model.gnn_unfrozen:
                torch.nn.utils.clip_grad_norm_(model.gnn.parameters(), 1.0)
                aux_opt.step()

            losses.append(loss.item())
            accs.append((logits.argmax(dim=-1) == targets).float().mean().item() * 100.0)

        main_sched.step()
        if aux_sched is not None and model.gnn_unfrozen:
            aux_sched.step()

        if (epoch % cfg.stage.val_every == 0) or (epoch == cfg.stage.epochs):
            val_acc, val_ci = evaluate_1nn(
                model, val_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
            )
            print(
                f"Epoch {epoch:03d}/{cfg.stage.epochs:03d} | Loss: {np.mean(losses):.4f} | "
                f"Train: {np.mean(accs):.2f}% | Locked Val: {val_acc:.2f}% ± {val_ci:.2f}% | "
                f"LR: {main_opt.param_groups[0]['lr']:.5f}{model.log_summary()}",
                flush=True,
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "classifier_state_dict": classifier.state_dict(),
                        "model_cfg": OmegaConf.to_container(cfg.model, resolve=True),
                        "stage_cfg": OmegaConf.to_container(cfg.stage, resolve=True),
                        "dataset_cfg": OmegaConf.to_container(cfg.dataset, resolve=True),
                        "seed": int(cfg.seed),
                        "best_val_acc": best_val_acc,
                    },
                    ckpt_path,
                )
                print(f"  -> [SAVED NEW BEST] Locked Val: {best_val_acc:.2f}%", flush=True)

    # Final Locked 10k Test Evaluation
    best_model, best_ckpt = load_checkpoint(ckpt_path, device)
    print(
        f"\n>>> Evaluating Best Checkpoint (Ep {best_ckpt['epoch']}, "
        f"Val {best_ckpt['best_val_acc']:.2f}%) on {cfg.task.test_episodes} Test Episodes..."
    )
    test_loader = build_locked_episodic_loader(
        test_set,
        n_way=cfg.task.n_way,
        k_shot=cfg.task.n_shot,
        q_query=cfg.task.n_query,
        n_episodes=cfg.task.test_episodes,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )
    test_acc, test_ci = evaluate_1nn(
        best_model, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
    )
    print(f"FINAL 10k TEST ({modality}): {test_acc:.2f}% ± {test_ci:.2f}%")

    if best_model.supports_null_graph:
        null_acc, null_ci = evaluate_1nn(
            best_model, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query,
            device, shuffle_graphs=True,
        )
        print(
            f"NULL-GRAPH 10k TEST ({modality}): {null_acc:.2f}% ± {null_ci:.2f}% "
            f"(Delta: {null_acc - test_acc:+.2f}%)"
        )


if __name__ == "__main__":
    main()
