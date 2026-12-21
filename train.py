# train.py
import os
import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import MultimodalFSLDataset
from data.samplers import EpisodicBatchSampler
from data.transforms import get_graph_transform, get_vision_transform
from models import DistReconHead, build_optimizers, l2_sp_loss, load_checkpoint
from models.backbones.resnet12 import DropBlock
from utils import (
    build_locked_episodic_loader,
    collate_multimodal,
    seed_everything,
    seed_worker,
)


@torch.no_grad()
def evaluate_dist_recon(model, head, loader, n_way, k_shot, q_query, device):
    model.eval()
    head.eval()
    accs = []
    targets = torch.arange(n_way, device=device).repeat_interleave(q_query)
    for imgs, graphs, _ in loader:
        if imgs is not None:
            imgs = imgs.to(device, non_blocking=True)
        if graphs is not None:
            graphs = graphs.to(device, non_blocking=True)
        global_emb, tokens, mask = model.forward_features(
            imgs=imgs, graphs=graphs, return_local=True
        )
        logits = head(global_emb, tokens, mask, n_way=n_way, k_shot=k_shot)
        accs.append((logits.argmax(dim=-1) == targets).float().mean().item() * 100.0)
    accs = np.asarray(accs, dtype=np.float64)
    ci95 = float(1.96 * accs.std(ddof=1) / np.sqrt(len(accs))) if len(accs) > 1 else 0.0
    return float(accs.mean()), ci95


def _freeze_bn_and_dropblock(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, DropBlock)):
            m.eval()


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    if not cfg.checkpoint_path:
        raise ValueError("Stage-2 train.py requires checkpoint_path=<stage1_ckpt>.")

    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(cfg.save_dir, "checkpoints")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
    if os.path.abspath(ckpt_path) == os.path.abspath(cfg.checkpoint_path):
        raise ValueError("Stage-2 save_dir would overwrite its own Stage-1 checkpoint_path.")
    if os.path.exists(ckpt_path) and not OmegaConf.select(cfg, "overwrite", default=False):
        raise FileExistsError(
            f"Checkpoint already exists at {ckpt_path}. "
            "Pass +overwrite=true or set a new save_dir to avoid clobbering."
        )
    os.makedirs(ckpt_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(cfg.save_dir, "config.yaml"))

    model, s1_ckpt = load_checkpoint(cfg.checkpoint_path, device)
    model_cfg = OmegaConf.create(s1_ckpt["model_cfg"])
    modality = model_cfg.modality

    head = DistReconHead(
        attn_scale=cfg.stage.attn_scale,
        logit_scale=cfg.stage.logit_scale,
        use_deepemd_weights=cfg.stage.use_deepemd_weights,
    ).to(device)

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

    train_sampler = EpisodicBatchSampler(
        train_set.labels,
        train_set.base_names,
        cfg.task.train_n_way,
        cfg.task.n_shot,
        cfg.task.train_n_query,
        cfg.task.train_episodes,
    )
    train_loader = DataLoader(
        train_set,
        batch_sampler=train_sampler,
        collate_fn=collate_multimodal,
        num_workers=cfg.num_workers,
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

    anchor_params = {
        n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
    }
    main_opt, main_sched, aux_opt, aux_sched = build_optimizers(cfg.stage, model, head)
    if hasattr(model, "gnn") and cfg.stage.gnn_lr > 0.0:
        for p in model.gnn.parameters():
            p.requires_grad = True
        model.gnn_unfrozen = True
    criterion = nn.CrossEntropyLoss()
    train_targets = torch.arange(cfg.task.train_n_way, device=device).repeat_interleave(
        cfg.task.train_n_query
    )

    best_val_acc, val_ci = evaluate_dist_recon(
        model, head, val_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
    )
    print(f"Epoch 000 (Zero-Shot DistRecon) | Locked Val: {best_val_acc:.2f}% ± {val_ci:.2f}%")
    torch.save(
        {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "model_cfg": s1_ckpt["model_cfg"],
            "best_val_acc": best_val_acc,
        },
        ckpt_path,
    )

    for epoch in range(1, cfg.stage.epochs + 1):
        model.train()
        _freeze_bn_and_dropblock(model)
        head.train()
        losses, accs = [], []

        for imgs, graphs, _ in tqdm(
            train_loader, desc=f"Ep {epoch:03d}/{cfg.stage.epochs:03d}", leave=False
        ):
            if imgs is not None:
                imgs = imgs.to(device, non_blocking=True)
            if graphs is not None:
                graphs = graphs.to(device, non_blocking=True)

            main_opt.zero_grad(set_to_none=True)
            if aux_opt is not None and model.gnn_unfrozen:
                aux_opt.zero_grad(set_to_none=True)

            global_emb, tokens, mask = model.forward_features(
                imgs=imgs, graphs=graphs, return_local=True
            )
            logits = head(
                global_emb, tokens, mask, n_way=cfg.task.train_n_way, k_shot=cfg.task.n_shot
            )
            loss = criterion(logits, train_targets)
            if cfg.stage.l2_sp_weight > 0.0:
                loss = loss + cfg.stage.l2_sp_weight * l2_sp_loss(model, anchor_params)

            loss.backward()
            if cfg.stage.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.stage.grad_clip)
            main_opt.step()
            if aux_opt is not None and model.gnn_unfrozen:
                aux_opt.step()

            losses.append(loss.item())
            accs.append((logits.argmax(dim=-1) == train_targets).float().mean().item() * 100.0)

        main_sched.step()
        if aux_sched is not None and model.gnn_unfrozen:
            aux_sched.step()

        if (epoch % cfg.stage.val_every == 0) or (epoch == cfg.stage.epochs):
            val_acc, val_ci = evaluate_dist_recon(
                model, head, val_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
            )
            print(
                f"Epoch {epoch:03d}/{cfg.stage.epochs:03d} | Loss: {np.mean(losses):.4f} | "
                f"Train: {np.mean(accs):.2f}% | Locked Val: {val_acc:.2f}% ± {val_ci:.2f}%",
                flush=True,
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "model_cfg": s1_ckpt["model_cfg"],
                        "best_val_acc": best_val_acc,
                    },
                    ckpt_path,
                )
                print(f"  -> [SAVED NEW BEST] Locked Val: {best_val_acc:.2f}%", flush=True)

    # Final Locked 10k Test Evaluation
    best_model, best_ckpt = load_checkpoint(ckpt_path, device)
    test_loader = build_locked_episodic_loader(
        test_set,
        n_way=cfg.task.n_way,
        k_shot=cfg.task.n_shot,
        q_query=cfg.task.n_query,
        n_episodes=cfg.task.test_episodes,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )
    test_acc, test_ci = evaluate_dist_recon(
        best_model, head, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
    )
    print(f"FINAL 10k TEST DistRecon ({modality}, Ep {best_ckpt['epoch']}): {test_acc:.2f}% ± {test_ci:.2f}%")


if __name__ == "__main__":
    main()
