# eval.py
import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from data.dataset import MultimodalFSLDataset
from data.transforms import get_graph_transform, get_vision_transform
from models import DistReconHead, load_checkpoint
from train import evaluate_dist_recon
from utils import build_locked_episodic_loader, evaluate_1nn, seed_everything


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    if not cfg.checkpoint_path:
        raise ValueError("eval.py requires checkpoint_path=<path_to_best_model.pth>.")

    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    model, ckpt = load_checkpoint(cfg.checkpoint_path, device)
    model_cfg = OmegaConf.create(ckpt["model_cfg"])
    modality = model_cfg.modality

    print(
        f"Loaded {cfg.checkpoint_path} | Modality: {modality} | "
        f"Epoch: {ckpt['epoch']} | Val: {ckpt['best_val_acc']:.2f}%"
    )
    print(
        f"Evaluating {cfg.task.n_way}-Way {cfg.task.n_shot}-Shot "
        f"({cfg.task.test_episodes} locked episodes) | Method: {cfg.eval_method}"
    )

    g_tf = get_graph_transform(cfg) if modality in ("graph", "multimodal") else None
    v_tf = (
        get_vision_transform(cfg, train_jitter=False, random_erasing=False)
        if modality in ("vision", "multimodal")
        else None
    )

    test_set = MultimodalFSLDataset(
        cfg.dataset, modality=modality, split="test",
        vision_transform=v_tf, graph_transform=g_tf,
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

    if cfg.eval_method == "1nn":
        acc, ci = evaluate_1nn(
            model, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
        )
        print(f"\nFINAL TEST (1-NN): {acc:.2f}% ± {ci:.2f}%")
        if cfg.eval_null_graph and model.supports_null_graph:
            null_acc, null_ci = evaluate_1nn(
                model, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query,
                device, shuffle_graphs=True,
            )
            print(
                f"NULL-GRAPH TEST (1-NN): {null_acc:.2f}% ± {null_ci:.2f}% "
                f"(Delta: {null_acc - acc:+.2f}%)"
            )
    elif cfg.eval_method == "dist_recon":
        head = DistReconHead(
            attn_scale=cfg.stage.attn_scale,
            logit_scale=cfg.stage.logit_scale,
            use_deepemd_weights=cfg.stage.use_deepemd_weights,
        ).to(device)
        acc, ci = evaluate_dist_recon(
            model, head, test_loader, cfg.task.n_way, cfg.task.n_shot, cfg.task.n_query, device
        )
        print(f"\nFINAL TEST (DistRecon): {acc:.2f}% ± {ci:.2f}%")
    else:
        raise ValueError(f"Unsupported eval_method: '{cfg.eval_method}'")


if __name__ == "__main__":
    main()
