# data/dataset.py
import os
import torch
from torch_geometric.data import Dataset, Data
from PIL import Image


_GRAPH_SUFFIXES = ("_se_tcg_coarse", "_se_tcg", "_coarse")


def _strip_graph_suffix(pt_filename: str) -> str:
    stem = pt_filename[:-3] if pt_filename.endswith(".pt") else pt_filename
    for suffix in _GRAPH_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


class MultimodalFSLDataset(Dataset):
    """
    High-Speed Multimodal Few-Shot Learning Dataset.

    Optimizations:
      - In-memory set resolution: Eliminates slow network stat/exists calls on HPC storage.
      - Modality-aware bypass: Skips image discovery when modality == 'graph',
        and skips .pt graph loading when modality == 'vision'.
      - Exact suffix stripping: Safe for datasets with underscores in filenames (CUB, Cars).
    """
    def __init__(
        self,
        cfg,
        modality: str,
        split: str = "train",
        vision_transform=None,
        graph_transform=None,
    ):
        super().__init__(root=None, transform=None, pre_transform=None)

        self.cfg = cfg
        self.split = split
        self.modality = modality
        self.split_dir = os.path.join(cfg.data_root, split)

        self.vision_transform = vision_transform
        self.graph_transform = graph_transform

        self.samples = self._load_and_group_files()
        self.labels = [s["class_idx"] for s in self.samples]
        self.base_names = [s["base_name"] for s in self.samples]

    def _resolve_image_name(self, pt_filename, class_files_set):
        """Exact stem resolution against in-memory directory file set."""
        stem = _strip_graph_suffix(pt_filename)
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
            candidate = stem + ext
            if candidate in class_files_set:
                return candidate
        return None

    def _load_and_group_files(self):
        samples = []

        use_coarse = bool(self.cfg.graph.use_coarse)
        mode_str = "COARSE" if use_coarse else "UNCOARSE"

        with os.scandir(self.split_dir) as dir_entries:
            class_folders = sorted(e.name for e in dir_entries if e.is_dir())

        for class_idx, class_name in enumerate(class_folders):
            class_path = os.path.join(self.split_dir, class_name)
            file_names = os.listdir(class_path)
            class_files_set = set(file_names)

            for fname in file_names:
                if use_coarse:
                    if not fname.endswith("_coarse.pt"):
                        continue
                else:
                    if not (fname.endswith(".pt") and not fname.endswith("_coarse.pt")):
                        continue

                pt_path = os.path.join(class_path, fname)

                img_path = None
                if self.modality in ("multimodal", "vision"):
                    img_name = self._resolve_image_name(fname, class_files_set)
                    if img_name is not None:
                        img_path = os.path.join(class_path, img_name)
                    else:
                        raise FileNotFoundError(f"Could not find matching image for {pt_path}")

                stem = _strip_graph_suffix(fname)
                base_name = stem.split("_aug_")[0] if "_aug_" in stem else stem

                samples.append({
                    "class_idx": class_idx,
                    "class_name": class_name,
                    "base_name": base_name,
                    "graph_path": pt_path,
                    "image_path": img_path,
                })

        samples.sort(key=lambda s: s["graph_path"])
        print(
            f"[{self.split.upper()} Set] Indexed {len(samples):,} samples "
            f"(Modality: {self.modality} | Mode: {mode_str})."
        )
        return samples

    def len(self):
        return len(self.samples)

    def get(self, idx):
        sample = self.samples[idx]

        # A. Load Graph Data
        if self.modality in ("multimodal", "graph"):
            data = torch.load(sample["graph_path"], weights_only=False)
            data.y = torch.tensor([sample["class_idx"]], dtype=torch.long)
            if self.graph_transform is not None:
                data = self.graph_transform(data)
        else:
            data = Data(y=torch.tensor([sample["class_idx"]], dtype=torch.long))

        # B. Load Vision Data
        if self.modality in ("multimodal", "vision"):
            if sample["image_path"] is None or not os.path.exists(sample["image_path"]):
                raise FileNotFoundError(f"Image not found at {sample['image_path']}.")
            with Image.open(sample["image_path"]) as im:
                image = im.convert("RGB")
            if self.vision_transform is None:
                raise ValueError("vision_transform cannot be None when modality includes vision.")
            data.x_img = self.vision_transform(image)

        return data
