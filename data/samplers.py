# data/samplers.py
import numpy as np
from collections import defaultdict
from torch.utils.data import Sampler


class EpisodicBatchSampler(Sampler):
    """
    Leakage-Proof Hierarchical Episodic Sampler for Few-Shot Learning.

    Guarantees:
      1. Zero Base-Image Collisions: No two augmentations of the same physical
         base image appear in the same episode.
      2. Dynamic Augmentation Handling: Safely handles varying augmentation counts.
      3. Deterministic Evaluation: Collapses cleanly on val/test splits with 1 image.
      4. Strict Way Validation: Raises ValueError if n_way exceeds available classes.
    """
    def __init__(self, labels, base_names, n_way, k_shot, q_query, episodes_per_epoch):
        super().__init__(None)
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.episodes_per_epoch = episodes_per_epoch

        self.classes = np.unique(labels)
        if self.n_way > len(self.classes):
            raise ValueError(
                f"Requested n_way={self.n_way}, but split only has {len(self.classes)} classes."
            )

        self.class_to_base_to_indices = {c: defaultdict(list) for c in self.classes}
        for idx, (label, base_name) in enumerate(zip(labels, base_names)):
            self.class_to_base_to_indices[label][base_name].append(idx)

        self.class_to_base_names = {
            c: list(self.class_to_base_to_indices[c].keys()) for c in self.classes
        }

    def __iter__(self):
        for _ in range(self.episodes_per_epoch):
            support_indices = []
            query_indices = []

            selected_classes = np.random.choice(self.classes, self.n_way, replace=False)

            for c in selected_classes:
                base_names_for_class = self.class_to_base_names[c]
                samples_needed = self.k_shot + self.q_query

                if len(base_names_for_class) < samples_needed:
                    raise ValueError(
                        f"Class {c} only has {len(base_names_for_class)} unique base images, "
                        f"but {samples_needed} are required per episode!"
                    )

                selected_bases = np.random.choice(
                    base_names_for_class,
                    samples_needed,
                    replace=False,
                )

                selected_indices = []
                for base in selected_bases:
                    aug_indices = self.class_to_base_to_indices[c][base]
                    chosen_aug_idx = np.random.choice(aug_indices)
                    selected_indices.append(chosen_aug_idx)

                support_indices.extend(selected_indices[:self.k_shot])
                query_indices.extend(selected_indices[self.k_shot:])

            yield support_indices + query_indices

    def __len__(self):
        return self.episodes_per_epoch


class BaseImageRandomAugSampler(Sampler):
    """
    Samples exactly ONE random augmentation per unique (class, base_name) per epoch.
    Fixes the epoch definition so 1 epoch = 1 pass over unique base images.
    """
    def __init__(self, labels, base_names, shuffle=True):
        super().__init__(None)
        self.shuffle = shuffle
        grouped = defaultdict(list)
        for idx, (label, base_name) in enumerate(zip(labels, base_names)):
            grouped[(int(label), str(base_name))].append(idx)
        self.groups = list(grouped.values())

    def __iter__(self):
        order = np.random.permutation(len(self.groups)) if self.shuffle else np.arange(len(self.groups))
        indices = [int(np.random.choice(self.groups[i])) for i in order]
        return iter(indices)

    def __len__(self):
        return len(self.groups)
