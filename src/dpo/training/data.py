"""Data-loader setup helpers for DPO training (curriculum / stratum batching)."""
import torch
from torch.utils.data import DataLoader

from dpo.preference.dataset import collate_preference_pairs


def setup_strata(train_dataset, curriculum, curriculum_schedule,
                 batch_adaptive_t, dw_weight_mode, batch_size):
    """Group training pairs by stratum and build curriculum / batch-adaptive-T state.

    Returns a dict with keys:
        stratum_indices, n_strata, boundaries, stage1_strata, stage2_strata,
        stratum_loaders, stratum_t_ranges.
    Values are None / defaults when the corresponding feature is disabled; the
    epoch loop only reads boundaries/stage*_strata when curriculum is enabled.
    """
    # Curriculum setup: group pairs by stratum (dynamic n_bins)
    stratum_indices = None
    n_strata = 3  # default; overridden below when data is scanned
    if curriculum or batch_adaptive_t:
        max_s = max(pair.get("stratum", 0) for pair in train_dataset.pairs)
        n_strata = max_s + 1
        stratum_indices = {s: [] for s in range(n_strata)}
        for i, pair in enumerate(train_dataset.pairs):
            s = pair.get("stratum", n_strata - 1)
            stratum_indices[s].append(i)
        for s, idxs in stratum_indices.items():
            print(f"  Stratum {s}: {len(idxs)} pairs")

    boundaries = None
    stage1_strata = None
    stage2_strata = None
    if curriculum:
        boundaries = [int(x) for x in curriculum_schedule.split(",")]
        # Split strata into ~3 groups; exact backwards-compat for n_strata==3
        stage1_start = (n_strata * 2 + 2) // 3   # e.g. n=3→2, n=5→4
        stage2_start = (n_strata + 2) // 3       # e.g. n=3→1, n=5→2
        stage1_strata = list(range(stage1_start, n_strata))
        stage2_strata = list(range(stage2_start, n_strata))
        print(f"Curriculum enabled: boundaries at epochs {boundaries}")
        print(f"  Stage 1 (ep 0-{boundaries[0]-1}): strata {stage1_strata} "
              f"({sum(len(stratum_indices[s]) for s in stage1_strata)} pairs)")
        print(f"  Stage 2 (ep {boundaries[0]}-{boundaries[1]-1}): strata {stage2_strata} "
              f"({sum(len(stratum_indices[s]) for s in stage2_strata)} pairs)")
        print(f"  Stage 3 (ep {boundaries[1]}+): all strata ({len(train_dataset)} pairs)")

    if dw_weight_mode != "off":
        print(f"|dW| pair weighting enabled: mode={dw_weight_mode} "
              f"(|dW| is the PROPERTY margin, not the reward margin)")

    # Batch-level adaptive T setup — t-ranges keyed by stratum (dynamic n_bins)
    if n_strata == 3 and (curriculum or batch_adaptive_t):
        stratum_t_ranges = {0: (1, 200), 1: (100, 600), 2: (400, 1000)}
    elif curriculum or batch_adaptive_t:
        stratum_t_ranges = {}
        for s in range(n_strata):
            frac = s / max(1, n_strata - 1)
            t_low = int(round(1 + frac * 399))
            t_high = int(round(200 + frac * 800))
            stratum_t_ranges[s] = (t_low, t_high)
    else:
        stratum_t_ranges = {0: (1, 200), 1: (100, 600), 2: (400, 1000)}
    stratum_loaders = None
    if batch_adaptive_t:
        stratum_loaders = {}
        for s, idxs in stratum_indices.items():
            if len(idxs) > 0:
                subset = torch.utils.data.Subset(train_dataset, idxs)
                stratum_loaders[s] = DataLoader(
                    subset, batch_size=batch_size, shuffle=True,
                    collate_fn=collate_preference_pairs, num_workers=0,
                )
        t_low, t_high = stratum_t_ranges[0]
        print(f"Batch-level adaptive T enabled:")
        for s, (tl, th) in stratum_t_ranges.items():
            n = len(stratum_indices.get(s, []))
            print(f"  Stratum {s}: T=[{tl},{th}], {n} pairs")

    return {
        "stratum_indices": stratum_indices,
        "n_strata": n_strata,
        "boundaries": boundaries,
        "stage1_strata": stage1_strata,
        "stage2_strata": stage2_strata,
        "stratum_loaders": stratum_loaders,
        "stratum_t_ranges": stratum_t_ranges,
    }
