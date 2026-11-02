"""Canonical preference-pair construction from scored generated structures.

Distilled from ``scripts/create_pairs_margin_ablation.py``
(the dated experiment script stays frozen as a reproducibility record; see
 item P1-E).

Scope (2026-06-02): only the recommended ``random`` and ``pure_random`` modes are
implemented — these are the working default for the active reward–property misalignment
work. The ``quartile`` / ``stratified`` / ``csp`` modes are intentionally **not** ported
yet; they can be added on demand if a future experiment needs them (keeping this module
small and clean is preferred over completeness).

Input contract (all modes):
  scores:        list[dict] — one entry per generated structure; each has ``valid: bool``
                 and the property under ``property_key`` (e.g. ``total_magmom``,
                 ``energy_per_atom``). Iterated by index.
  crystal_list:  list[dict] — crystal dicts; each has at least ``num_atoms``.
  valid_indices: list[int]  — maps a ``scores`` index → the ``crystal_list`` index.

Output contract: ``list[PreferencePair]`` (see the TypedDict below). This is the canonical
schema consumed by ``PreferencePairDataset`` (``winner_crystal`` / ``loser_crystal`` /
``margin``) and by the P1-C / P1-D diagnostics. The older scalar ``winner_energy`` form is
deprecated.

Property direction is **explicit** (``higher_is_better``): the source script hardcoded
"winner = higher property value", which is correct for magmom but wrong for energy /
formation energy (lower is better). Callers must state the direction.
"""
import logging
from collections import defaultdict
from typing import Any, TypedDict

import numpy as np

logger = logging.getLogger(__name__)

#: Modes ported into ``src/`` so far. See module docstring for the deferred ones.
SUPPORTED_MODES = ("random", "pure_random")

#: Modes that exist in the dated scripts but are intentionally not ported yet.
DEFERRED_MODES = ("quartile", "stratified", "csp")

#: CHGNet property noise floor (eV/atom) used as the default ``random`` margin filter.
DEFAULT_NOISE_FLOOR = 0.05


class PreferencePair(TypedDict):
    """Canonical preference-pair record produced by :func:`build_pairs`.

    Keys:
        winner_crystal: Crystal dict for the preferred structure.
        loser_crystal:  Crystal dict for the dispreferred structure.
        winner_score:   Full score dict for the winner.
        loser_score:    Full score dict for the loser.
        margin:         ``|winner_prop - loser_prop|``; always >= 0.
        property:       The ``property_key`` used to build the pair.
        stratum:        Bin index (0 for random / pure_random — no binning).
        stratum_range:  Human-readable stratum bound, e.g. ``"[0.05,inf)"``.
    """

    winner_crystal: dict
    loser_crystal: dict
    winner_score: dict
    loser_score: dict
    margin: float
    property: str
    stratum: int
    stratum_range: str


def _collect_valid_entries(
    scores: list[dict],
    crystal_list: list[dict],
    valid_indices: list[int],
    property_key: str,
) -> list[dict]:
    """Gather structures that are valid and carry the requested property.

    Returns a list of entry dicts with keys ``crystal``, ``score``, and
    ``property_value``. Entries lacking ``valid=True`` or a non-None
    ``property_key`` value are dropped.
    """
    entries: list[dict] = []
    for idx, score in enumerate(scores):
        if not score.get("valid", False):
            continue
        prop_val = score.get(property_key)
        if prop_val is None:
            continue
        crystal_idx = valid_indices[idx] if idx < len(valid_indices) else idx
        entries.append(
            {
                "crystal": crystal_list[crystal_idx],
                "score": score,
                "property_value": float(prop_val),
            }
        )
    return entries


def _orient_pair(
    entry_a: dict,
    entry_b: dict,
    property_key: str,
    higher_is_better: bool,
    margin: float,
    stratum_range: str,
) -> PreferencePair:
    """Build a :class:`PreferencePair`, choosing winner/loser by direction.

    ``entry_a`` is the higher-property entry, ``entry_b`` the lower-property one.
    If ``higher_is_better`` the winner is ``entry_a`` (magmom-like); otherwise the
    winner is ``entry_b`` (energy-like, lower is better).
    """
    winner, loser = (entry_a, entry_b) if higher_is_better else (entry_b, entry_a)
    return PreferencePair(
        winner_crystal=winner["crystal"],
        loser_crystal=loser["crystal"],
        winner_score=winner["score"],
        loser_score=loser["score"],
        margin=float(margin),
        property=property_key,
        stratum=0,
        stratum_range=stratum_range,
    )


def _build_random_pairs(
    entries: list[dict],
    property_key: str,
    num_pairs: int,
    *,
    higher_is_better: bool,
    min_margin: float,
    same_n: bool,
    seed: int,
) -> list[PreferencePair]:
    """Uniform-random pairing within comparable pools (the ``random`` family).

    Pairs are drawn uniformly from candidate pools (same-N groups when
    ``same_n``), keeping only pairs whose property gap is >= ``min_margin``.
    With ``min_margin == 0.0`` this is ``pure_random`` (keeps sub-noise-floor
    pairs); with ``min_margin > 0`` it is the noise-filtered ``random`` mode.

    Note: sampling is with replacement, so the returned list may contain
    duplicate pairs — this is intentional and matches the validated ablation
    experiment (the loser/winner pools are not deduplicated).
    """
    if num_pairs <= 0:
        return []
    if len(entries) < 2:
        logger.warning("Not enough valid entries (%d) to build pairs.", len(entries))
        return []

    rng = np.random.RandomState(seed)
    props = np.array([e["property_value"] for e in entries])

    # Build the candidate pools: one per atom-count group (same_n) or a single
    # global pool. Only pools with >= 2 members can yield a pair.
    pools: list[list[int]] = []
    if same_n:
        groups: dict[Any, list[int]] = defaultdict(list)
        for i, entry in enumerate(entries):
            groups[entry["crystal"]["num_atoms"]].append(i)
        pools = [members for members in groups.values() if len(members) >= 2]
        logger.info(
            "  same-N pools: %d (from %d valid structures)", len(pools), len(entries)
        )
    else:
        pools = [list(range(len(entries)))]

    if not pools:
        logger.warning("No candidate pool has >= 2 members; cannot build pairs.")
        return []

    pool_keys = list(range(len(pools)))
    stratum_range = f"[{min_margin},inf)"
    pairs: list[PreferencePair] = []
    attempts = 0
    max_attempts = num_pairs * 500

    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        pool = pools[pool_keys[rng.randint(len(pool_keys))]]
        gi, gj = rng.randint(len(pool)), rng.randint(len(pool))
        if gi == gj:
            continue
        i, j = pool[gi], pool[gj]
        # Orient so that i is the higher-property entry.
        if props[i] < props[j]:
            i, j = j, i
        margin = float(props[i] - props[j])
        if margin < min_margin:
            continue
        pairs.append(
            _orient_pair(
                entries[i], entries[j], property_key, higher_is_better,
                margin, stratum_range,
            )
        )

    if len(pairs) < num_pairs:
        logger.warning(
            "  %d pairs short of target (%d/%d) after %d attempts.",
            num_pairs - len(pairs), len(pairs), num_pairs, attempts,
        )

    margins = np.array([p["margin"] for p in pairs]) if pairs else np.array([])
    sub_floor = int((margins < DEFAULT_NOISE_FLOOR).sum()) if pairs else 0
    sub_floor_frac = (sub_floor / len(margins)) if len(margins) else 0.0
    logger.info(
        "  built %d/%d pairs (%d attempts, accept=%.3f); "
        "sub-noise-floor (<%.2f eV/atom): %d (%.1f%%) "
        "[Holder-DPO contamination fraction]",
        len(pairs), num_pairs, attempts, len(pairs) / max(attempts, 1),
        DEFAULT_NOISE_FLOOR, sub_floor, sub_floor_frac * 100,
    )
    return pairs


def build_pairs(
    mode: str,
    scores: list[dict],
    crystal_list: list[dict],
    valid_indices: list[int],
    property_key: str,
    num_pairs: int,
    *,
    higher_is_better: bool,
    min_margin: float = DEFAULT_NOISE_FLOOR,
    same_n: bool = True,
    seed: int = 42,
) -> list[PreferencePair]:
    """Build preference pairs from scored generated structures.

    Default / required modes: ``"random"``, ``"pure_random"`` (recommended 
    "random within a comparable pool"). The ``"quartile"`` / ``"stratified"`` /
    ``"csp"`` modes are deferred (see module docstring); requesting one raises
    ``NotImplementedError``.

    Args:
        mode: One of :data:`SUPPORTED_MODES`. ``"random"`` keeps only pairs with a
            property gap >= ``min_margin`` (CHGNet noise floor); ``"pure_random"``
            keeps all pairs (margin floor forced to 0.0).
        scores: Per-structure score dicts (see module docstring input contract).
        crystal_list: Crystal dicts indexed via ``valid_indices``.
        valid_indices: Maps a ``scores`` index → a ``crystal_list`` index.
        property_key: Score key to compare (e.g. ``"total_magmom"``,
            ``"energy_per_atom"``).
        num_pairs: Target number of pairs to produce.
        higher_is_better: Property orientation. ``True`` for magmom (winner = higher
            value); ``False`` for energy / formation energy (winner = lower value).
            REQUIRED — the source script wrongly hardcoded "higher wins".
        min_margin: Minimum property gap to accept a pair (``random`` mode). Ignored
            for ``pure_random`` (forced to 0.0). Default = CHGNet noise floor.
        same_n: If True, pair only structures with equal atom count (a "comparable
            pool"). Recommended for random/pure_random.
        seed: RNG seed (uses ``np.random.RandomState`` to match the validated
            ablation experiment's sampling).

    Returns:
        A list of :class:`PreferencePair` dicts (length <= ``num_pairs``).

    Raises:
        NotImplementedError: If ``mode`` is a deferred strategy.
        ValueError: If ``mode`` is unknown.
    """
    if mode in DEFERRED_MODES:
        raise NotImplementedError(
            f"mode={mode!r} is not ported into src/ yet (deferred by design). "
            f"Supported modes: {SUPPORTED_MODES}."
        )
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unknown mode={mode!r}. Supported: {SUPPORTED_MODES}.")

    effective_min_margin = 0.0 if mode == "pure_random" else float(min_margin)
    logger.info(
        "build_pairs(mode=%s, property=%s, higher_is_better=%s, "
        "min_margin=%.3f, same_n=%s, num_pairs=%d)",
        mode, property_key, higher_is_better, effective_min_margin, same_n, num_pairs,
    )

    entries = _collect_valid_entries(scores, crystal_list, valid_indices, property_key)
    return _build_random_pairs(
        entries,
        property_key,
        num_pairs,
        higher_is_better=higher_is_better,
        min_margin=effective_min_margin,
        same_n=same_n,
        seed=seed,
    )


def inject_label_noise(
    pairs: list[PreferencePair],
    flip_rate: float,
    seed: int = 42,
) -> tuple[list[PreferencePair], list[int]]:
    """Flip ``winner_crystal`` / ``loser_crystal`` for a random subset of pairs.

    Implements Case (i) "baked" label-noise injection (see
, 8, 9) and is the
    single source of flip semantics shared by the construction-time baker
    (``contaminate.bake_contaminated_split``) and the training-time path
    (``train_dpo``). It is **byte-identical** to the historical inline flip block:

        n_flip = int(N * flip_rate)
        rng = np.random.RandomState(seed)
        flipped_indices = sorted(rng.choice(N, n_flip, replace=False).tolist())

    Only ``winner_crystal`` and ``loser_crystal`` are swapped; ``winner_score`` /
    ``loser_score`` / ``margin`` are left untouched (the contamination is in *which structure
    is preferred*, not in the property scores).

    The input list is **not** mutated: flipped entries are returned as new dicts (shallow copy
    with the two crystal keys swapped); unflipped entries are passed through by reference. This
    lets the baker keep the clean list intact for ``clean.pt``.

    Args:
        pairs: List of :class:`PreferencePair` dicts.
        flip_rate: Fraction of pairs to flip, in ``[0.0, 1.0)``. ``0.0`` is a no-op.
        seed: RNG seed (``np.random.RandomState``) — matches the validated flip block.

    Returns:
        ``(new_pairs, flipped_indices)`` where ``new_pairs`` is a new list of length
        ``len(pairs)`` and ``flipped_indices`` is the sorted list of flipped positions.

    Raises:
        ValueError: If ``flip_rate`` is outside ``[0.0, 1.0)``.
    """
    if not (0.0 <= flip_rate < 1.0):
        raise ValueError(f"flip_rate must be in [0.0, 1.0), got {flip_rate}.")

    n = len(pairs)
    new_pairs: list[PreferencePair] = list(pairs)
    if flip_rate == 0.0 or n == 0:
        return new_pairs, []

    n_flip = int(n * flip_rate)
    if n_flip == 0:
        return new_pairs, []

    rng = np.random.RandomState(seed)
    flipped_indices = sorted(rng.choice(n, size=n_flip, replace=False).tolist())
    for idx in flipped_indices:
        pair = pairs[idx]
        flipped = dict(pair)
        flipped["winner_crystal"], flipped["loser_crystal"] = (
            pair["loser_crystal"],
            pair["winner_crystal"],
        )
        new_pairs[idx] = flipped  # type: ignore[assignment]

    logger.info(
        "inject_label_noise: flipped %d/%d pairs (flip_rate=%.3f, seed=%d)",
        n_flip, n, flip_rate, seed,
    )
    return new_pairs, flipped_indices
