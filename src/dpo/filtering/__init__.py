"""Two-model filter/generator strategy (Hölder-DPO noise filter → clean generator).

 and the 2026-05-27 meeting §3.8.
This package orchestrates the already-implemented contamination estimators
(``dpo.losses.holder_dpo``) outside the training loop; it adds no new loss math.
"""
from dpo.filtering.scoring import score_pairs
from dpo.filtering.classifier import classify_mislabels
from dpo.filtering.clean_export import export_clean_subset
