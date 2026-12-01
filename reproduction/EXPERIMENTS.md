# Manuscript experiment index

This index follows the final R4 manuscript. It maps the main experiments and Appendices A–P to preserved source and data. **Archiving source is not a fresh GPU reproduction.** The release audit checks file availability and selected numerical reaggregation; it does not claim that every training run has been repeated on a new machine.

## Paths and status

In the table, `P/` means `reproduction/legacy/project/`, `V/` means `reproduction/legacy/revision/`, and `R/` means `reproduction/legacy/r3/`. These are archived snapshots. Restore them with [prepare_workspace.py](../tools/prepare_workspace.py) before running; the actual revision directory becomes `runtime/project/revision4_20261013`, and `runtime/revision` is an alias. Dataset and pretrained-model locations are described in [DOWNLOADS.md](../docs/DOWNLOADS.md).

Generated large files are separate from Git: `artifacts/project/`, `artifacts/revision/`, `artifacts/r3/`, `artifacts/noise/`, and `artifacts/noise_cache/`. Original files remain unchanged; the restoration report records path changes. Use `--rebase-feature-paths` only with the trusted artifact archive and an installed PyTorch runtime.

- **Archived**: the indicated source or numerical files are preserved; this alone does not establish an independently repeated result.
- **Reaggregation-tested**: recorded numerical inputs were independently recomputed in the release audit.
- **Missing provenance**: a final-table configuration, its exact historical adapter, or its numerical source has not been located. A plotting constant is not a training log.

Small source/numerical records and the separately checksummed generated-artifact inventory were both examined. Logs stored in the artifact archive are not classified as missing merely because they are absent from Git. See [verification_summary.json](verification_summary.json) for numerical checks.

| Experiment | Manuscript | Source entry points (after restoration) | Recorded outputs / generated inputs | Release audit status |
|---|---|---|---|---|
| Core CIFAR label correction | §4, §5.2; Fig. 5; Table 1 | Top-level `TNDC_mod_labels_mllm_r3.py`; historical `P/TNDC_mod_labels_mllm.py` | `P/tndc_outputs/`, `P/results/`; `artifacts/project/saved_features/`; fixed labels in `artifacts/noise_cache/` | Source and corrected labels archived; CIFAR-100 archived label reaggregation checked |
| NDC motivation and coverage | Figs. 1, 4; Appendix A, Table 6, Fig. 10 | `P/train_and_save_losses.py`, `identify_ndc_classes.py`, `plot_loss_distribution.py`, `aggregate_R12.py` | `P/exp_results/`, `P/results/`; generated loss arrays and fixed noise | Reaggregation-tested for the six-row coverage/gain correlation (r=0.982366); gains are reported table values, not newly recovered training logs |
| Original CIFAR downstream methods | §5.3; Figs. 6–7 | `P/1_CE/`, `2_DivideMix/`, `4_LRA/`, `5_DLD/`, `6_OT-Filter/` | `P/exp_results/`; `artifacts/noise/` corrected labels | Historical code archived; third-party full retraining not revalidated |
| Component isolation | Table 2; Appendix B, Table 7 | Core ablation flags; `P/evaluate_R11_isolation.py`; historical `run_exp_R11.sh` | `P/tndc_outputs/`, `P/results/` | Reaggregation-tested: final table_R11_v2 numerical rows match; saved stats and K50-named log both record 10 representatives/class, unlike the stated 50 |
| Clustering choices | Appendix C, Tables 8–10 | Core `--cluster_metric`, `--min_cluster_size`, `--cluster_algo` | `P/tndc_outputs/`, `P/results/`, `R/` summaries | Reaggregation-tested: metric, minimum-cluster-size, and Affinity Propagation rows match the preserved label arrays |
| Semantic arbiter and sensitivity | Appendix D, Tables 11–15, Figs. 11–12 | `P/TNDC_mod_labels_clip.py`, core MLLM/prompt flags, `P/aggregate_R42.py` | `P/tndc_outputs/` tags `R42_default_*`, `R42a_*`, `R42b_*` | Reaggregation-tested for all 12 N/tau rows and prompts; CLIP final-table provenance and historical model-family runs remain unresolved |
| Class-specific confidence ratios | Appendix E, Tables 16–17, Fig. 13 | Core `--per_class_alpha`; `P/plot_elbow_curves_1line.py` | `P/tndc_outputs/`; original distance and classwise records | CIFAR-100 rows reaggregation-tested; CIFAR-10 labels and aggregate CSV archived |
| CIFAR five-seed label statistics | Appendix F, Tables 18–19 | `P/aggregate_R14.py`; historical `run_exp_R14.sh` | `P/tndc_outputs/*R14*`; seeds **7, 42, 123, 999, 2024** | CIFAR-100 five-seed rows reaggregation-tested; CIFAR-10 labels and five-row CSV archived |
| Matched-feature correction baselines | Appendix G, Tables 20–21 | `P/4_LRA/`, `P/5_DLD/`; their correction utilities | `P/exp_results/`, `R/`; `artifacts/project/saved_features/` | Utilities archived; exact final-table matched-feature run records are not identified in this release |
| Cost and scaling | Appendix H, Tables 22–23 | `P/revision3_experiments/run_clothing1m_scalability.py`, `extract_controlled_features.py`, `summarize_scalability.py`; `P/time_*_precorrection*.py` | `R/scalability/`, `R/scalability_full_staged/`; corresponding `artifacts/r3/` features/checkpoints | Archived: staged prefix/full1M statistics match reported clustering/MLLM times; older scalability/summary.json is an earlier unfinished snapshot |
| Real-data five-seed downstream | Table 3; Appendix L, Tables 26–27 | Preserved downstream code; `P/summarize_tndc_seeds.py` | `reported_results/real_five_seed.json`; archived training records where available; seeds **42, 1337, 2024, 99, 101** | Reaggregation-tested from retained reported five-seed endpoint values; original full training logs not yet matched to all 40 pairs |
| Natural Clothing1M NDC audit | Table 4, Fig. 9; Appendix N, Tables 28–30 | `V/scripts/audit_existing.py`, `audit_arbitration_replay.py`; `P/revision3_experiments/analyze_clothing1m_natural_tndc_effect.py` | `V/results/E1/`, `V/results/E2/`; `artifacts/r3/natural_ndc_clean_train/` | Code and local numerical evidence located; arbitration replay is separately identified |
| Trusted-image diagnostics | Table 5 | `P/revision3_experiments/build_controlled_manifest.py`, `generate_paired_idn.py`, `run_tndc_controlled.py` | `R/manifests/`, `R/controlled_idn/`, `R/controlled_tndc/`, `R/natural_ndc_balanced/`; feature bundles in `artifacts/r3/` | Source, manifests, labels and result statistics archived; use protocol/IDN60 variants, not earlier exploratory settings |
| Prototype representation diagnostics | Appendix N text | `V/scripts/test_clothing_pure_prototype.py`, `test_clothing_oracle_arbiter.py`, `diagnose_clothing_geometry.py`, `clothing_deep_diagnosis.py` | `V/results/clothing_pure_prototype_s42/`, `clothing_geometry_s42/`, `clothing_deep_diagnosis/` | Code and local numerical evidence located |
| NoiseCluster label correction | Appendix I, Table 24 | `V/scripts/run_e4_noisecluster.py`, `correction_metrics.py`; `V/vendor/NoiseCluster/` | `V/results/E4/`; `artifacts/revision/results/E4/latest_feature_checkpoint.pt` and feature/prediction arrays | Code and local numerical evidence located; external TSNE build required for a new run |
| NoiseCluster paired downstream | Appendix O, Table 31 | `V/noisecluster_end_to_end_20261109/train_pair.py` | `V/noisecluster_end_to_end_20261109/paired/`; common E4 checkpoint and retained mask | Reaggregation-tested: both 219-epoch continuations and the 25-class summary |
| Full-pool Clothing1M DLD | Appendix J, Table 25 | `V/scripts/prepare_e3_ratio10.py`; `V/dld_clothing_pair80_20261111/dld_pair.py` | `V/dld_clothing_pair80_20261111/`; `V/results/E3_ratio10_warm5/`; staged full1M artifact and `CC_net.pt` | Reaggregation-tested: both 80-epoch histories and selected-model test endpoints; in-memory models are not preserved |
| Open-set detection | Appendix K, Fig. 14 | `V/scripts/run_cifar80no.py`, `josrc_noisy_cifar.py`, `plot_open_eval.py` | `V/results/CIFAR80NO_open_eval_20261102_s42/` sample scores and curves | Reaggregation-tested from all 50,000 scores: AUROC, AP, fixed-filter counts |
| Three additional datasets: correction | Appendix M, Fig. 15 | `V/r12_r13_20261106/run_tndc.py`, `run_components.py`; `V/scripts/run_new_dataset_correction.py` | `V/results/E6/`, `V/r12_r13_20261106/results/`; corresponding generated feature artifacts | Code and local numerical evidence located |
| Recent CIFAR downstream methods | Appendix P, Fig. 16 | `V/scripts/train_extension_pair.py`; `V/downstream_20261108/train.py` | `V/results/E7/`, `V/downstream_20261108/` | Code and local numerical evidence located |
| Three additional datasets: downstream | Appendix P, Fig. 17 | `V/downstream_20261108/train.py`; `V/components_downstream_20261109/train.py` | Same output directories; `V/results/E6/`, `V/r12_r13_20261106/results/` labels; [recorded result index](reported_results/additional_downstream.json) | Reaggregation-tested: all 48 final runs from 50-epoch histories, including equal-weight means |

## Preserve these distinctions

- The final added datasets are OxfordPets, Food101, and UCF101. The final downstream plots use TNDC **α=0.9**, with Original, LRA*, DLD*, and TNDC. Later α=0.5/0.8 trials and OT-Filter are not substituted into these plots.
- The full-pool Clothing1M DLD experiment uses **α=0.1**, 80 epochs, and the model selected on validation. It does not replace the separate 64,000-image, five-seed results.
- The open-set experiment uses 80 known and 20 held-out CIFAR-100 classes, with **20% symmetric noise within the known classes**. Later IDN variants are separate experiments.
- NoiseCluster's paired downstream branches share the same **27,622 retained images** and the same epoch-80 state. The retained mask belongs to NoiseCluster's selection step; CIFAR-100 still contains 50,000 training images.
- Keep fixed image ordering, noise instances, class mappings, and label arrays. Nominally matching the noise rate is insufficient for exact replay. OxfordPets historical inputs must be exported in the pinned parquet row order described in the download guide.
- Ground-truth labels are used for evaluation or explicitly identified diagnostics/oracles, not as normal TNDC inputs.
- Historical scheduling scripts are records, not portable launchers. Execute individual restored experiment entry points after checking resources and inputs.

## Lightweight checks performed during packaging

The `--help` interfaces of `aggregate_R12.py`, `aggregate_R14.py`, `aggregate_R42.py`, `build_controlled_manifest.py`, and `build_clothing1m_scalability_manifest.py` were exercised successfully. This verifies CLI loading only. `evaluate_R11_isolation.py` imports PyTorch before argument parsing and was not exercised in the packaging Python environment, which did not have PyTorch installed.

## Known provenance limitations

The retained CLIP run recomputes to 84.352% full-set and 82.162570% NDC accuracy, whereas the final manuscript lists 80.49% and 76.73%. These are preserved as different records; this release does not silently relabel one as the other. The matching final-table run has not yet been identified.

The recovered archive contains the default Qwen2.5-VL-7B runs and CLIP/sensitivity code, but the exact historical Qwen2.5-VL-3B and InternVL2.5-8B runs and the InternVL2.5 adapter have not been located. Later Qwen3/InternVL3.5 exploratory scripts do not fill that gap.

`table_R11.csv` is an older aggregate and contains a stale MLLM-only row; the current label vectors match `table_R11_v2.csv`. The saved current MLLM-only stats record ten representatives per class, while the manuscript describes fifty; the archived `B_MLLM-only_persample_K50.log` also records 1,000 checked samples and 1,000 calls. Its filename does not resolve this discrepancy.
