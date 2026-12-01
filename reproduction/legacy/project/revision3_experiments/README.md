# TNDC third-round controlled experiments

This directory isolates the new revision experiments from the original TNDC
implementation.

## 1. Natural Clothing1M NDC audit

Run `analyze_clothing1m_natural_ndc.py` on the overlapping clean/noisy labels,
restricted to the official clean-train key list.

## 2. Controlled real-image benchmarks

1. `build_controlled_manifest.py` creates a clean manifest from Clothing1M
   clean-train or the first 50 WebVision clean-validation classes.
2. `extract_controlled_features.py` extracts deterministic DINOv2 features.
3. `generate_paired_idn.py` creates equal-rate Non-NDC and NDC IDN variants.
   Noise generation uses resized 32x32 RGB pixels, not DINOv2 features.
4. `run_tndc_controlled.py` calls the existing TNDC implementation without
   modifying its clustering, arbitration, prototype, or correction logic.

Recommended 40% NDC pairs:

- Clothing1M: `2:4,4:2` (knitwear/sweater), matching the natural audit.
- WebVision-50: `0:1,1:0,7:8,8:7` (tench/goldfish and cock/hen).

Every generated stats file records the exact transition counts and asserts
that the Non-NDC variant contains zero strict NDCs, the NDC variant contains at
least one strict NDC, and both variants contain exactly the same number of
corrupted labels.

## 3. Clothing1M scalability

1. `build_clothing1m_scalability_manifest.py` creates a deterministic,
   class-interleaved ordering of all noisy training images. Prefixes at 64K,
   128K, 256K and 512K are therefore nested and approximately balanced; the
   final prefix contains the full corpus.
2. Run `extract_controlled_features.py` once on the full manifest with
   `--timing-checkpoints 64000,128000,256000,512000,1000000`.
3. `run_scalability_stages.sh` runs the unchanged TNDC core at every scale and
   records feature-extraction, clustering, MLLM, reassignment and total times.

`run_scalability_after_extraction.sh EXTRACT_PID` can safely connect a
background extraction job to the scale sweep. Once scale points are available,
`summarize_scalability.py` collects them into a paper-ready CSV and JSON table.

## 4. Class-wise CPU/GPU pipeline

`tndc_pipelined.py` overlaps CPU HDBSCAN for the next observed class with GPU
semantic arbitration for the previous class. The consumer preserves sorted
class order and the original single-RNG sequence. Validate any implementation
change without a GPU using `test_tndc_pipeline_equivalence.py` before running
`run_tndc_controlled_pipelined.py` or
`run_clothing1m_scalability_pipelined.py`.

The pipelined runners support explicit GPU weight-memory ceilings through
`--mllm-gpu-max-gib`. This ceiling does not make CPU offload free: under a
12 GB total-device limit, Qwen2.5-VL-7B arbitration can become the dominant
stage even though clustering and arbitration overlap correctly.

`run_clothing1m_scalability_pipelined.py` additionally accepts
`--checkpoint-path`.  It atomically saves representatives, clustering/MLLM
statistics, timing counters, completed class IDs, and the NumPy sampling state
after every class.  Re-running the same command automatically resumes and
skips completed classes; `--no-resume` deliberately starts over.
