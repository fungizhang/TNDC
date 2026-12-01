#!/usr/bin/env python3
"""Class-wise CPU-HDBSCAN / GPU-MLLM producer-consumer pipeline."""

from __future__ import annotations

import gc
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


class MemoryCappedMLLMArbiter:
    """MLLM arbiter with an explicit per-process GPU weight-memory ceiling."""

    def __init__(
        self,
        core,
        model_path: str,
        max_new_tokens: int = 16,
        prompt_template: str = "default",
        gpu_max_gib: int = 6,
        num_gpus: int = 1,
        cpu_max_gib: int = 240,
        offload_dir: str | Path = "/tmp/tndc_mllm_offload",
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._core = core
        self.processor = AutoProcessor.from_pretrained(model_path)
        Path(offload_dir).mkdir(parents=True, exist_ok=True)
        max_memory = {"cpu": f"{cpu_max_gib}GiB"}
        if torch.cuda.is_available():
            visible_gpus = torch.cuda.device_count()
            requested_gpus = max(1, int(num_gpus))
            if requested_gpus > visible_gpus:
                raise RuntimeError(
                    f"Requested {requested_gpus} GPUs, but only {visible_gpus} are visible"
                )
            for device_index in range(requested_gpus):
                max_memory[device_index] = f"{gpu_max_gib}GiB"
        print(
            f"[MLLM] Loading {model_path} with max_memory={max_memory}, "
            f"offload_dir={offload_dir}"
        )
        placement = "balanced" if torch.cuda.is_available() and num_gpus > 1 else "auto"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=placement,
            max_memory=max_memory,
            offload_folder=str(offload_dir),
            offload_state_dict=True,
        )
        self.max_new_tokens = max_new_tokens
        self.prompt_template = prompt_template
        print(
            f"[MLLM] Loaded with capped GPU weights. "
            f"prompt_template={prompt_template}, max_new_tokens={max_new_tokens}\n"
        )

    @torch.no_grad()
    def judge(self, image: Image.Image, class_name: str) -> bool:
        t0 = time.time()
        prompt = self._core.build_prompt(class_name, self.prompt_template)
        try:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text], images=[image], padding=True, return_tensors="pt"
            ).to(self.model.device)
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            trimmed = [
                out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            return self._parse_yesno(output_text)
        except Exception as exc:
            print(f"[MLLM ERROR] class={class_name}: {exc}")
            return False
        finally:
            self._core.COUNT.mllm_calls += 1
            self._core.COUNT.mllm_time += time.time() - t0
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _parse_yesno(text: str) -> bool:
        low = text.lower()
        if "true" in low and "false" not in low:
            return True
        if "false" in low and "true" not in low:
            return False
        first = low.split()[0] if low.split() else ""
        if first in ("true", "yes", "1"):
            return True
        if first in ("false", "no", "0"):
            return False
        return False


def release_arbiter(arbiter) -> None:
    """Release an accelerate-dispatched model before full-data reassignment."""

    if arbiter is not None:
        if hasattr(arbiter, "model"):
            del arbiter.model
        if hasattr(arbiter, "processor"):
            del arbiter.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def precompute_hdbscan_class_caches(
    core,
    features: torch.Tensor,
    noise_labels: torch.Tensor,
    class_names: list[str],
    args,
    checkpoint_path: str | Path,
) -> dict:
    """Finish and checkpoint CPU clustering before loading the GPU MLLM."""

    if args.no_clustering:
        raise ValueError("HDBSCAN precomputation requires clustering")
    started = time.time()
    checkpoint_path = Path(checkpoint_path)
    cache_dir = Path(str(checkpoint_path) + ".classes")
    cache_dir.mkdir(parents=True, exist_ok=True)
    noise_np = noise_labels.cpu().numpy()
    feats_np = features.cpu().numpy()
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(noise_np):
        label_to_indices[int(label)].append(index)
    labels = sorted(label_to_indices)
    fingerprint = {
        "version": 1,
        "sample_count": len(noise_np),
        "class_count": len(class_names),
        "seed": args.seed,
        "K": args.K,
        "N": args.N,
        "threshold": args.threshold,
        "min_representative_samples": args.min_representative_samples,
    }
    seconds_by_class: dict[int, float] = {}
    reused = 0

    for noisy_label in tqdm(labels, desc="Stage 1/2: CPU HDBSCAN (GPU not loaded)"):
        cache_path = cache_dir / f"class_{noisy_label}.pth"
        if cache_path.is_file():
            cached = torch.load(cache_path, map_location="cpu")
            if (
                cached.get("fingerprint") != fingerprint
                or int(cached.get("noisy_label", -1)) != noisy_label
            ):
                raise RuntimeError(f"Invalid per-class cluster cache: {cache_path}")
            seconds_by_class[noisy_label] = float(cached["cluster_seconds"])
            reused += 1
            continue

        sample_indices = label_to_indices[noisy_label]
        base_stats = {"total_samples_in_class": len(sample_indices)}
        cluster_groups = None
        cluster_seconds = 0.0
        if len(sample_indices) >= args.K * args.N:
            cluster_started = time.time()
            cluster_labels = core._cluster_one_class(feats_np[sample_indices], args)
            cluster_seconds = time.time() - cluster_started
            counts: dict[int, int] = defaultdict(int)
            for cluster_label in cluster_labels:
                if cluster_label != -1:
                    counts[int(cluster_label)] += 1
            if counts:
                top_cluster_ids = [
                    cluster_id
                    for cluster_id, _ in sorted(
                        counts.items(), key=lambda item: item[1], reverse=True
                    )[: args.K]
                ]
                cluster_groups = []
                for cluster_id in top_cluster_ids:
                    in_class_idx = np.where(cluster_labels == cluster_id)[0]
                    global_idx = [sample_indices[index] for index in in_class_idx]
                    if global_idx:
                        cluster_groups.append(global_idx)
            else:
                base_stats["note"] = "no_valid_clusters_use_all"

        payload = {
            "fingerprint": fingerprint,
            "noisy_label": noisy_label,
            "base_stats": base_stats,
            "cluster_groups": cluster_groups,
            "cluster_seconds": cluster_seconds,
        }
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(payload, temporary_path)
        temporary_path.replace(cache_path)
        seconds_by_class[noisy_label] = cluster_seconds
        print(
            f"[checkpoint] saved HDBSCAN class {noisy_label} "
            f"({len(seconds_by_class)}/{len(labels)})"
        )

    timing = {
        "wall_seconds": time.time() - started,
        "hdbscan_seconds": sum(seconds_by_class.values()),
        "reused_classes": reused,
        "total_classes": len(labels),
    }
    print(
        f"[stage 1 complete] classes={len(labels)}, reused={reused}, "
        f"HDBSCAN={timing['hdbscan_seconds']:.2f}s, "
        f"wall={timing['wall_seconds']:.2f}s; loading MLLM next"
    )
    return timing


def hdbscan_cluster_analysis_pipelined(
    core,
    features: torch.Tensor,
    noise_labels: torch.Tensor,
    clean_labels: torch.Tensor | None,
    class_names: list[str],
    image_paths: list[str],
    arbiter,
    args,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
) -> tuple[dict, dict, dict, dict]:
    """Overlap sequential CPU clustering with single-consumer GPU arbitration.

    This optimized path implements the normal Full-TNDC configuration. Ablation
    flags that remove clustering or MLLM should continue to use the original
    sequential function because there is no two-stage workload to overlap.
    """

    if args.no_clustering or args.no_mllm:
        raise ValueError("Pipelining requires both clustering and MLLM arbitration")

    pipeline_started = time.time()
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    noise_np = noise_labels.cpu().numpy()
    clean_np = clean_labels.cpu().numpy() if clean_labels is not None else None
    feats_np = features.cpu().numpy()
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(noise_np):
        label_to_indices[int(label)].append(index)
    labels = sorted(label_to_indices)

    tasks: queue.Queue = queue.Queue()
    rep_per_class: dict[int, list[int]] = {}
    cluster_stats: dict[int, dict] = {}
    checked_per_class: dict[int, int] = {}
    cluster_seconds_by_class: dict[int, float] = {}
    completed_labels: set[int] = set()
    previous_pipeline_wall_seconds = 0.0
    consumer_errors: list[BaseException] = []
    # The consumer processes queued classes in the same sorted order as the
    # original sequential implementation. Reusing one RNG therefore preserves
    # the exact representative-image sampling sequence while clustering of the
    # next class proceeds concurrently in the producer.
    consumer_rng = np.random.default_rng(args.seed)

    checkpoint_fingerprint = {
        "version": 1,
        "sample_count": len(noise_np),
        "class_count": len(class_names),
        "seed": args.seed,
        "K": args.K,
        "N": args.N,
        "threshold": args.threshold,
        "min_representative_samples": args.min_representative_samples,
    }
    cluster_cache_dir = None
    if checkpoint_path is not None:
        cluster_cache_dir = Path(str(checkpoint_path) + ".classes")
        cluster_cache_dir.mkdir(parents=True, exist_ok=True)

    def load_cluster_cache(noisy_label: int):
        if cluster_cache_dir is None:
            return None
        cache_path = cluster_cache_dir / f"class_{noisy_label}.pth"
        if not cache_path.is_file():
            return None
        cached = torch.load(cache_path, map_location="cpu")
        if (
            cached.get("fingerprint") != checkpoint_fingerprint
            or int(cached.get("noisy_label", -1)) != noisy_label
        ):
            raise RuntimeError(f"Invalid per-class cluster cache: {cache_path}")
        return cached

    def save_cluster_cache(
        noisy_label: int,
        base_stats: dict,
        cluster_groups: list[list[int]] | None,
        cluster_seconds: float,
    ) -> None:
        if cluster_cache_dir is None:
            return
        cache_path = cluster_cache_dir / f"class_{noisy_label}.pth"
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(
            {
                "fingerprint": checkpoint_fingerprint,
                "noisy_label": noisy_label,
                "base_stats": base_stats,
                "cluster_groups": cluster_groups,
                "cluster_seconds": cluster_seconds,
            },
            temporary_path,
        )
        temporary_path.replace(cache_path)

    if checkpoint_path is not None and resume and checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu")
        if saved.get("fingerprint") != checkpoint_fingerprint:
            raise RuntimeError(
                f"Checkpoint configuration mismatch: {checkpoint_path}. "
                "Use a different checkpoint path or disable resume."
            )
        completed_labels = {int(x) for x in saved.get("completed_labels", [])}
        rep_per_class.update({int(k): v for k, v in saved["rep_per_class"].items()})
        cluster_stats.update({int(k): v for k, v in saved["cluster_stats"].items()})
        checked_per_class.update(
            {int(k): int(v) for k, v in saved["checked_per_class"].items()}
        )
        cluster_seconds_by_class.update(
            {int(k): float(v) for k, v in saved["cluster_seconds_by_class"].items()}
        )
        consumer_rng.bit_generator.state = saved["consumer_rng_state"]
        core.COUNT.mllm_calls = int(saved.get("mllm_calls", 0))
        core.COUNT.mllm_time = float(saved.get("mllm_seconds", 0.0))
        previous_pipeline_wall_seconds = float(
            saved.get("pipeline_wall_seconds", 0.0)
        )
        print(
            f"[checkpoint] resumed {len(completed_labels)}/{len(labels)} classes "
            f"from {checkpoint_path}"
        )

    def save_checkpoint() -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        completed = sorted(completed_labels)
        payload = {
            "fingerprint": checkpoint_fingerprint,
            "completed_labels": completed,
            "rep_per_class": {k: rep_per_class[k] for k in completed},
            "cluster_stats": {k: cluster_stats[k] for k in completed},
            "checked_per_class": {k: checked_per_class[k] for k in completed},
            "cluster_seconds_by_class": {
                k: cluster_seconds_by_class.get(k, 0.0) for k in completed
            },
            "consumer_rng_state": consumer_rng.bit_generator.state,
            "mllm_calls": core.COUNT.mllm_calls,
            "mllm_seconds": core.COUNT.mllm_time,
            "pipeline_wall_seconds": (
                previous_pipeline_wall_seconds + time.time() - pipeline_started
            ),
        }
        temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save(payload, temporary_path)
        temporary_path.replace(checkpoint_path)
        print(
            f"[checkpoint] saved class {completed[-1]} "
            f"({len(completed)}/{len(labels)}) -> {checkpoint_path}"
        )

    def consume() -> None:
        try:
            while True:
                task = tasks.get()
                if task is None:
                    tasks.task_done()
                    break
                noisy_label, sample_indices, cluster_groups = task
                qualified_all: list[int] = []
                checked = 0
                n_qualified_clusters = 0
                if cluster_groups is None:
                    qualified_all = list(sample_indices)
                else:
                    for global_idx in cluster_groups:
                        ratio = core.is_representative_by_mllm(
                            arbiter,
                            global_idx,
                            noisy_label,
                            clean_np,
                            image_paths,
                            class_names,
                            n_sample=args.N,
                            threshold=args.threshold,
                            rng=consumer_rng,
                        )
                        checked += min(args.N, len(global_idx))
                        if ratio >= args.threshold:
                            qualified_all.extend(global_idx)
                            n_qualified_clusters += 1
                    if not qualified_all:
                        qualified_all = list(sample_indices)
                if len(qualified_all) > args.min_representative_samples:
                    qualified_all = consumer_rng.choice(
                        qualified_all,
                        size=args.min_representative_samples,
                        replace=False,
                    ).tolist()
                rep_per_class[noisy_label] = qualified_all
                checked_per_class[noisy_label] = checked
                cluster_stats[noisy_label].update({
                    "found_representative": bool(qualified_all),
                    "total_checked_samples": checked,
                    "total_qualified_samples": len(qualified_all),
                    "num_qualified_clusters": n_qualified_clusters,
                })
                completed_labels.add(noisy_label)
                save_checkpoint()
                tasks.task_done()
        except BaseException as exc:  # propagate worker failures to caller
            consumer_errors.append(exc)

    consumer = threading.Thread(target=consume, name="tndc-mllm-consumer")
    consumer.start()

    for noisy_label in tqdm(labels, desc="CPU clustering / GPU arbitration pipeline"):
        if noisy_label in completed_labels:
            continue
        sample_indices = label_to_indices[noisy_label]
        cached = load_cluster_cache(noisy_label)
        if cached is not None:
            cluster_stats[noisy_label] = dict(cached["base_stats"])
            cluster_seconds_by_class[noisy_label] = float(
                cached["cluster_seconds"]
            )
            tasks.put((noisy_label, sample_indices, cached["cluster_groups"]))
            print(f"[checkpoint] reused HDBSCAN cache for class {noisy_label}")
            continue
        cluster_stats[noisy_label] = {
            "total_samples_in_class": len(sample_indices),
        }
        if len(sample_indices) < args.K * args.N:
            cluster_seconds_by_class[noisy_label] = 0.0
            save_cluster_cache(
                noisy_label,
                dict(cluster_stats[noisy_label]),
                None,
                0.0,
            )
            tasks.put((noisy_label, sample_indices, None))
            continue
        cluster_started = time.time()
        class_features = feats_np[sample_indices]
        cluster_labels = core._cluster_one_class(class_features, args)
        cluster_seconds_by_class[noisy_label] = time.time() - cluster_started
        counts: dict[int, int] = defaultdict(int)
        for cluster_label in cluster_labels:
            if cluster_label != -1:
                counts[int(cluster_label)] += 1
        if not counts:
            cluster_stats[noisy_label]["note"] = "no_valid_clusters_use_all"
            save_cluster_cache(
                noisy_label,
                dict(cluster_stats[noisy_label]),
                None,
                cluster_seconds_by_class[noisy_label],
            )
            tasks.put((noisy_label, sample_indices, None))
            continue
        top_cluster_ids = [
            cluster_id
            for cluster_id, _ in sorted(
                counts.items(), key=lambda item: item[1], reverse=True
            )[: args.K]
        ]
        cluster_groups = []
        for cluster_id in top_cluster_ids:
            in_class_idx = np.where(cluster_labels == cluster_id)[0]
            global_idx = [sample_indices[index] for index in in_class_idx]
            if global_idx:
                cluster_groups.append(global_idx)
        save_cluster_cache(
            noisy_label,
            dict(cluster_stats[noisy_label]),
            cluster_groups,
            cluster_seconds_by_class[noisy_label],
        )
        tasks.put((noisy_label, sample_indices, cluster_groups))

    tasks.put(None)
    tasks.join()
    consumer.join()
    if consumer_errors:
        raise RuntimeError("MLLM pipeline consumer failed") from consumer_errors[0]

    pure_cluster_seconds = sum(cluster_seconds_by_class.values())
    core.COUNT.cluster_time = pure_cluster_seconds
    total_pipeline_wall_seconds = (
        previous_pipeline_wall_seconds + time.time() - pipeline_started
    )
    timing = {
        "pipeline_wall_seconds": total_pipeline_wall_seconds,
        "pure_hdbscan_seconds": pure_cluster_seconds,
        "mllm_seconds": core.COUNT.mllm_time,
        "overlap_seconds": (
            pure_cluster_seconds
            + core.COUNT.mllm_time
            - total_pipeline_wall_seconds
        ),
    }
    print(
        f"[pipeline] pure_hdbscan={timing['pure_hdbscan_seconds']:.2f}s, "
        f"mllm={timing['mllm_seconds']:.2f}s, "
        f"wall={timing['pipeline_wall_seconds']:.2f}s, "
        f"overlap={timing['overlap_seconds']:.2f}s"
    )
    return cluster_stats, checked_per_class, rep_per_class, timing
