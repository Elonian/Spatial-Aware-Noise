#!/usr/bin/env python3
"""
Spatial Evaluation using Qwen2.5-VL via vLLM  (fast batch inference)

Drop-in replacement for qwenvl_inference.py.  Instead of sequentially
calling the HuggingFace transformers `model.generate()` for every
image × relation, this script

  1.  Collects ALL Step-1 queries (one per un-evaluated image) and
      fires a single `llm.generate()` call  →  massive batching.
  2.  Uses the Step-1 responses to build Step-2 (yes/no) prompts for
      every (image, relation) pair, then fires ONE more batch call.

This gives roughly O(num_images) vLLM calls per prompt-id instead of
O(num_images × num_relations) sequential HF generate calls.

Output CSV columns are identical to the original script:
  image_path, prompt_id, seed, prompt, relation_idx, subject, relation,
  object, query1_response, query2_response, vlm_answer, binary_score

Usage (same CLI as original, plus vLLM knobs):

    python evaluation/qwenvl_inference_vllm.py \
        --images_dir  outputs/spatial_seed_generation/SDXL_spatial_seeds/images \
        --prompts_csv data/spatial/spatial_prompts_train.csv \
        --output_csv  outputs/.../eval_shard_00.csv \
        --prompt_start 1  --prompt_end 51 \
        --cache_dir cache_weights \
        --max_num_seqs 32 \
        --gpu_memory_utilization 0.90
"""

import os
import re
import csv
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
from dataclasses import dataclass
from tqdm import tqdm

from PIL import Image

# ──────────────────────────────────────────────────────────────────────────── #
# Configuration
# ──────────────────────────────────────────────────────────────────────────── #

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
CACHE_DIR = "/mntdatalora/src/Spatial-Aware-Noise/cache_weights"

SPATIAL_RELATIONS = [
    "above", "below", "under", "on top of",
    "on the left of", "on the right of",
    "to the left of", "to the right of",
    "in front of", "behind", "next to", "beside",
]

RELATION_NORMALIZE = {
    "above": "above",
    "on top of": "on top of",
    "below": "below",
    "under": "under",
    "on the left of": "to the left of",
    "to the left of": "to the left of",
    "on the right of": "to the right of",
    "to the right of": "to the right of",
    "in front of": "in front of",
    "behind": "behind",
    "next to": "next to",
    "beside": "beside",
}

QUERY_1_TEMPLATE = (
    "Describe the positions of the objects in the image in one sentence."
)
QUERY_2_TEMPLATE = (
    "Answer with yes or no: Is there a {subject} positioned {relation}"
    " a {obj} in the image?"
)


# ──────────────────────────────────────────────────────────────────────────── #
# Data Structures
# ──────────────────────────────────────────────────────────────────────────── #

@dataclass
class SpatialRelation:
    subject: str
    relation: str
    obj: str

    def to_query(self) -> str:
        norm_rel = RELATION_NORMALIZE.get(self.relation, self.relation)
        return QUERY_2_TEMPLATE.format(
            subject=self.subject.lower(),
            relation=norm_rel,
            obj=self.obj.lower(),
        )


# ──────────────────────────────────────────────────────────────────────────── #
# Parsing helpers  (identical to original)
# ──────────────────────────────────────────────────────────────────────────── #

def parse_spatial_relations(prompt: str) -> List[SpatialRelation]:
    sorted_rels = sorted(SPATIAL_RELATIONS, key=len, reverse=True)
    rel_pattern = "|".join(re.escape(r) for r in sorted_rels)
    pattern = (
        rf"(?:a|an)\s+(\w+(?:\s+\w+)?)\s+({rel_pattern})"
        rf"\s+(?:a|an)\s+(\w+(?:\s+\w+)?)"
    )
    relations: List[SpatialRelation] = []
    for m in re.finditer(pattern, prompt, re.IGNORECASE):
        subj = m.group(1).strip()
        rel = m.group(2).strip().lower()
        obj_ = re.split(r"[,\.]", m.group(3).strip())[0].strip()
        relations.append(SpatialRelation(subject=subj, relation=rel, obj=obj_))
    return relations


def parse_filename(filename: str) -> Tuple[str, int, int]:
    name = Path(filename).stem
    parts = name.rsplit("_", 2)
    if len(parts) >= 3:
        try:
            return parts[0].replace("_", " "), int(parts[-2]), int(parts[-1])
        except ValueError:
            pass
    return name.replace("_", " "), 0, 0


def is_yes_answer(answer: str) -> bool:
    lo = answer.lower().strip()
    if lo.startswith("yes"):
        return True
    if lo.startswith("no"):
        return False
    return lo.count("yes") > lo.count("no")


# ──────────────────────────────────────────────────────────────────────────── #
# vLLM prompt builders  (Qwen 2.5-VL ChatML format)
# ──────────────────────────────────────────────────────────────────────────── #

_SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
_IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def _step1_prompt(question: str) -> str:
    """Single-turn:  image + generic question."""
    return (
        f"{_SYS}"
        f"<|im_start|>user\n{_IMG}{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _step2_prompt(q1: str, a1: str, q2: str) -> str:
    """Multi-turn:  image + Q1/A1 history + follow-up Q2."""
    return (
        f"{_SYS}"
        f"<|im_start|>user\n{_IMG}{q1}<|im_end|>\n"
        f"<|im_start|>assistant\n{a1}<|im_end|>\n"
        f"<|im_start|>user\n{q2}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ──────────────────────────────────────────────────────────────────────────── #
# CSV / image helpers
# ──────────────────────────────────────────────────────────────────────────── #

CSV_FIELDNAMES = [
    "image_path", "prompt_id", "seed", "prompt",
    "relation_idx", "subject", "relation", "object",
    "query1_response", "query2_response", "vlm_answer", "binary_score",
]


def load_prompts_csv(csv_path: str) -> Dict[int, str]:
    prompts: Dict[int, str] = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = int(row.get("prompt_id", row.get("id", 0)))
            prompts[pid] = row.get("prompt", row.get("text", ""))
    return prompts


def build_image_index(images_dir: str) -> Dict[int, List[str]]:
    """Pre-index all images by prompt_id.  MUCH faster than globbing per prompt
    when the directory has hundreds of thousands of files."""
    from collections import defaultdict
    index: Dict[int, List[str]] = defaultdict(list)
    
    images_path = Path(images_dir)
    print(f"Building image index from: {images_dir}")
    
    # Use os.scandir for speed (faster than iterdir/glob on large dirs)
    count = 0
    for entry in os.scandir(images_dir):
        if entry.is_file() and entry.name.endswith(".png"):
            _, pid, _ = parse_filename(entry.name)
            if pid > 0:
                index[pid].append(str(images_path / entry.name))
                count += 1
    
    # Sort each list for deterministic order
    for pid in index:
        index[pid].sort()
    
    print(f"Indexed {count} images across {len(index)} prompt_ids")
    return dict(index)


def find_images_for_prompt(images_dir: str, prompt_id: int) -> List[str]:
    """DEPRECATED: Use build_image_index() + dict lookup instead."""
    found: List[str] = []
    for p in Path(images_dir).glob(f"*_{prompt_id}_*.png"):
        _, pid, _ = parse_filename(p.name)
        if pid == prompt_id:
            found.append(str(p))
    return sorted(found)


def load_existing_results(*csv_paths: str) -> set:
    """Load already-evaluated (image_path, relation_idx) pairs from one or
    more CSV files.  Duplicate-safe – any pair present in *any* file is
    considered done.
    
    Handles CSVs with or without header rows."""
    done: set = set()
    for csv_path in csv_paths:
        if not csv_path or not os.path.exists(csv_path):
            continue
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
            if first_row is None:
                continue
            # Check if first row is a header (contains 'image_path')
            if 'image_path' in first_row:
                # Has header - use DictReader from beginning
                f.seek(0)
                for row in csv.DictReader(f):
                    done.add((row["image_path"], row.get("relation_idx", "0")))
            else:
                # No header - columns are: 0=image_path, 4=relation_idx
                done.add((first_row[0], first_row[4] if len(first_row) > 4 else "0"))
                for row in reader:
                    if row:
                        done.add((row[0], row[4] if len(row) > 4 else "0"))
    return done


# ──────────────────────────────────────────────────────────────────────────── #
# Main evaluation loop
# ──────────────────────────────────────────────────────────────────────────── #

def run_evaluation(
    model_name: str,
    cache_dir: str,
    images_dir: str,
    prompts_csv: str,
    output_csv: str,
    prompt_start: int | None = None,
    prompt_end: int | None = None,
    prompt_ids: List[int] | None = None,
    resume: bool = True,
    existing_csv: str | None = None,
    max_num_seqs: int = 32,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    tensor_parallel_size: int = 1,
    dtype: str = "float16",
):
    # ── lazy-import vLLM so CLI --help works without a GPU ──────────────── #
    from vllm import LLM, SamplingParams

    # ── load prompt metadata ────────────────────────────────────────────── #
    print(f"Loading prompts from: {prompts_csv}")
    all_prompts = load_prompts_csv(prompts_csv)
    print(f"Total prompts in CSV: {len(all_prompts)}")

    if prompt_ids:
        prompts = {k: v for k, v in all_prompts.items() if k in prompt_ids}
    elif prompt_start is not None or prompt_end is not None:
        lo = prompt_start or 1
        hi = prompt_end or (max(all_prompts) + 1)
        prompts = {k: v for k, v in all_prompts.items() if lo <= k < hi}
    else:
        prompts = all_prompts

    print(f"Evaluating {len(prompts)} prompts "
          f"(range [{prompt_start or 1}, {prompt_end or '...'}))")

    # ── resume support ──────────────────────────────────────────────────── #
    #  Merge already-evaluated pairs from:
    #    1. the output CSV itself (if resuming)
    #    2. an externally-supplied "existing" CSV (e.g. merged results from
    #       prior runs / other shards)
    csv_sources: List[str] = []
    if resume:
        csv_sources.append(output_csv)
    if existing_csv:
        csv_sources.append(existing_csv)

    existing: set = load_existing_results(*csv_sources)
    if existing:
        print(f"Skipping {len(existing)} already-evaluated (image, relation) pairs "
              f"(sources: {[s for s in csv_sources if s and os.path.exists(s)]})")

    # ── pre-index images (MUCH faster than globbing per prompt) ─────────── #
    image_index = build_image_index(images_dir)

    # ── init vLLM engine ────────────────────────────────────────────────── #
    abs_cache = os.path.abspath(cache_dir)
    os.makedirs(abs_cache, exist_ok=True)
    os.environ["HF_HOME"] = abs_cache          # for weight download fallback

    print(f"Initializing vLLM with {model_name}  "
          f"(max_num_seqs={max_num_seqs}, max_model_len={max_model_len}, "
          f"tp={tensor_parallel_size}, dtype={dtype})")

    llm = LLM(
        model=model_name,
        download_dir=abs_cache,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        dtype=dtype,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        mm_processor_kwargs={
            "min_pixels": 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "fps": 1,
        },
        limit_mm_per_prompt={"image": 1},
    )

    step1_params = SamplingParams(temperature=0.0, max_tokens=150)
    step2_params = SamplingParams(temperature=0.0, max_tokens=50)

    # ── prepare output CSV ──────────────────────────────────────────────── #
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    write_header = not os.path.exists(output_csv) or not resume

    with open(output_csv, "a" if resume else "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()

        # ── iterate over prompt IDs ─────────────────────────────────────── #
        for prompt_id in tqdm(sorted(prompts), desc="Evaluating prompts"):
            prompt_text = prompts[prompt_id]

            relations = parse_spatial_relations(prompt_text)
            if not relations:
                tqdm.write(
                    f"[skip] prompt {prompt_id}: no spatial relation parsed "
                    f"({prompt_text!r})"
                )
                continue

            all_imgs = image_index.get(prompt_id, [])
            if not all_imgs:
                tqdm.write(f"[skip] prompt {prompt_id}: no images found")
                continue

            # ── filter out fully evaluated images ───────────────────────── #
            to_eval: List[str] = []
            for ip in all_imgs:
                if any(
                    (ip, str(ri)) not in existing for ri in range(len(relations))
                ):
                    to_eval.append(ip)

            if not to_eval:
                continue

            # ── load PIL images ─────────────────────────────────────────── #
            pil_imgs: Dict[str, Image.Image] = {}
            for ip in to_eval:
                try:
                    pil_imgs[ip] = Image.open(ip).convert("RGB")
                except Exception as exc:
                    tqdm.write(f"[err] loading {ip}: {exc}")

            to_eval = [ip for ip in to_eval if ip in pil_imgs]
            if not to_eval:
                continue

            # ────────────────────────────────────────────────────────────── #
            # STEP 1 – batch: one "describe positions" query per image
            # ────────────────────────────────────────────────────────────── #
            s1_prompt = _step1_prompt(QUERY_1_TEMPLATE)
            s1_inputs = [
                {
                    "prompt": s1_prompt,
                    "multi_modal_data": {"image": pil_imgs[ip]},
                }
                for ip in to_eval
            ]

            s1_outputs = llm.generate(s1_inputs, sampling_params=step1_params)
            s1_resp: Dict[str, str] = {}
            for ip, out in zip(to_eval, s1_outputs):
                s1_resp[ip] = out.outputs[0].text.strip()

            # ────────────────────────────────────────────────────────────── #
            # STEP 2 – batch: one yes/no query per (image, relation)
            # ────────────────────────────────────────────────────────────── #
            s2_inputs = []
            s2_meta: List[Tuple[str, int]] = []      # (image_path, rel_idx)

            for ip in to_eval:
                a1 = s1_resp[ip]
                for ri, rel in enumerate(relations):
                    if (ip, str(ri)) in existing:
                        continue
                    s2_inputs.append(
                        {
                            "prompt": _step2_prompt(
                                QUERY_1_TEMPLATE, a1, rel.to_query()
                            ),
                            "multi_modal_data": {"image": pil_imgs[ip]},
                        }
                    )
                    s2_meta.append((ip, ri))

            if not s2_inputs:
                # All relation pairs were already done
                for ip in pil_imgs:
                    pil_imgs[ip].close()
                continue

            s2_outputs = llm.generate(s2_inputs, sampling_params=step2_params)

            # ── write results ───────────────────────────────────────────── #
            for (ip, ri), out in zip(s2_meta, s2_outputs):
                resp2 = out.outputs[0].text.strip()
                correct = is_yes_answer(resp2)
                _, _, seed = parse_filename(ip)
                rel = relations[ri]

                writer.writerow(
                    {
                        "image_path": ip,
                        "prompt_id": prompt_id,
                        "seed": seed,
                        "prompt": prompt_text,
                        "relation_idx": ri,
                        "subject": rel.subject,
                        "relation": rel.relation,
                        "object": rel.obj,
                        "query1_response": s1_resp[ip],
                        "query2_response": resp2,
                        "vlm_answer": "yes" if correct else "no",
                        "binary_score": 1 if correct else 0,
                    }
                )
            fout.flush()

            # free PIL memory for this prompt-id batch
            for ip in pil_imgs:
                pil_imgs[ip].close()

    print(f"\nResults saved to: {output_csv}")


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def main():
    p = argparse.ArgumentParser(
        description=(
            "Evaluate spatial relations in generated images using "
            "Qwen2.5-VL via vLLM (fast batch inference)"
        ),
    )

    # ── I/O (same as original) ──────────────────────────────────────────── #
    p.add_argument("--images_dir",  type=str, required=True)
    p.add_argument("--prompts_csv", type=str, required=True)
    p.add_argument("--output_csv",  type=str, required=True)
    p.add_argument("--prompt_start", type=int, default=None)
    p.add_argument("--prompt_end",   type=int, default=None)
    p.add_argument("--prompt_ids", type=str, default=None,
                   help="Comma-separated list of prompt IDs to evaluate")
    p.add_argument("--prompt_ids_file", type=str, default=None,
                   help="JSON file with explicit list of prompt IDs")
    p.add_argument("--model_name", type=str, default=MODEL_NAME)
    p.add_argument("--cache_dir",  type=str, default=CACHE_DIR)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--existing_csv", type=str, default=None,
                   help="Path to a merged CSV of already-evaluated results. "
                        "Any (image_path, relation_idx) found here will be "
                        "skipped.")

    # ── vLLM knobs ──────────────────────────────────────────────────────── #
    p.add_argument("--max_num_seqs", type=int, default=32,
                   help="Max concurrent sequences in vLLM scheduler "
                        "(higher = more throughput, more VRAM)")
    p.add_argument("--max_model_len", type=int, default=4096,
                   help="Max context length for vLLM engine")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90,
                   help="Fraction of GPU memory for vLLM KV-cache")
    p.add_argument("--tensor_parallel_size", type=int, default=1,
                   help="Number of GPUs for tensor parallelism")
    p.add_argument("--dtype", type=str, default="float16",
                   choices=["float16", "bfloat16", "auto"],
                   help="Model dtype")

    args = p.parse_args()

    prompt_ids = None
    if args.prompt_ids:
        # Comma-separated list: "1,2,3,4,5"
        prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",")]
    elif args.prompt_ids_file:
        with open(args.prompt_ids_file) as f:
            prompt_ids = json.load(f)

    run_evaluation(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        images_dir=args.images_dir,
        prompts_csv=args.prompts_csv,
        output_csv=args.output_csv,
        prompt_start=args.prompt_start,
        prompt_end=args.prompt_end,
        prompt_ids=prompt_ids,
        resume=not args.no_resume,
        existing_csv=args.existing_csv,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
