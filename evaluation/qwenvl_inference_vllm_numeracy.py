#!/usr/bin/env python3
"""
Numeracy Evaluation using Qwen2.5-VL via vLLM  (fast batch inference)

Implements the paper's numeracy evaluation protocol exactly:
  - Single-step query: "Answer in one sentence: How many {objects} are
    in this image?"
  - Parse the VLM response to extract the predicted count
  - Compare predicted vs. expected count
  - Metrics: Accuracy (exact match) + MAE (mean absolute error)

Uses the same vLLM batching strategy as qwenvl_inference_vllm.py:
  1. Collect ALL queries for un-evaluated images
  2. Fire a single `llm.generate()` batch call

Output CSV columns:
  image_path, prompt_id, seed, prompt, expected_count, object_plural,
  query_response, predicted_count, is_correct, absolute_error

Usage:
    python evaluation/qwenvl_inference_vllm_numeracy.py \\
        --images_dir  outputs/numeracy_seed_generation/SDXL_numeracy_seeds/images \\
        --prompts_csv data/numeracy/numeracy_prompts_train.csv \\
        --output_csv  outputs/.../eval_numeracy_shard_00.csv \\
        --prompt_start 1  --prompt_end 21 \\
        --cache_dir cache_weights \\
        --max_num_seqs 32 \\
        --gpu_memory_utilization 0.90
"""

import os
import re
import csv
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm

from PIL import Image

# ──────────────────────────────────────────────────────────────────────────── #
# Configuration
# ──────────────────────────────────────────────────────────────────────────── #

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
CACHE_DIR  = "/mntdatalora/src/Spatial-Aware-Noise/cache_weights"

# Query template — exactly as in the paper (Appendix A.3.1 & A.3.2)
QUERY_TEMPLATE = "Answer in one sentence: How many {objects} are in this image?"

# Word-to-number mapping (paper handles 0-19, >19 → "numerous"/capped at 19)
WORD_TO_NUMBER = {
    "zero": 0,  "no": 0,    "none": 0,
    "one": 1,   "a single": 1, "single": 1,
    "two": 2,   "three": 3, "four": 4,   "five": 5,
    "six": 6,   "seven": 7, "eight": 8,  "nine": 9,
    "ten": 10,  "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}

NUMBER_TO_WORD = {v: k for k, v in WORD_TO_NUMBER.items() if k not in ("no", "none", "a single", "single")}

# Cap for MAE computation (paper: quantities >19 capped at 19)
MAX_COUNT_CAP = 19


# ──────────────────────────────────────────────────────────────────────────── #
# Filename parsing  (same convention as spatial: {text}_{promptid}_{seed}.png)
# ──────────────────────────────────────────────────────────────────────────── #

def parse_filename(filename: str) -> Tuple[str, int, int]:
    """Extract (prompt_text, prompt_id, seed) from filename."""
    name = Path(filename).stem
    parts = name.rsplit("_", 2)
    if len(parts) >= 3:
        try:
            return parts[0].replace("_", " "), int(parts[-2]), int(parts[-1])
        except ValueError:
            pass
    return name.replace("_", " "), 0, 0


# ──────────────────────────────────────────────────────────────────────────── #
# Count extraction from VLM response  (follows paper Appendix A.3.1 + A.3.2)
# ──────────────────────────────────────────────────────────────────────────── #

def extract_count_from_response(response: str) -> Optional[int]:
    """
    Extract the predicted object count from a VLM response.

    Implements the paper's parsing logic:
      - Check for "no" / "zero" → 0
      - Check for "numerous" / "many" / "variety" → cap at MAX_COUNT_CAP
      - Match number words ("two", "three", …) or digits
      - Quantities > MAX_COUNT_CAP → capped at MAX_COUNT_CAP

    Returns None only if absolutely no number can be extracted.
    """
    if not response:
        return None

    # Work with the first sentence (most informative, per paper)
    first_sent = response.split(".")[0].lower().strip()

    # ── zero / none ─────────────────────────────────────────────────────── #
    if any(kw in first_sent for kw in (" no ", " zero ", "there are no", "there is no",
                                        "there aren't any", "there isn't any",
                                        "does not contain", "do not see any")):
        return 0

    # ── numerous / uncountable ──────────────────────────────────────────── #
    numerous_kws = (
        "numerous", "many", "several", "variety of", "large pile of",
        "multitude of", "are multiple", "collection", "a lot of",
        "too many", "bunch of", "groups of", "dozens",
    )
    if any(kw in first_sent for kw in numerous_kws):
        return MAX_COUNT_CAP

    # ── try to find an explicit digit first (most reliable) ─────────────── #
    #    Patterns ordered by specificity, matching the paper's final_evaluation.py
    digit_patterns = [
        r"there (?:are|is) (\d+)",
        r"(\d+)\s+\w+\s+(?:in|on|within|across|shown)",
        r"the image (?:shows|contains|features|depicts|has) (\d+)",
        r"i (?:can )?see (\d+)",
        r"(\d+)",   # fallback: any digit
    ]
    for pat in digit_patterns:
        m = re.search(pat, first_sent)
        if m:
            val = int(m.group(1))
            return min(val, MAX_COUNT_CAP)

    # ── try number words ────────────────────────────────────────────────── #
    #    Sort by length descending so "seventeen" is matched before "seven"
    for word in sorted(WORD_TO_NUMBER, key=len, reverse=True):
        if word in first_sent:
            return min(WORD_TO_NUMBER[word], MAX_COUNT_CAP)

    # ── could not parse ─────────────────────────────────────────────────── #
    return None


# ──────────────────────────────────────────────────────────────────────────── #
# vLLM prompt builder  (Qwen 2.5-VL ChatML format, single-turn)
# ──────────────────────────────────────────────────────────────────────────── #

_SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
_IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def _make_prompt(question: str) -> str:
    """Single-turn:  image + question."""
    return (
        f"{_SYS}"
        f"<|im_start|>user\n{_IMG}{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ──────────────────────────────────────────────────────────────────────────── #
# CSV / image helpers
# ──────────────────────────────────────────────────────────────────────────── #

CSV_FIELDNAMES = [
    "image_path", "prompt_id", "seed", "prompt",
    "expected_count", "object_plural",
    "query_response", "predicted_count", "is_correct", "absolute_error",
]


def load_prompts_csv(csv_path: str) -> Dict[int, dict]:
    """Load numeracy prompt CSV.  Returns {prompt_id: row_dict}."""
    prompts: Dict[int, dict] = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = int(row["prompt_id"])
            prompts[pid] = {
                "prompt":           row["prompt"],
                "count":            int(row["count"]),
                "object_singular":  row["object_singular"],
                "object_plural":    row["object_plural"],
                "background":       row.get("background", ""),
            }
    return prompts


def build_image_index(images_dir: str) -> Dict[int, List[str]]:
    """Pre-index all images by prompt_id.  Fast scan with os.scandir."""
    from collections import defaultdict
    index: Dict[int, List[str]] = defaultdict(list)

    images_path = Path(images_dir)
    print(f"Building image index from: {images_dir}")

    count = 0
    for entry in os.scandir(images_dir):
        if entry.is_file() and entry.name.endswith(".png"):
            _, pid, _ = parse_filename(entry.name)
            if pid > 0:
                index[pid].append(str(images_path / entry.name))
                count += 1

    for pid in index:
        index[pid].sort()

    print(f"Indexed {count} images across {len(index)} prompt_ids")
    return dict(index)


def load_existing_results(*csv_paths: str) -> set:
    """Load already-evaluated image_path values from CSV(s) for resume."""
    done: set = set()
    for csv_path in csv_paths:
        if not csv_path or not os.path.exists(csv_path):
            continue
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
            if first_row is None:
                continue
            if "image_path" in first_row:
                f.seek(0)
                for row in csv.DictReader(f):
                    done.add(row["image_path"])
            else:
                done.add(first_row[0])
                for row in reader:
                    if row:
                        done.add(row[0])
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
    # ── lazy-import vLLM ────────────────────────────────────────────────── #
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
    csv_sources: List[str] = []
    if resume:
        csv_sources.append(output_csv)
    if existing_csv:
        csv_sources.append(existing_csv)

    existing: set = load_existing_results(*csv_sources)
    if existing:
        print(f"Skipping {len(existing)} already-evaluated images "
              f"(sources: {[s for s in csv_sources if s and os.path.exists(s)]})")

    # ── pre-index images ────────────────────────────────────────────────── #
    image_index = build_image_index(images_dir)

    # ── init vLLM engine ────────────────────────────────────────────────── #
    abs_cache = os.path.abspath(cache_dir)
    os.makedirs(abs_cache, exist_ok=True)
    os.environ["HF_HOME"] = abs_cache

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

    sampling_params = SamplingParams(temperature=0.0, max_tokens=150)

    # ── prepare output CSV ──────────────────────────────────────────────── #
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    write_header = not os.path.exists(output_csv) or not resume

    with open(output_csv, "a" if resume else "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()

        # ── iterate over prompt IDs ─────────────────────────────────────── #
        for prompt_id in tqdm(sorted(prompts), desc="Evaluating prompts"):
            meta = prompts[prompt_id]
            prompt_text   = meta["prompt"]
            expected_count = meta["count"]
            object_plural  = meta["object_plural"]

            all_imgs = image_index.get(prompt_id, [])
            if not all_imgs:
                tqdm.write(f"[skip] prompt {prompt_id}: no images found")
                continue

            # ── filter out already-evaluated images ─────────────────────── #
            to_eval = [ip for ip in all_imgs if ip not in existing]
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
            # Batch query:  "How many {objects} are in this image?"
            #   — exactly as paper Appendix A.3.1 / A.3.2
            # ────────────────────────────────────────────────────────────── #
            question = QUERY_TEMPLATE.format(objects=object_plural)
            prompt_str = _make_prompt(question)

            batch_inputs = [
                {
                    "prompt": prompt_str,
                    "multi_modal_data": {"image": pil_imgs[ip]},
                }
                for ip in to_eval
            ]

            outputs = llm.generate(batch_inputs, sampling_params=sampling_params)

            # ── parse responses & write results ─────────────────────────── #
            for ip, out in zip(to_eval, outputs):
                resp = out.outputs[0].text.strip()
                predicted = extract_count_from_response(resp)

                is_correct = (predicted == expected_count) if predicted is not None else False

                if predicted is not None:
                    abs_err = abs(predicted - expected_count)
                else:
                    # If parsing failed, treat as worst case (paper caps at 19)
                    abs_err = abs(MAX_COUNT_CAP - expected_count)

                _, _, seed = parse_filename(ip)

                writer.writerow({
                    "image_path":      ip,
                    "prompt_id":       prompt_id,
                    "seed":            seed,
                    "prompt":          prompt_text,
                    "expected_count":  expected_count,
                    "object_plural":   object_plural,
                    "query_response":  resp,
                    "predicted_count": predicted if predicted is not None else "PARSE_FAIL",
                    "is_correct":      1 if is_correct else 0,
                    "absolute_error":  abs_err,
                })
            fout.flush()

            # free PIL memory
            for ip in pil_imgs:
                pil_imgs[ip].close()

    print(f"\nResults saved to: {output_csv}")

    # ── print summary metrics ───────────────────────────────────────────── #
    _print_summary(output_csv)


def _print_summary(csv_path: str):
    """Read the output CSV and print Accuracy + MAE, broken down by count."""
    from collections import defaultdict

    if not os.path.exists(csv_path):
        return

    count_stats = defaultdict(lambda: {"correct": 0, "total": 0, "total_ae": 0.0})

    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            ec = int(row["expected_count"])
            count_stats[ec]["total"] += 1
            count_stats[ec]["correct"] += int(row["is_correct"])
            count_stats[ec]["total_ae"] += float(row["absolute_error"])

    total_correct = sum(s["correct"] for s in count_stats.values())
    total_n       = sum(s["total"]   for s in count_stats.values())
    total_ae      = sum(s["total_ae"] for s in count_stats.values())

    if total_n == 0:
        print("No results to summarize.")
        return

    print("\n" + "=" * 60)
    print("  NUMERACY EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  {'Count':<8} {'Acc':>8} {'MAE':>8} {'N':>8}")
    print("-" * 40)

    for count in sorted(count_stats):
        s = count_stats[count]
        acc = s["correct"] / s["total"] if s["total"] else 0
        mae = s["total_ae"] / s["total"] if s["total"] else 0
        print(f"  {count:<8} {acc:>7.1%} {mae:>8.2f} {s['total']:>8}")

    overall_acc = total_correct / total_n
    overall_mae = total_ae / total_n
    print("-" * 40)
    print(f"  {'All':<8} {overall_acc:>7.1%} {overall_mae:>8.2f} {total_n:>8}")
    print("=" * 60)


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def main():
    p = argparse.ArgumentParser(
        description=(
            "Evaluate numeracy (object counting) in generated images using "
            "Qwen2.5-VL via vLLM (fast batch inference).  Follows the exact "
            "protocol from the 'Reliable Random Seeds' paper."
        ),
    )

    # ── I/O ─────────────────────────────────────────────────────────────── #
    p.add_argument("--images_dir",   type=str, required=True,
                   help="Directory containing generated images")
    p.add_argument("--prompts_csv",  type=str, required=True,
                   help="Path to numeracy_prompts_{train,eval}.csv")
    p.add_argument("--output_csv",   type=str, required=True,
                   help="Path to write evaluation results CSV")
    p.add_argument("--prompt_start", type=int, default=None,
                   help="First prompt_id to evaluate (inclusive)")
    p.add_argument("--prompt_end",   type=int, default=None,
                   help="Last prompt_id to evaluate (exclusive)")
    p.add_argument("--prompt_ids_file", type=str, default=None,
                   help="JSON file with explicit list of prompt IDs")
    p.add_argument("--model_name",   type=str, default=MODEL_NAME,
                   help=f"VLM model name (default: {MODEL_NAME})")
    p.add_argument("--cache_dir",    type=str, default=CACHE_DIR,
                   help="HuggingFace / vLLM weight cache directory")
    p.add_argument("--no_resume",    action="store_true",
                   help="Overwrite output CSV instead of resuming")
    p.add_argument("--existing_csv", type=str, default=None,
                   help="Path to a merged CSV of already-evaluated results "
                        "to skip")

    # ── vLLM knobs ──────────────────────────────────────────────────────── #
    p.add_argument("--max_num_seqs", type=int, default=32,
                   help="Max concurrent sequences in vLLM scheduler")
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
    if args.prompt_ids_file:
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
