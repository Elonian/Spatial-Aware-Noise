#!/usr/bin/env python3
"""
Spatial Evaluation using Qwen2.5-VL via standard transformers

Single-file inference script for evaluating spatial relations in generated images.
Uses two-step VLM protocol (from paper):
  1. Ask VLM to describe object positions (generic)
  2. Ask yes/no about the specific spatial relation

Outputs CSV with: image_path, prompt_id, seed, prompt, vlm_answer, binary_score
"""

import os
import sys
import re
import csv
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm

import torch
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────── #
# Configuration
# ──────────────────────────────────────────────────────────────────────────── #

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
CACHE_DIR = "/mntdatalora/src/Spatial-Aware-Noise/cache_weights"

# Spatial relations to detect
SPATIAL_RELATIONS = [
    "above", "below", "under", "on top of",
    "on the left of", "on the right of", "to the left of", "to the right of",
    "in front of", "behind", "next to", "beside"
]

# Relation normalization map (for question generation)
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

# Query templates (from paper)
QUERY_1_TEMPLATE = "Describe the positions of the objects in the image in one sentence."
QUERY_2_TEMPLATE = "Answer with yes or no: Is there a {subject} positioned {relation} a {obj} in the image?"


# ──────────────────────────────────────────────────────────────────────────── #
# Data Structures
# ──────────────────────────────────────────────────────────────────────────── #

@dataclass
class SpatialRelation:
    """Parsed spatial relation from prompt"""
    subject: str
    relation: str
    obj: str
    
    def to_query(self) -> str:
        """Generate yes/no query for this relation"""
        norm_rel = RELATION_NORMALIZE.get(self.relation, self.relation)
        return QUERY_2_TEMPLATE.format(
            subject=self.subject.lower(),
            relation=norm_rel,
            obj=self.obj.lower()
        )


# ──────────────────────────────────────────────────────────────────────────── #
# Parsing Functions
# ──────────────────────────────────────────────────────────────────────────── #

def parse_spatial_relations(prompt: str) -> List[SpatialRelation]:
    """
    Parse spatial relations from a prompt.
    
    Example prompts:
    - "A carrot on the left of a strawberry, in a sunlit garden"
    - "A clock under a cat and a bench above a car, on a snowy mountain"
    
    Returns list of SpatialRelation objects.
    """
    relations = []
    
    # Build pattern from spatial relations (sorted by length to match longer first)
    sorted_relations = sorted(SPATIAL_RELATIONS, key=len, reverse=True)
    rel_pattern = "|".join(re.escape(r) for r in sorted_relations)
    
    # Pattern: "a/an SUBJECT RELATION a/an OBJECT"
    pattern = rf"(?:a|an)\s+(\w+(?:\s+\w+)?)\s+({rel_pattern})\s+(?:a|an)\s+(\w+(?:\s+\w+)?)"
    
    matches = re.finditer(pattern, prompt, re.IGNORECASE)
    
    for match in matches:
        subject = match.group(1).strip()
        relation = match.group(2).strip().lower()
        obj = match.group(3).strip()
        
        # Clean up object (remove trailing context like ", in a garden")
        obj = re.split(r'[,\.]', obj)[0].strip()
        
        relations.append(SpatialRelation(
            subject=subject,
            relation=relation,
            obj=obj
        ))
    
    return relations


def parse_filename(filename: str) -> Tuple[str, int, int]:
    """
    Parse prompt and seed from filename.
    
    Expected format: {prompt}_{prompt_id}_{seed}.png
    Example: "a_cat_above_a_dog_123_42.png"
    
    Returns (prompt_text, prompt_id, seed)
    """
    # Remove extension
    name = Path(filename).stem
    
    # Split from the end to get seed and prompt_id
    parts = name.rsplit('_', 2)
    
    if len(parts) >= 3:
        try:
            prompt_id = int(parts[-2])
            seed = int(parts[-1])
            prompt_text = '_'.join(parts[:-2])
            return prompt_text.replace('_', ' '), prompt_id, seed
        except ValueError:
            pass
    
    # Fallback: return whole name as prompt
    return name.replace('_', ' '), 0, 0


def is_yes_answer(answer: str) -> bool:
    """
    Check if VLM answer indicates 'yes'.
    
    Handles variations like:
    - "Yes"
    - "Yes, there is..."
    - "yes."
    - "Yes, I can see..."
    """
    answer_lower = answer.lower().strip()
    
    # Check for explicit "yes" at start
    if answer_lower.startswith("yes"):
        return True
    
    # Check for explicit "no" at start  
    if answer_lower.startswith("no"):
        return False
    
    # Fallback: check if "yes" appears more than "no"
    yes_count = answer_lower.count("yes")
    no_count = answer_lower.count("no")
    
    return yes_count > no_count


# ──────────────────────────────────────────────────────────────────────────── #
# Qwen2.5-VL Model (Standard Transformers)
# ──────────────────────────────────────────────────────────────────────────── #

class QwenVLEvaluator:
    """Qwen2.5-VL model wrapper using standard transformers"""
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        cache_dir: str = CACHE_DIR,
    ):
        self.model_name = model_name
        self.cache_dir = os.path.abspath(cache_dir)
        
        print(f"Loading Qwen2.5-VL model: {model_name}")
        print(f"Cache directory: {self.cache_dir}")
        
        os.makedirs(self.cache_dir, exist_ok=True)
        os.environ["HF_HOME"] = self.cache_dir
        
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        
        self.process_vision_info = process_vision_info
        
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Model loaded successfully")
    
    def generate_single(
        self,
        image: Image.Image,
        query: str,
        max_new_tokens: int = 256,
    ) -> str:
        """Generate response for a single image query"""
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query},
                ],
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        image_inputs, video_inputs = self.process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        
        return response.strip()
    
    def generate_batch(
        self,
        images: List[Image.Image],
        queries: List[str],
        max_new_tokens: int = 256,
    ) -> List[str]:
        """Generate responses for a batch of image queries"""
        
        if len(images) != len(queries):
            raise ValueError("Number of images must match number of queries")
        
        if not images:
            return []
        
        return [self.generate_single(img, q, max_new_tokens) for img, q in zip(images, queries)]
    
    def generate_with_history(
        self,
        image: Image.Image,
        query: str,
        history: List[Tuple[str, str]],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate response with conversation history (for two-step eval)"""
        
        if not history:
            return self.generate_single(image, query, max_new_tokens)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": history[0][0]},
                ],
            },
            {
                "role": "assistant",
                "content": history[0][1],
            },
            {
                "role": "user",
                "content": query,
            },
        ]
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        image_inputs, video_inputs = self.process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        
        return response.strip()
    
    def evaluate_spatial_relation(
        self,
        image: Image.Image,
        relation: SpatialRelation,
    ) -> Tuple[str, str, bool]:
        """
        Evaluate a single spatial relation using two-step protocol.
        
        Returns (query1_response, query2_response, is_correct)
        """
        # Step 1: Ask for generic position description
        query1 = QUERY_1_TEMPLATE
        response1 = self.generate_single(image, query1, max_new_tokens=150)
        
        # Step 2: Ask yes/no about specific relation (with context from step 1)
        query2 = relation.to_query()
        response2 = self.generate_with_history(
            image, query2, 
            history=[(query1, response1)],
            max_new_tokens=50
        )
        
        # Parse yes/no answer
        is_correct = is_yes_answer(response2)
        
        return response1, response2, is_correct
    
    def evaluate_all_relations(
        self,
        image: Image.Image,
        relations: List[SpatialRelation],
    ) -> Tuple[List[str], List[str], List[bool], float]:
        """
        Evaluate all spatial relations for an image.
        
        Returns (query1_responses, query2_responses, correctness_list, accuracy)
        """
        if not relations:
            return [], [], [], 1.0
        
        # Step 1: Get generic description once
        query1 = QUERY_1_TEMPLATE
        response1 = self.generate_single(image, query1, max_new_tokens=150)
        
        query1_responses = []
        query2_responses = []
        correctness = []
        
        for rel in relations:
            # Step 2: Ask about each relation
            query2 = rel.to_query()
            response2 = self.generate_with_history(
                image, query2,
                history=[(query1, response1)],
                max_new_tokens=50
            )
            
            is_correct = is_yes_answer(response2)
            
            query1_responses.append(response1)
            query2_responses.append(response2)
            correctness.append(is_correct)
        
        accuracy = sum(correctness) / len(correctness) if correctness else 1.0
        return query1_responses, query2_responses, correctness, accuracy


# ──────────────────────────────────────────────────────────────────────────── #
# Evaluation Runner
# ──────────────────────────────────────────────────────────────────────────── #

def load_prompts_csv(csv_path: str) -> Dict[int, str]:
    """Load prompts from CSV file. Returns dict: prompt_id -> prompt_text"""
    prompts = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompt_id = int(row.get('prompt_id', row.get('id', 0)))
            prompt_text = row.get('prompt', row.get('text', ''))
            prompts[prompt_id] = prompt_text
    return prompts


def find_images_for_prompt(
    images_dir: str,
    prompt_id: int,
    prompt_text: str = None,
) -> List[str]:
    """Find all image files for a given prompt_id"""
    images = []
    
    # Pattern: *_{prompt_id}_{seed}.png
    pattern = f"*_{prompt_id}_*.png"
    
    for img_path in Path(images_dir).glob(pattern):
        # Verify this is actually our prompt_id (not a substring match)
        _, pid, _ = parse_filename(img_path.name)
        if pid == prompt_id:
            images.append(str(img_path))
    
    return sorted(images)


def run_evaluation(
    evaluator: QwenVLEvaluator,
    images_dir: str,
    prompts_csv: str,
    output_csv: str,
    prompt_start: int = None,
    prompt_end: int = None,
    prompt_ids: List[int] = None,
    resume: bool = True,
):
    """
    Run spatial evaluation on images.
    
    Args:
        evaluator: QwenVLEvaluator instance
        images_dir: Directory containing generated images
        prompts_csv: CSV file with prompt_id and prompt columns
        output_csv: Output CSV path for results
        prompt_start: Start of prompt_id range (inclusive)
        prompt_end: End of prompt_id range (exclusive)
        prompt_ids: Explicit list of prompt IDs to evaluate
        resume: Resume from existing output file
    """
    # Load prompts
    print(f"Loading prompts from: {prompts_csv}")
    prompts = load_prompts_csv(prompts_csv)
    print(f"Loaded {len(prompts)} prompts")
    
    # Filter prompts by range or explicit IDs
    if prompt_ids:
        prompts = {k: v for k, v in prompts.items() if k in prompt_ids}
    elif prompt_start is not None or prompt_end is not None:
        start = prompt_start or 1
        end = prompt_end or max(prompts.keys()) + 1
        prompts = {k: v for k, v in prompts.items() if start <= k < end}
    
    print(f"Evaluating {len(prompts)} prompts")
    
    # Check for existing results (resume support)
    existing_results = set()
    if resume and os.path.exists(output_csv):
        with open(output_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row['image_path'], row.get('relation_idx', '0'))
                existing_results.add(key)
        print(f"Found {len(existing_results)} existing results, resuming...")
    
    # Prepare output file
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    
    fieldnames = [
        'image_path', 'prompt_id', 'seed', 'prompt',
        'relation_idx', 'subject', 'relation', 'object',
        'query1_response', 'query2_response', 'vlm_answer', 'binary_score'
    ]
    
    write_header = not os.path.exists(output_csv) or not resume
    
    with open(output_csv, 'a' if resume else 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        
        # Iterate through prompts
        for prompt_id in tqdm(sorted(prompts.keys()), desc="Evaluating prompts"):
            prompt_text = prompts[prompt_id]
            
            # Parse spatial relations from prompt
            relations = parse_spatial_relations(prompt_text)
            if not relations:
                print(f"Warning: No spatial relations found in prompt {prompt_id}: {prompt_text}")
                continue
            
            # Find all images for this prompt
            images = find_images_for_prompt(images_dir, prompt_id, prompt_text)
            if not images:
                print(f"Warning: No images found for prompt {prompt_id}")
                continue
            
            # Evaluate each image
            for img_path in images:
                _, _, seed = parse_filename(img_path)
                
                # Check if already evaluated
                skip_all = True
                for rel_idx in range(len(relations)):
                    if (img_path, str(rel_idx)) not in existing_results:
                        skip_all = False
                        break
                
                if skip_all:
                    continue
                
                # Load image
                try:
                    image = Image.open(img_path).convert('RGB')
                except Exception as e:
                    print(f"Error loading image {img_path}: {e}")
                    continue
                
                # Evaluate all relations
                q1_responses, q2_responses, correctness, _ = evaluator.evaluate_all_relations(
                    image, relations
                )
                
                # Write results for each relation
                for rel_idx, (rel, q1_resp, q2_resp, correct) in enumerate(
                    zip(relations, q1_responses, q2_responses, correctness)
                ):
                    if (img_path, str(rel_idx)) in existing_results:
                        continue
                    
                    row = {
                        'image_path': img_path,
                        'prompt_id': prompt_id,
                        'seed': seed,
                        'prompt': prompt_text,
                        'relation_idx': rel_idx,
                        'subject': rel.subject,
                        'relation': rel.relation,
                        'object': rel.obj,
                        'query1_response': q1_resp,
                        'query2_response': q2_resp,
                        'vlm_answer': 'yes' if correct else 'no',
                        'binary_score': 1 if correct else 0,
                    }
                    writer.writerow(row)
                    f.flush()
    
    print(f"Results saved to: {output_csv}")


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate spatial relations in generated images using Qwen2.5-VL"
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        required=True,
        help="Directory containing generated images"
    )
    parser.add_argument(
        "--prompts_csv",
        type=str,
        required=True,
        help="CSV file with prompt_id and prompt columns"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Output CSV path for evaluation results"
    )
    parser.add_argument(
        "--prompt_start",
        type=int,
        default=None,
        help="Start of prompt_id range (inclusive)"
    )
    parser.add_argument(
        "--prompt_end",
        type=int,
        default=None,
        help="End of prompt_id range (exclusive)"
    )
    parser.add_argument(
        "--prompt_ids_file",
        type=str,
        default=None,
        help="JSON file with list of prompt IDs to evaluate"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=MODEL_NAME,
        help=f"Model name (default: {MODEL_NAME})"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=CACHE_DIR,
        help=f"Cache directory for model weights (default: {CACHE_DIR})"
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Don't resume from existing results, overwrite instead"
    )
    
    args = parser.parse_args()
    
    # Load prompt IDs from file if specified
    prompt_ids = None
    if args.prompt_ids_file:
        with open(args.prompt_ids_file, 'r') as f:
            prompt_ids = json.load(f)
    
    # Initialize evaluator
    evaluator = QwenVLEvaluator(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
    )
    
    # Run evaluation
    run_evaluation(
        evaluator=evaluator,
        images_dir=args.images_dir,
        prompts_csv=args.prompts_csv,
        output_csv=args.output_csv,
        prompt_start=args.prompt_start,
        prompt_end=args.prompt_end,
        prompt_ids=prompt_ids,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
