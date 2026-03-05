"""
PickScore Evaluation for reward model
Based on: https://github.com/yuvalkirstain/PickScore
"""

import torch
from transformers import AutoProcessor, AutoModel


class PickScore:
    """PickScore reward model for image-text alignment scoring."""
    
    def __init__(
        self,
        device="cuda",
        processor_name_or_path="laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        model_pretrained_name_or_path="yuvalkirstain/PickScore_v1",
    ):
        self.device = device
        
        self.processor = AutoProcessor.from_pretrained(processor_name_or_path)
        self.model = AutoModel.from_pretrained(model_pretrained_name_or_path).eval().to(device)
    
    def calc_probs(self, prompt, images):
        """
        Calculate probability scores for images given a prompt.
        
        Args:
            prompt: Text prompt string
            images: List of PIL images or single PIL image
            
        Returns:
            List of probability scores
        """
        if not isinstance(images, list):
            images = [images]
        
        # Process inputs
        image_inputs = self.processor(
            images=images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        
        text_inputs = self.processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            # Get embeddings
            image_embs = self.model.get_image_features(**image_inputs)
            image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
            
            text_embs = self.model.get_text_features(**text_inputs)
            text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            
            # Calculate scores
            scores = self.model.logit_scale.exp() * (image_embs @ text_embs.T)
            probs = scores.softmax(dim=0).tolist()
        
        return probs


if __name__ == "__main__":
    # Test
    from PIL import Image
    
    scorer = PickScore(device="cuda")
    
    # Create test image
    img = Image.new("RGB", (512, 512), color="blue")
    
    prompt = "a blue image"
    scores = scorer.calc_probs(prompt, [img])
    print(f"Scores: {scores}")
