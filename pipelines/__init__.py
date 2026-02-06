# Pipelines for Concept Erasure
# SD 1.x pipeline (this is what your experiment uses)
from pipelines.sd import CustomStableDiffusionPipeline

# SDXL pipeline (optional, guarded for older diffusers)
try:
    from pipelines.sdxl import CustomStableDiffusionXLPipeline
except ImportError:
    CustomStableDiffusionXLPipeline = None

__all__ = [
    "CustomStableDiffusionPipeline",
    "CustomStableDiffusionXLPipeline",
]
