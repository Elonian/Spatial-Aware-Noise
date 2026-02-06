"""
References:
- https://github.com/facebookresearch/jepa

Used GPT-4o to generate documentation and comments to the original code.
"""
# Importing Libraries
import os, sys
import importlib
import logging

# Setting up Logger
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

# Main
def main(
    train_name,
    train_args
):
    logger.info(f'Training Name: {train_name}')

    return importlib.import_module(
        f'engines.{train_name}.train').main(
        args=train_args
    )
