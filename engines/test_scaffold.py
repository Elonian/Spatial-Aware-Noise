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
    method_name,
    args_test
):
    logger.info(f'Testing Method: {method_name}')

    return importlib.import_module(
        f'engines.{method_name}.inference').main(
        args=args_test
    )
