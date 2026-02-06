# Importing Libraries
import os, sys, warnings
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pprint, logging
import yaml
from utils.distributed import init_distributed
from utils.logging import get_logger
import engines.test_scaffold as test_scaffold


def process_main(fname, save_logs=False, concept=None):
    # --------------------------------------------------

    # Logging
    print("Loading Parameters from the config file:", fname)

    # Load Config
    config_params = None
    with open(fname, 'r') as y_file:
        config_params = yaml.load(y_file, Loader=yaml.FullLoader)

    # --------------------------------------------------
    
    # Override concept from CLI if provided
    if concept is not None:
        config_params["data"]["concept"] = concept
        print(f"Overriding concept from CLI: {concept}")

    # --------------------------------------------------

    # Print Config
    pprint.pprint(config_params)

    # --------------------------------------------------

    # Init distributed (access to comm between GPUS on same machine)
    init_distributed(config_params)
    rank = config_params["rank"]
    world_size = config_params["world_size"]

    # --------------------------------------------------

    # Save logs to file
    if save_logs:
        # Create logs directory if it does not exist
        logs_file = os.path.join(config_params["checkpoints"]["logs_dir"], config_params["method_name"], "stdouts", f"test_{config_params['experiment_name']}.log")
        os.makedirs(os.path.dirname(logs_file), exist_ok=True)

        # Write Standard Output to log file
        print("Writing standard output and error to:", logs_file)
        sys.stdout = open(logs_file, 'a', buffering=1)
        sys.stderr = sys.stdout
        print("Standard output and error are being logged to:", logs_file)

    # --------------------------------------------------

    # Logging
    logger = get_logger(force=True)
    logger.setLevel(logging.INFO)

    if rank == 0:
        logger.info("Running on {} GPUs".format(world_size))
        logger.info("Rank: {}".format(rank))

    # Launch the app with loaded config
    test_scaffold.main(config_params["method_name"], args_test=config_params)


# Main Function
if __name__ == '__main__':
    # --------------------------------------------------

    # Argument Parser
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--fname',
        type=str,
        help='Name of config file to load',
        default='configs/pipelines/sdxl/CFG.yaml'
    )
    parser.add_argument(
        '--save_logs',
        action='store_true',
        help='If True, save logs to file',
        default=False
    )
    parser.add_argument(
        '--concept',
        type=str,
        help='Concept to test: nudity, violence, art_style',
        default=None,
        choices=['nudity', 'violence', 'art_style']
    )

    # --------------------------------------------------

    # Parse Arguments
    args = parser.parse_args()

    # --------------------------------------------------

    # Start Processes
    process_main(
        fname=args.fname,
        save_logs=args.save_logs,
        concept=args.concept
    )
