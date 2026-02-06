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
import engines.train_scaffold as train_scaffold


def process_main(fname, save_logs=False):
	# Logging
	print ("Loading Parameters from the config file:", fname)

	# Load Config
	params = None
	with open(fname, 'r') as y_file:
		params = yaml.load(y_file, Loader=yaml.FullLoader)


	# Print Config
	pprint.pprint (params)

	# Init distributed (access to comm between GPUS on same machine)
	init_distributed(params)
	rank = params["rank"]
	world_size = params["world_size"]

	# Save logs to file
	if save_logs and rank == 0:
		# Create logs directory if it does not exist
		logs_file = os.path.join(params["checkpoints"]["logs_dir"], params["method_name"], "stdouts", f"train_{params['model']['backbone_name']}_{params['experiment_name']}.log")
		os.makedirs(os.path.dirname(logs_file), exist_ok=True)

		# Write Standard Output to log file
		print ("Writing standard output and error to:", logs_file)
		sys.stdout = open(logs_file, 'a', buffering=1)
		sys.stderr = sys.stdout
		print ("Standard output and error are being logged to:", logs_file)

	# Logging
	logger = get_logger(force=True)
	logger.setLevel(logging.INFO)
	
	if rank == 0:
		logger.info("Running on {} GPUs".format(world_size))
		logger.info("Rank: {}".format(rank))
		logger.info("Config Parameters:")

	# Launch the app with loaded config
	train_scaffold.main(params["method_name"], args_train=params)


# Main Function
if __name__ == '__main__':
	# Argument Parser
	parser = argparse.ArgumentParser()
	parser.add_argument(
		'--fname',
		type=str,
		help='Name of config file to load',
		default='configs.yaml'
	)
	parser.add_argument(
		'--save_logs',
		action='store_true',
		help='If True, save logs to file',
		default=False
	)

	# Parse Arguments
	args = parser.parse_args()

	# Start Processes
	process_main(
		fname=args.fname,
		save_logs=args.save_logs
	)