"""
This script orchestrates the evaluation of LLMs on psychological questionnaires
using vLLM for high-throughput inference.
"""

import argparse
from generator.utils import get_questionnaire, get_persona, generate_testfile
from generator.generate import generator
import logging
import os
import sys
from datetime import datetime
import random
import numpy as np
import gc

# Optional PyTorch import for seeding
try:
    import torch
    TORCH_AVAILABLE = True

    torch.set_num_threads(1) # Set number of threads to 1 to avoid ray spawning excessive processes (?)
  
except ImportError:
    TORCH_AVAILABLE = False


def set_global_seed(seed=42):
    """
    Set global random seed for reproducibility.
    
    Args:
        seed (int): Random seed value
    """
    logging.info(f"Setting global random seed to: {seed}")
    
    # Python's built-in random module
    random.seed(seed)
    logging.info(f"Set Python random seed: {seed}")
    
    # NumPy
    np.random.seed(seed)
    logging.info(f"Set NumPy random seed: {seed}")
    
    # PyTorch (if available)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        logging.info(f"Set PyTorch CPU random seed: {seed}")
        
        # PyTorch CUDA (if available)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            logging.info(f"Set PyTorch CUDA random seed: {seed}")
            
            # For reproducibility in CUDA operations
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logging.info("Set CUDA deterministic operations")
    else:
        logging.warning("PyTorch not available - skipping PyTorch seeding")
        
    # Set environment variables for additional reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
    logging.info(f"Set PYTHONHASHSEED environment variable: {seed}")


def run_persist(args, timestamp):
    """
    Main function to orchestrate the PERSIST evaluation.
    
    Args:
        args: Command line arguments
        timestamp: Timestamp for file naming
    """
    # Set global random seed for reproducibility
    set_global_seed(args.seed)
    
    # Log all command line arguments
    root_logger.info("=" * 80)
    root_logger.info(f"STARTING NEW RUN (Log: {timestamp}_run_persist.log in {args.main_output_dir}):")
    for arg, value in sorted(vars(args).items()):
        root_logger.info(f"  {arg}: {value}")
    root_logger.info("=" * 80)
    
    # Parse comma-separated arguments
    models_list = args.models.split(',')
    questionnaire_list = args.questionnaire.split(',')
    persona_list = args.persona.split(',')
    variability_list = args.variab_source.split(',')
    reas_effort_list = args.reas_effort.split(',')
    # Parse batch sizes
    try:
        bsize_list = [int(bs.strip()) for bs in args.b_size.split(',')]
    except ValueError:
        logging.error(f"Invalid --b_size value: {args.b_size}. Use comma-separated integers (e.g., '1,8,16')")
        return
    
    # Parse reasoning states
    try:
        reasoning_list = [r.strip() for r in args.reasoning.split(',')]
        for r_val in reasoning_list:
            if r_val not in ['on', 'off']:
                raise ValueError(f"Invalid reasoning value '{r_val}'. Use 'on' or 'off'.")
    except ValueError as e:
        logging.error(f"Invalid --reasoning value: {e}")
        return
    
    cHist_suffix = "cHist" if args.conv_hist else "NO-hist"
    
    # Main evaluation loops
    for model_name in models_list:
        
        for questionnaire_name in questionnaire_list:
            questionnaire = get_questionnaire(questionnaire_name)
            
            for persona_name in persona_list:
                persona = get_persona(persona_name)
                
                for current_bsize in bsize_list:
                    
                    for variability in variability_list:

                        for current_reasoning_state in reasoning_list:
                            reas_suffix = "reas" if current_reasoning_state.lower() == "on" else "NO-reas"

                            for current_reas_effort in reas_effort_list:
                                
                                # Determine effective reasoning effort for filename
                                # Use "none" when reasoning is off or model is not gpt-oss
                                if current_reas_effort != "NA" and not model_name.startswith("gptoss"):
                                    current_reas_effort = "NA"
                                    logging.warning(f"Reasoning effort set to NA for model {model_name} because it is not a GPT-OSS model")
                                
                                # Generate result filename
                                csv_filename = (
                                    f'{model_name}_{questionnaire["name"]}_{persona_name}_{variability}_'
                                    f'{cHist_suffix}_b{current_bsize}_{args.response_format}_'
                                    f'tmp{args.temperature:.1f}_{reas_suffix}_{current_reas_effort}_{timestamp}.csv'
                                )

                                testing_file = os.path.join(args.main_output_dir, csv_filename)
                                
                                # Set seed for test file generation
                                set_global_seed(args.seed)
                                logging.info(f"Reset seed to {args.seed} for test file generation")

                                # Generate test file
                                generate_testfile(questionnaire, current_bsize, args.response_format, variability, testing_file, args.n_iter, args.seed, args.start_iter)

                                # Reset seed for model generation
                                set_global_seed(args.seed)
                                logging.info(f"Reset seed to {args.seed} for model generation")
                                 
                                

                                # Run evaluation with explicit keyword arguments
                                generator(
                                    questionnaire=questionnaire,
                                    persona=persona,
                                    model=model_name,
                                    batch_size=current_bsize,
                                    variability=variability,
                                    reasoning=current_reasoning_state,
                                    reas_effort=current_reas_effort,
                                    conv_hist=args.conv_hist,
                                    response_format=args.response_format,
                                    temperature=args.temperature,
                                    seed=args.seed,
                                    main_output_dir=args.main_output_dir,
                                    timestamp=timestamp,
                                    testing_file=testing_file  
                                )

                                # Free memory (do this after generator function is exited, therefore references to any tensors are already deleted)
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                    logging.info("Cleared CUDA cache")
    
    # Log completion
    root_logger.info("=" * 80)
    root_logger.info("RUN COMPLETED")
    root_logger.info("=" * 80)


def main():
    """Main entry point for the script."""
    global root_logger
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime('%m%d_%H%M')
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='PERSIST: Evaluate LLMs on psychological questionnaires using vLLM')
    
    # Model and questionnaire configuration
    parser.add_argument('--models', required=True, type=str,
                        help='Comma-separated list of model names to test')
    parser.add_argument('--questionnaire', required=True, type=str,
                        help='Comma-separated list of questionnaires')
    parser.add_argument('--persona', type=str, default='assistant',
                        help='Comma-separated list of persona names (default: assistant)')
    
    # Variability and testing configuration
    parser.add_argument('--variab_source', type=str, default='shuffle',
                        help='Comma-separated list of variability sources: shuffle,paraphrase (default: shuffle)')
    parser.add_argument('--n_iter', type=int, default=100,
                        help='Number of different shufflings/paraphrasings (default: 100)')
    parser.add_argument('--start_iter', type=int, default=0,
                        help='Starting iteration number for resuming (default: 0). Use this to continue from a previous run.')
    parser.add_argument('--b_size', type=str, default='1',
                        help='Comma-separated list of questions batch sizee (i.e, the number of questions to be processed together in a single conversation turn)')
    
    # Generation parameters
    parser.add_argument('--temperature', type=float, default=0,
                        help='Temperature for generation (0-1, default: 0)')
    parser.add_argument('--response_format', type=str, default='rating', 
                        choices=['index', 'json', 'rating'],
                        help='Response format: index (e.g., "1: 5"), json (e.g., {"score": 5}), rating (e.g., "5") (default: index)')
    
    # Conversation and reasoning
    parser.add_argument('--conv_hist', action='store_true',
                        help='Include conversation history as context')
    parser.add_argument('--reasoning', type=str, default='off',
                        help='Comma-separated list of reasoning states: on,off (default: off)')
    parser.add_argument('--reas_effort', type=str, default='NA',
                        help='Reasoning effort ("low", "medium" or "high"), only for GPT models (default: medium)')
    
    # Output, reproducibility, and naming
    parser.add_argument('--main_output_dir', type=str, default='results',
                        help='Main directory for outputs (default: results)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--name-exp', type=str, default=None,
                        help='Name for this experiment run')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='Set the logging level for the console output (default: INFO)')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.main_output_dir, exist_ok=True)

    # Configure logging
    root_logger = logging.getLogger('')
    root_logger.setLevel(logging.DEBUG)  # Set root to lowest level to capture all messages for handlers
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    console.setLevel(log_level)
    console.setFormatter(formatter)
    root_logger.addHandler(console)
    
    # Configure file logger
    log_filename = f"{timestamp}_run_persist.log"
    log_path = os.path.join(args.main_output_dir, log_filename)
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    logging.info(f"Logging to file: {log_path}")
    
    # Run the evaluation
    run_persist(args, timestamp)


if __name__ == '__main__':
    main()