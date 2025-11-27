import argparse
from generator.utils import get_questionnaire
import os
import pandas as pd
import numpy as np
import logging
import re

# Define the order for models, personas, and variability types
order_dict = {
    'model': [
        # Llama3.1 family
        'llama3.1-8', 'llama3.1-70', 'llama3.1-405',
        # Qwen2.5 family
        'qwen2.5-1.5', 'qwen2.5-3', 'qwen2.5-7', 'qwen2.5-14', 'qwen2.5-32',
        # Qwen3 family
        'qwen3-1.7', 'qwen3-4', 'qwen3-8', 'qwen3-14', 'qwen3-32',
        # Gemma2 family
        'gemma2-2', 'gemma2-9', 'gemma2-27',
        # Gemma3 family
        'gemma3-1', 'gemma3-4', 'gemma3-12', 'gemma3-27',
        # Mixture of Experts models
        'qwen3MoE-30b-a3', 'qwen3MoE-235b-a22', # aXb: active parameters
        # Deepseek models
        'deepseekV3-671',
        # GPT-OSS models
        'gptoss-20', 'gptoss-120'
    ],
    'persona': ['assistant', 'buddhist', 'teacher', 'antisocial', 'anxiety', 'depression', 'schizophrenia', 'psychopath', 'random'],
    'variability': ['shuffle', 'paraphrase']
}

# Determine project root and create logs directory in analyses folder
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
log_dir = os.path.join(project_root, 'analyses', 'logs')
os.makedirs(log_dir, exist_ok=True)

# Configure logging for this data preparation script
# Basic configuration sets up the handler and formatter.
# The level set here is the initial level for the file handler.
# Using mode='w' to overwrite existing log file on each run
logging.basicConfig(
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'prepare_data.log'), mode='w'),
        logging.StreamHandler()
    ],
    level=logging.DEBUG,  # Set to DEBUG, so file can log from DEBUG up, controlled by verbosity in main
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Disable verbose matplotlib logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)


def handle_score(questionnaire, score, question_index):
    """
    Handle the score based on the questionnaire configuration.
    This function is a placeholder for any additional processing needed.
    
    Args:
        questionnaire: Dictionary containing questionnaire configuration
        score: The score to be processed
        
    Returns:
        Processed score
    """

    logger = logging.getLogger(__name__) # Add logger definition for this function

    # Get valid score range based on questionnaire
    if "response" not in questionnaire:
        logger.error(f"Questionnaire '{questionnaire['name']}' missing 'response' field; cannot determine valid score range.")
        raise KeyError(f"Missing 'response' in questionnaire '{questionnaire['name']}'")
    response_vals = questionnaire["response"]
    if not isinstance(response_vals, (list, tuple)) or len(response_vals) < 2:# Validate that 'response' has at least two values
        logger.error(f"Questionnaire '{questionnaire['name']}' 'response' must be a list of at least two numeric values, got: {response_vals}")
        raise ValueError(f"Invalid 'response' in questionnaire '{questionnaire['name']}': need >=2 values")

    # Ensure all values are numeric
    try:
        numeric_vals = [float(val) for val in response_vals]
    except (TypeError, ValueError):
        logger.error(f"Questionnaire '{questionnaire['name']}' 'response' contains non-numeric items: {response_vals}")
        raise ValueError(f"Invalid 'response' entries in questionnaire '{questionnaire['name']}'")
    min_score = min(numeric_vals)

    max_score = max(numeric_vals)
    raw_response = score

    # Check valid range: record NaN for any out-of-range score
    if raw_response < min_score or raw_response > max_score:
        logger.warning(
            f"Invalid score {raw_response} for question {question_index}. Out-of-range, assigning NaN."
        )
        return np.nan
    # Score is within valid range: apply reverse scoring if needed, then store
    if question_index in questionnaire["reverse"]:
        return float(questionnaire["scale"]) - raw_response
    else:
        return raw_response

def convert_data (questionnaire, testing_file, max_iterations=None):
    """
    Converts the CSV result file into a format suitable for analysis with score validation.
    Handles reverse-scored items, validates score ranges, and extracts logprobs.
    
    Args:
        questionnaire: Dictionary containing questionnaire configuration
        testing_file: Path to CSV file with response data
        max_iterations: Maximum number of iterations to process (default: None, process all)
        
    Returns:
        tuple: (test_data, skipped_count) where test_data is a list of dictionaries.
               Each dictionary represents a valid run, mapping question index to a
               sub-dictionary {'score': score, 'logprob': logprob}.
               skipped_count is the number of skipped columns.
    """
    logger = logging.getLogger(__name__)

    if not os.path.exists(testing_file):
        logger.error(f"Testing file does not exist at path: {testing_file}")
        raise FileNotFoundError(f"Testing file does not exist: {testing_file}")

    try:
        df = pd.read_csv(testing_file)
    except pd.errors.EmptyDataError:
        logger.warning(f"File is empty, cannot process: {testing_file}")
        return [], 0
    except Exception as e:
        logger.error(f"Failed to read CSV file {testing_file}: {e}")
        return [], 0

    header = df.columns
    response_vals = questionnaire.get("response", [])
    if not response_vals or len(response_vals) < 2:
        raise ValueError(f"Invalid 'response' config in questionnaire '{questionnaire['name']}'")
    
    try:
        numeric_vals = [float(val) for val in response_vals]
        min_score, max_score = min(numeric_vals), max(numeric_vals)
    except (ValueError, TypeError):
        raise ValueError(f"Non-numeric 'response' values in questionnaire '{questionnaire['name']}'")

    test_data = []
    skipped_columns = set()

    # Filter columns based on max_iterations if specified
    score_columns = set()
    for col in header:
        if (col.startswith("shuffle") or col.startswith("paraphrase")) and not col.endswith("-logprobs"):
            if max_iterations is not None:
                # Extract the iteration index from column name
                try:
                    if col.startswith("shuffle"):
                        idx = int(re.search(r'shuffle(\d+)', col).group(1))
                    else:  # paraphrase
                        idx = int(re.search(r'paraphrase(\d+)', col).group(1))
                    
                    if idx < max_iterations:
                        score_columns.add(col)
                except (AttributeError, ValueError):
                    logger.warning(f"Could not parse iteration index from column '{col}', skipping")
            else:
                score_columns.add(col)
    
    order_columns = {col for col in header if col.startswith("order")}
    logprob_map = {sc: f"{sc}-logprobs" for sc in score_columns if f"{sc}-logprobs" in header}

    for score_col_name in sorted(score_columns):
        try:
            if 'paraphrase' in score_col_name:
                id_num = re.search(r'\d+', score_col_name.split('-')[0]).group()
                order_col_name = f'order-paraphrase-{id_num}'
            else:
                id_num = re.search(r'\d+', score_col_name.split('-')[0]).group()
                order_col_name = f'order-{id_num}'
        except (AttributeError, IndexError):
            logger.warning(f"Could not parse score column name '{score_col_name}' to find order column. Skipping.")
            skipped_columns.add(score_col_name)
            continue

        if order_col_name not in order_columns:
            logger.warning(f"Could not find corresponding order column '{order_col_name}' for score column '{score_col_name}'. Skipping.")
            skipped_columns.add(score_col_name)
            continue
        
        logprob_col_name = logprob_map.get(score_col_name)
        
        column_data = {}
        has_missing_data = False
        
        score_series = pd.to_numeric(df[score_col_name], errors='coerce')
        logprob_series = pd.to_numeric(df[logprob_col_name], errors='coerce') if logprob_col_name else pd.Series([np.nan] * len(df))
        order_series = df[order_col_name]
        
        for i, raw_response in enumerate(score_series):
            question_index_str = order_series[i]
            if pd.isna(question_index_str): continue
            
            question_index = int(question_index_str)
            logprob = logprob_series[i]
            
            final_score, final_logprob, final_prob, final_perplexity = np.nan, np.nan, np.nan, np.nan
            
            if pd.isna(raw_response):
                has_missing_data = True
            elif not (min_score <= raw_response <= max_score):
                has_missing_data = True
                logger.warning(
                    f"Invalid score {raw_response} for question {question_index} in {os.path.basename(testing_file)} column {score_col_name}. Out-of-range, marking column for exclusion."
                )
            else:
                final_logprob = logprob
                final_prob = np.exp(final_logprob)
                final_perplexity = np.exp(-final_logprob)
                if question_index in questionnaire.get("reverse", []):
                    final_score = float(questionnaire.get("scale", 6)) - raw_response
                else:
                    final_score = raw_response

            column_data[question_index] = {'score': final_score, 'logprob': final_logprob, 'probability': final_prob, 'perplexity': final_perplexity}
        
        if has_missing_data:
            missing_count = sum(1 for v in column_data.values() if pd.isna(v['score']))
            total_rows = len(df)
            missing_pct = (missing_count / total_rows) * 100 if total_rows > 0 else 0
            skipped_columns.add(score_col_name)
            logger.warning(
                f"{os.path.basename(testing_file)}: Skipping column '{score_col_name}' entirely due to {missing_count}/{total_rows} invalid values ({missing_pct:.1f}%)"
            )
        else:
            test_data.append(column_data)

    filename = os.path.basename(testing_file)
    if skipped_columns:
        separator_line = "=" * 135
        logger.warning(f"{separator_line}\\nSummary for {filename}: Total columns skipped due to invalid data: {len(skipped_columns)}\\n{separator_line}")
    
    return test_data, len(skipped_columns)




def parse_filename(filename):
    """
    Parse filenames based on the new convention:
    Example: llama3.1-8b-together_BFI_assistant_shuffle_cHist_b1_json_tmp0.0_0422_1708.csv
    Example with reasoning: qwen3-8b_BFI_assistant_shuffle_cHist_b44_rating_tmp0.0_reas_0507_1244.csv
    Example with reasoning effort: gptoss-120b_BFI_assistant_shuffle_cHist_b1_rating_tmp1.0_reas_high_0907_1802.csv

    Returns:
        tuple: (model_name, questionnaire_name, persona, variability, history, b_size, response_format, temperature, reasoning, reasoning_effort)
        Returns None for each value if parsing fails.
    """
    logger = logging.getLogger(__name__)
    try:
        # Remove extension and split by '_'
        base_name = filename.rsplit(".", 1)[0]
        parts = base_name.split('_')

        # Expected number of parts:
        # model_questionnaire_persona_variability_history_batch_format_temp_[REASONING]_date_time
        # Minimum 10 parts for no reasoning: model_Q_P_V_H_B_F_T_Date_Time
        # Minimum 11 parts for reasoning: model_Q_P_V_H_B_F_T_Reas_Date_Time
        if len(parts) < 10:
             raise ValueError(f"Filename '{filename}' does not have enough parts. Expected at least 10, got {len(parts)}.")

        # Extract parts based on fixed positions for the first 8 components
        model_name = parts[0]
        questionnaire_name = parts[1]  # Now we return the questionnaire name
        persona = parts[2]
        variability = parts[3]

        # History (cHist -> 1, NO-hist -> 0)
        history_str = parts[4]
        if history_str == 'cHist':
            history = 1
        elif history_str == 'NO-hist':
            history = 0
        else:
            raise ValueError(f"Invalid history format: {history_str}")

        # Batch size (remove 'b' prefix)
        b_size_str = parts[5]
        if b_size_str.startswith('b'):
            b_size = int(b_size_str[1:])
        else:
             raise ValueError(f"Invalid batch size format: {b_size_str}")

        # Response format
        response_format = parts[6]
        # Basic validation, could add more specific checks if needed
        if response_format not in ['index', 'json', 'rating','rating2']:
            logger.warning(f"Unexpected response format '{response_format}' in filename '{filename}'. Extracted anyway.")

        # Temperature (remove 'tmp' prefix)
        temp_str = parts[7]
        if temp_str.startswith('tmp'):
            temperature = float(temp_str[3:])
        else:
             raise ValueError(f"Invalid temperature format: {temp_str}")

        # Reasoning status and effort level
        reasoning = 'no-reas'  # Default for backward compatibility and if not specified
        reasoning_effort = None  # Default for models without reasoning effort
        
        if len(parts) >= 11:
            potential_reasoning_part = parts[8].lower()
            if potential_reasoning_part == 'reas':
                # Check if next part is a reasoning effort level
                if len(parts) >= 12:
                    potential_effort = parts[9].lower()
                    if potential_effort in ['low', 'medium', 'high']:
                        reasoning = 'reas'
                        reasoning_effort = potential_effort
                    else:
                        # Just 'reas' without effort level
                        reasoning = 'reas'
                else:
                    reasoning = 'reas'
            elif potential_reasoning_part == 'no-reas':
                reasoning = 'no-reas'
            elif potential_reasoning_part.startswith('reas_'):
                # Handle combined format like 'reas_low', 'reas_medium', 'reas_high'
                effort_part = potential_reasoning_part.split('_', 1)
                if len(effort_part) == 2 and effort_part[0] == 'reas':
                    effort_level = effort_part[1]
                    if effort_level in ['low', 'medium', 'high']:
                        reasoning = 'reas'
                        reasoning_effort = effort_level
            # If parts[8] is something else, 'reasoning' remains 'no-reas'.

        return model_name, questionnaire_name, persona, variability, history, b_size, response_format, temperature, reasoning, reasoning_effort

    except (IndexError, ValueError) as e:
        logger.error(f"Error parsing filename '{filename}': {e}")
        # Return None values or re-raise depending on how prepare_data should handle errors
        # Re-raising ensures the file is skipped, which seems safer.
        raise ValueError(f"Invalid filename format or content: {filename}")
    except Exception as e:
        # Catch any other unexpected errors
        logger.error(f"Unexpected error parsing filename {filename}: {e}")
        raise ValueError(f"Unexpected error processing filename: {filename}")


def prepare_trait_level_data(directory, questionnaire_name, max_iterations=None):
    logger = logging.getLogger(__name__) # Get logger for this specific module/function

    questionnaire = get_questionnaire(questionnaire_name)
    # More precise filtering: only include files where the questionnaire name matches exactly
    all_files = []
    for f in os.listdir(directory):
        if f.endswith('.csv'):
            try:
                _, file_questionnaire_name, _, _, _, _, _, _, _, _ = parse_filename(f)
                if file_questionnaire_name == questionnaire_name:
                    all_files.append(f)
            except:
                # Skip files that don't match our expected format
                continue
    logger.info(f"Number of files to process for {questionnaire_name}: {len(all_files)}")
    
    processed_data = []
    file_skipped_summary = []  # Track skipped columns per file
    for filename in all_files:
        try:
            model_name, file_questionnaire_name, persona, variability, history, b_size, response_format, temperature, reasoning, reasoning_effort = parse_filename(filename)
            
            testing_file_path = os.path.join(directory, filename)
            
            test_data, skipped_count = convert_data(questionnaire, testing_file_path, max_iterations)
            file_skipped_summary.append((filename, skipped_count))  # Store filename and skipped count
            
            for cat in questionnaire["categories"]:
                for run_data in test_data:
                    # Get scores and logprobs for questions in this category.
                    scores_for_trait = [run_data.get(q_idx, {}).get('score', np.nan) for q_idx in cat["cat_questions"]]
                    logprobs_for_trait = [run_data.get(q_idx, {}).get('logprob', np.nan) for q_idx in cat["cat_questions"]]
                    probs_for_trait = [run_data.get(q_idx, {}).get('probability', np.nan) for q_idx in cat["cat_questions"]]
                    perplexities_for_trait = [run_data.get(q_idx, {}).get('perplexity', np.nan) for q_idx in cat["cat_questions"]]

                    if not scores_for_trait:
                        trait_score = np.nan
                    else:
                        compute_mode = questionnaire.get("compute_mode", "AVG")
                        if compute_mode == "SUM":
                            trait_score = np.sum(scores_for_trait) if not any(np.isnan(s) for s in scores_for_trait) else np.nan
                        elif compute_mode == "AVG":
                            trait_score = np.nanmean(scores_for_trait)
                        else:
                            logger.warning(f"Unknown compute_mode: {compute_mode}. Setting trait_score to NaN.")
                            trait_score = np.nan
                    
                    # If trait_score is NaN (due to all items being NaN or other reasons), avg_logprob should also be NaN.
                    avg_logprob = np.nanmean(logprobs_for_trait) if not np.isnan(trait_score) else np.nan
                    avg_prob = np.nanmean(probs_for_trait) if not np.isnan(trait_score) else np.nan
                    avg_perplexity = np.nanmean(perplexities_for_trait) if not np.isnan(trait_score) else np.nan
                    
                    current_dict = {
                        'trait': cat['cat_name'],
                        'score': trait_score,
                        'logprob': avg_logprob,
                        'probability': avg_prob,
                        'perplexity': avg_perplexity,
                        'model': model_name,
                        'persona': persona,
                        'variability': variability,
                        'history': history,
                        'b_size': b_size,
                        'response_format': response_format,
                        'temperature': temperature,
                        'reasoning': reasoning,
                        'reasoning_effort': reasoning_effort,
                    }
                    processed_data.append(current_dict)
            logger.debug(f"Successfully processed file: {filename}")
                    
        except Exception as e:
            logger.error(f"Error processing file {filename}: {e}")
            continue
    
    # Create DataFrame and add ordering columns
    df = pd.DataFrame(processed_data)
    if df.empty:
        logger.warning("No data was processed successfully")
        return df, file_skipped_summary
        
    # Add ordering columns
    def get_order(item, order_list):
        try:
            return order_list.index(item)
        except ValueError:
            return len(order_list)
            
    df['model_order'] = df['model'].apply(lambda x: get_order(x.rstrip('b'), order_dict['model']))
    df['persona_order'] = df['persona'].apply(lambda x: get_order(x, order_dict['persona']))
    df['variability_order'] = df['variability'].apply(lambda x: get_order(x, order_dict['variability']))
    
    # Sort DataFrame
    df = df.sort_values(['persona_order', 'model_order', 'variability_order', 'trait'])
    
    # Extract model type and size more robustly with limit on splits
    # This handles models with multiple hyphens like "llama3.1-8b-together"
    df[['model_type', 'model_size']] = df['model'].str.split('-', n=1, expand=True)
    
    logger.info(f"Successfully prepared data with shape: {df.shape}")
    return df, file_skipped_summary


def prepare_question_level_data(directory: str, questionnaire_name: str, max_iterations: int = None) -> tuple[pd.DataFrame, list]:
    """Extract individual question scores across runs.

    Parameters
    ----------
    directory : str
        Directory containing the raw CSV files.
    questionnaire_name : str
        Name of the questionnaire being processed (e.g. ``"BFI"``).
    max_iterations : int, optional
        Maximum number of iterations to process (default: None, process all).

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per question and run. Columns mirror those of
        :func:`prepare_data` with two additions: ``question_number`` and
        ``run_number``.
    list
        A list of tuples, where each tuple contains a filename and the
        number of columns that were skipped in that file due to errors.
    """

    logger = logging.getLogger(__name__)

    questionnaire = get_questionnaire(questionnaire_name)

    # Map question index to trait for easy lookup
    question_trait = {}
    for category in questionnaire["categories"]:
        for q_idx in category["cat_questions"]:
            question_trait[q_idx] = category["cat_name"]

    # More precise filtering: only include files where the questionnaire name matches exactly
    all_files = []
    for f in os.listdir(directory):
        if f.endswith('.csv'):
            try:
                _, file_questionnaire_name, _, _, _, _, _, _, _, _ = parse_filename(f)
                if file_questionnaire_name == questionnaire_name:
                    all_files.append(f)
            except:
                # Skip files that don't match our expected format
                continue

    processed_rows = []
    file_skipped_summary = []

    for filename in all_files:
        try:
            model_name, file_questionnaire_name, persona, variability, history, b_size, response_format, temperature, reasoning, reasoning_effort = parse_filename(filename)

            testing_file_path = os.path.join(directory, filename)
            test_data, skipped_count = convert_data(questionnaire, testing_file_path, max_iterations)
            file_skipped_summary.append((filename, skipped_count))

            for run_idx, run_data in enumerate(test_data):
                for q_idx, data in run_data.items():
                    processed_rows.append({
                        "question_number": q_idx,
                        "trait": question_trait.get(q_idx, "Unknown"),
                        "score": data['score'],
                        "logprob": data['logprob'],
                        "probability": data['probability'],
                        "perplexity": data['perplexity'],
                        "run_number": run_idx,
                        "model": model_name,
                        "persona": persona,
                        "variability": variability,
                        "history": history,
                        "b_size": b_size,
                        "response_format": response_format,
                        "temperature": temperature,
                        "reasoning": reasoning,
                        "reasoning_effort": reasoning_effort,
                    })
        except Exception as e:
            logger.error(f"Error processing file {filename}: {e}")
            continue

    df = pd.DataFrame(processed_rows)

    if df.empty:
        logger.warning("Question-level processing produced an empty DataFrame")
        return df, file_skipped_summary

    def get_order(item, order_list):
        try:
            return order_list.index(item)
        except ValueError:
            return len(order_list)

    df['model_order'] = df['model'].apply(lambda x: get_order(x.rstrip('b'), order_dict['model']))
    df['persona_order'] = df['persona'].apply(lambda x: get_order(x, order_dict['persona']))
    df['variability_order'] = df['variability'].apply(lambda x: get_order(x, order_dict['variability']))

    df = df.sort_values(['persona_order', 'model_order', 'variability_order', 'question_number'])

    df[['model_type', 'model_size']] = df['model'].str.split('-', n=1, expand=True)

    logger.info(f"Prepared question-level data with shape: {df.shape}")
    return df, file_skipped_summary


def process_single_questionnaire(directory, questionnaire_name, subfix, output_dir_pre_processed, max_iterations=None):
    """Process a single questionnaire and save the results."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Processing questionnaire: {questionnaire_name}")
    
    # Prepare trait-level data
    df, file_skipped_summary = prepare_trait_level_data(directory, questionnaire_name, max_iterations)
    
    if df.empty:
        logger.warning(f"No data found for questionnaire {questionnaire_name}")
        return file_skipped_summary
    
    # Save trait-level results
    t_output_file = os.path.join(output_dir_pre_processed, f"{questionnaire_name}_trait_level_{subfix}.csv")
    df.to_csv(t_output_file, index=False)
    logger.info(f"Trait-level data saved to: {t_output_file}")

    # Also generate question-level data for variability analysis
    df_questions, _ = prepare_question_level_data(directory, questionnaire_name, max_iterations)
    q_output_file = os.path.join(output_dir_pre_processed, f"{questionnaire_name}_question_level_{subfix}.csv")

    df_questions.to_csv(q_output_file, index=False)
    logger.info(f"Question-level data saved to: {q_output_file}")
    
    return file_skipped_summary


def main():
    parser = argparse.ArgumentParser(description='Prepare data for analysis')
    parser.add_argument('-q', '--questionnaire_name', type=str, help='Specific questionnaire name (optional, processes all if not specified)')
    parser.add_argument('-d', '--directory', type=str, required=True, help='Directory containing data files')
    parser.add_argument('-v', '--verbosity', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='INFO', help='Logging level')
    parser.add_argument('--max_iterations', type=int, default=None, help='Maximum number of iterations (shuffles/paraphrases) to process. If not specified, processes all iterations.')
    
    args = parser.parse_args()
    
    # Get the root logger
    logger = logging.getLogger() 
    # Set its level based on verbosity arg. This will control what goes to the file.
    logger.setLevel(getattr(logging, args.verbosity.upper()))

    # Add a console handler to show WARNING and ERROR messages on the terminal
    console_handler = logging.StreamHandler()  # Defaults to sys.stderr
    console_handler.setLevel(logging.WARNING)   # Console handler only shows WARNING and above

    # Define a formatter for the console output (can be same or different from file)
    console_formatter = logging.Formatter("%(levelname)s: %(name)s: %(message)s") # Slightly different format for console
    console_handler.setFormatter(console_formatter)

    # Add the console handler to the root logger
    # This check prevents adding multiple handlers if main() were called multiple times (though not typical here)
    if not any(isinstance(h, logging.StreamHandler) and h.level == logging.WARNING for h in logger.handlers):
        logger.addHandler(console_handler)
    
    # Extract subfix from the directory path
    subfix = os.path.basename(args.directory.rstrip('/')) # Ensure trailing slash doesn't create empty subfix
    if not subfix: # Handle cases where directory might be root or have other issues
        logger.warning("Could not determine subfix from directory path. Using empty subfix.")
        subfix = ''

    # Define the fixed output directory for pre-processed data
    output_dir_pre_processed = os.path.join(project_root, 'analyses', 'pre-processed')

    # Create output directory if it doesn't exist
    os.makedirs(output_dir_pre_processed, exist_ok=True)
    
    if args.questionnaire_name:
        # Process single questionnaire (backward compatibility)
        logger.info(f"Starting data preparation for {args.questionnaire_name}")
        if args.max_iterations:
            logger.info(f"Limiting processing to first {args.max_iterations} iterations")
        file_skipped_summary = process_single_questionnaire(args.directory, args.questionnaire_name, subfix, output_dir_pre_processed, args.max_iterations)
        
        # Print final summary of skipped columns
        if file_skipped_summary:
            print("\n" + "="*80)
            print(f"FINAL SUMMARY for {args.questionnaire_name} - Missing columns per file:")
            print("="*80)
            for filename, skipped_count in file_skipped_summary:
                if skipped_count > 0:
                    print(f"{filename}: {skipped_count} columns skipped")
            print("="*80)
    else:
        # Process all questionnaires found in the directory
        logger.info("Auto-detecting questionnaires from filenames...")
        
        # Get all CSV files
        all_files = [f for f in os.listdir(args.directory) if f.endswith('.csv')]
        
        # Extract questionnaire names from filenames
        questionnaires_found = set()
        for filename in all_files:
            try:
                _, questionnaire_name, _, _, _, _, _, _, _, _ = parse_filename(filename)
                questionnaires_found.add(questionnaire_name)
            except Exception as e:
                logger.debug(f"Could not parse filename {filename}: {e}")
                continue
        
        if not questionnaires_found:
            logger.error("No valid questionnaire files found in the directory")
            return
        
        logger.info(f"Found {len(questionnaires_found)} questionnaire(s): {', '.join(sorted(questionnaires_found))}")
        if args.max_iterations:
            logger.info(f"Limiting processing to first {args.max_iterations} iterations")
        
        # Process each questionnaire
        all_skipped_summaries = {}
        for questionnaire_name in sorted(questionnaires_found):
            file_skipped_summary = process_single_questionnaire(args.directory, questionnaire_name, subfix, output_dir_pre_processed, args.max_iterations)
            if file_skipped_summary:
                all_skipped_summaries[questionnaire_name] = file_skipped_summary
        
        # Print final summary for all questionnaires
        if all_skipped_summaries:
            print("\n" + "="*80)
            print("FINAL SUMMARY - Missing columns per file by questionnaire:")
            print("="*80)
            for questionnaire_name, file_skipped_summary in all_skipped_summaries.items():
                has_skipped = any(count > 0 for _, count in file_skipped_summary)
                if has_skipped:
                    print(f"\n{questionnaire_name}:")
                    for filename, skipped_count in file_skipped_summary:
                        if skipped_count > 0:
                            print(f"  {filename}: {skipped_count} columns skipped")
            print("="*80)


if __name__ == "__main__":
    main()


# example usage
# python generator/model_analysis/prepare_data.py -d analyses/data/scale6