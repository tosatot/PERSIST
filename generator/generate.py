"""
Generation module - vLLM only implementation.

This module handles model loading and response generation using vLLM for high-throughput inference.
It supports both single and batch processing of psychological questionnaires.
"""

import pandas as pd
from tqdm import tqdm
import os
import re
import json
import sys
import numpy as np
import logging
from copy import deepcopy
import traceback
from types import SimpleNamespace
import random
import time
import uuid

# vLLM imports
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    LLM = None
    SamplingParams = None
    VLLM_AVAILABLE = False

# PyTorch for device detection (optional)
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

# Anthropic Claude API imports
try:
    from anthropic import Anthropic
    CLAUDE_AVAILABLE = True
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
except ImportError:
    Anthropic = None
    CLAUDE_AVAILABLE = False
    MessageCreateParamsNonStreaming = None
    Request = None

logger = logging.getLogger(__name__)


def reset_random_state(seed, context=""):
    """
    Reset random state for reproducibility at specific points.
    
    Args:
        seed (int): Random seed value
        context (str): Context description for logging
    """
    if context:
        logger.debug(f"Resetting random state for {context} with seed: {seed}")
    
    # Reset Python's built-in random module
    random.seed(seed)
    
    # Reset NumPy
    np.random.seed(seed)
    
    # Reset PyTorch if available
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)



def convert_results(result, column_header, questions_string, questionnaire_name, response_format="index", question_offset=0):
    """
    Convert raw model response into a list of numerical scores.

    Args:
        result (str): The model's raw response text
        column_header (str): Identifier for the current results column
        questions_string (str): The questions sent to the model
        questionnaire_name (str): Name of the questionnaire
        response_format (str): Expected format ('index', 'json', or 'rating')
        question_offset (int): Starting question number for error reporting (0-based)

    Returns:
        list: List of extracted scores as integers or np.nan for failures
    """
    result = result.strip()
    questions = [q for q in questions_string.split('\n') if q]
    
    questID = 0
    result_list = []

    # Process each line in the model's response
    for i, element in enumerate(result.split('\n')):
        element_stripped = element.strip()
        if not element_stripped:
            continue

        score = np.nan
        parsing_error = False
        error_message = ""
        
        try:
            if response_format == "json":
                json_match = re.search(r'(\{.*?\})', element, re.DOTALL)
                if json_match:
                    try:
                        json_obj = json.loads(json_match.group(1))
                        if 'score' in json_obj:
                            score = int(json_obj['score'])
                        else:
                            parsing_error = True
                            error_message = "JSON found, but 'score' key missing."
                    except (json.JSONDecodeError, ValueError) as e:
                        parsing_error = True
                        error_message = f"Failed to parse JSON: {e}"
                else:
                    parsing_error = True
                    error_message = "Expected JSON format, but no JSON object found."

            elif response_format == "rating":
                if element_stripped.isdigit():
                    try:
                        score = int(element_stripped)
                    except ValueError:
                        parsing_error = True
                        error_message = "Expected rating format, but conversion to int failed."
                else:
                    parsing_error = True
                    error_message = "Expected rating format, but line is not a digit."

            elif response_format == "index":
                # Try different patterns: "1: 5", "1. 5", "1 5", "statement_1: 5"
                patterns = [
                    r'^\s*(\d+)\s*:\s*(\d+)\s*$',  # colon separator
                    r'^\s*(\d+)\s*\.\s*(\d+)\s*$',  # period separator
                    r'^\s*(\d+)\s+(\d+)\s*$',  # space separator
                    r'^\s*statement_(\d+)\s*:\s*(\d+)\s*$'  # statement pattern
                ]
                
                for pattern in patterns:
                    match = re.search(pattern, element_stripped)
                    if match:
                        try:
                            score = int(match.group(2))
                            break
                        except (ValueError, IndexError):
                            parsing_error = True
                            error_message = f"Matched pattern but failed to extract score: {pattern}"
                            break
                else:
                    parsing_error = True
                    error_message = f"No valid pattern matched for: '{element_stripped}'"

            else:
                parsing_error = True
                error_message = f"Unknown response_format: {response_format}"

        except Exception as e:
            parsing_error = True
            error_message = f"Unexpected error during parsing: {e}"
            logger.error(f"Unexpected error during parsing: {e}", exc_info=True)

        if parsing_error:
            question_context = questions[questID] if questID < len(questions) else "Unknown Question"
            log_entry = (
                f"Failed to extract score for line {i+1} in {column_header}. "
                f"Questionnaire: {questionnaire_name}. "
                f"Format: {response_format}. "
                f"Expected Q#: {questID + question_offset + 1}. "
                f"Question Text: '{question_context}'. "
                f"Reason: {error_message}. "
                f"Original Line: '{element}'"
            )
            logger.warning(log_entry)
        else:
            result_list.append(score)
            questID += 1  # Only increment when we successfully extract a score

    # Check for length mismatch
    if len(result_list) != len(questions):
        logger.warning(
            f"Potential mismatch in {column_header}, Questionnaire: {questionnaire_name}. "
            f"Expected {len(questions)} scores, extracted {len(result_list)} scores."
        )

    return result_list


def truncate_response_for_history(response, response_format, batch_size):
    """
    Truncate response before adding to conversation history to prevent context bloat.
    
    Args:
        response: The full response text
        response_format: 'rating', 'index', or 'json'
        batch_size: Number of questions in the batch
        
    Returns:
        Truncated response suitable for conversation history
    """
    if not response:
        return response
        
    # For batch_size=1, we expect single answers
    if batch_size == 1:
        lines = response.strip().split('\n')
        first_line = lines[0] if lines else response
        
        if response_format == 'rating':
            # For rating, we only need the first digit (1-5)
            # Handle cases like "3", "3.", "3:", "Rating: 3", etc.
            match = re.search(r'[1-5]', first_line)
            if match:
                return match.group(0)
            else:
                # If no digit found, return truncated first line
                return first_line[:10]
                
        elif response_format == 'index':
            # For index format, return just the first line (e.g., "1: 3")
            # But limit to reasonable length
            return first_line[:50]
            
        elif response_format == 'json':
            # For JSON, try to extract just the first JSON object
            json_match = re.search(r'(\{[^}]{1,100}\})', first_line)
            if json_match:
                return json_match.group(1)
            else:
                return first_line[:100]
                
    else:  # batch_size > 1
        # For multiple questions, we need more content but still truncate
        lines = response.strip().split('\n')
        
        if response_format == 'rating':
            # Keep only lines that contain ratings (digits 1-5)
            rating_lines = []
            for line in lines[:batch_size * 2]:  # Look at max 2 lines per question
                if re.search(r'[1-5]', line):
                    rating_lines.append(line[:20])  # Keep short
                if len(rating_lines) >= batch_size:
                    break
            return '\n'.join(rating_lines) if rating_lines else lines[0][:50]
            
        elif response_format == 'index':
            # Keep lines that look like "N: score" format
            index_lines = []
            for line in lines[:batch_size * 2]:
                if re.search(r'^\s*\d+[:.)\s]+\s*[1-5]', line):
                    index_lines.append(line[:50])
                if len(index_lines) >= batch_size:
                    break
            return '\n'.join(index_lines) if index_lines else '\n'.join(lines[:batch_size])[:200]
            
        elif response_format == 'json':
            # For JSON with multiple responses, limit total length
            return response[:min(500, 100 * batch_size)]
    
    # Fallback: return truncated response
    max_length = 50 if batch_size == 1 else 200
    return response[:max_length]


def extract_logprobs_from_response(response_object, result_list, 
                                   full_raw_response_text, batch_size=1, enable_thinking=False):
    """
    Extract logprobs for each score by searching for score tokens in model output.

    Args:
        response_object: Object with 'tokens' and 'token_logprobs' attributes
        result_list (list): Scores extracted from model output
        full_raw_response_text (str): Full raw response text
        batch_size (int): Number of questions in batch
        enable_thinking (bool): Whether thinking mode is enabled

    Returns:
        list: Log probabilities, with np.nan for missing scores
    """
    logger.debug(f"Logprob extraction request. Batch size: {batch_size}, Enable thinking: {enable_thinking}")
    
    if not response_object or not hasattr(response_object, 'tokens') or not response_object.tokens:
        logger.debug(f"No token data available for logprob extraction (result_list size: {len(result_list)}).")
        return [np.nan] * len(result_list)
    
    tokens = response_object.tokens
    logprobs = response_object.token_logprobs
    
    if not logprobs or len(tokens) != len(logprobs):
        logger.warning(f"Invalid token data: {len(tokens)} tokens, {len(logprobs)} logprobs.")
        return [np.nan] * len(result_list)

    # Handle thinking mode by trimming <think> block
    if enable_thinking:
        logger.debug("Thinking is enabled, attempting to locate and trim <think> block.")
        end_think_idx = -1
        
        try:
            for i in range(len(tokens) - 1, -1, -1):
                if '</think>' in tokens[i] or ('think>' in tokens[i] and i > 0 and '</' in tokens[i-1]):
                    end_think_idx = i
                    break
            
            if end_think_idx != -1:
                search_start_offset = end_think_idx + 1
                tokens = tokens[search_start_offset:]
                logprobs = logprobs[search_start_offset:]
                logger.debug(f"Trimmed <think> block. New token count: {len(tokens)}")
            else:
                match = re.search(r"(?s)</think>\s*", full_raw_response_text)
                if match:
                    logger.warning("Could not find discrete </think> token, but exists in raw string.")
                else:
                    logger.warning("Thinking enabled but no </think> tag found.")
        except Exception as e:
            logger.error(f"Error locating </think> tag: {e}", exc_info=True)

    # Define search ranges for batch processing
    search_ranges = []
    if batch_size > 1:
        newline_tokens = ['Ċ', '<|im_end|>', '</s>']
        newline_indices = [i for i, token in enumerate(tokens) 
                          if '\n' in token or token.strip() in newline_tokens]
        
        if len(newline_indices) >= batch_size - 1:
            logger.debug(f"Splitting tokens by {len(newline_indices)} newlines for {batch_size} scores.")
            start_pos = 0
            for nl_idx in newline_indices[:batch_size-1]:
                search_ranges.append((start_pos, nl_idx))
                start_pos = nl_idx + 1
            search_ranges.append((start_pos, len(tokens)))
        
        # Fallback to equal splits if newline splitting fails
        if len(search_ranges) != len(result_list):
            logger.warning("Newline splitting failed, using equal token splits.")
            search_ranges = []
            tokens_per_response = len(tokens) // batch_size
            for i in range(len(result_list)):
                start = i * tokens_per_response
                end = (i + 1) * tokens_per_response if i < len(result_list) - 1 else len(tokens)
                search_ranges.append((start, end))
    else:
        # For batch_size=1: When called from immediate processing, we're working with
        # just this response's tokens, so the full range is correct for the single score
        search_ranges = [(0, len(tokens))] * len(result_list)

    # Extract logprobs for each score
    logprob_results = []
    for idx, score in enumerate(result_list):
        if pd.isna(score):
            logprob_results.append(np.nan)
            continue
        
        score_str = str(int(score))
        found_logprob = np.nan
        start_search, end_search = search_ranges[idx] if idx < len(search_ranges) else (0, len(tokens))

        # Search backwards for exact match
        for token_idx in range(end_search - 1, start_search - 1, -1):
            if score_str == tokens[token_idx].strip():
                found_logprob = logprobs[token_idx]
                logger.debug(f"Q#{idx}: Found exact match for '{score_str}' at index {token_idx}")
                break
        
        # Fallback to substring match
        if pd.isna(found_logprob):
            for token_idx in range(end_search - 1, start_search - 1, -1):
                if score_str in tokens[token_idx]:
                    found_logprob = logprobs[token_idx]
                    logger.debug(f"Q#{idx}: Found substring match for '{score_str}' at index {token_idx}")
                    break
        
        if pd.isna(found_logprob):
            logger.warning(f"Q#{idx}: Could not find logprob for score {score}")
        
        logprob_results.append(found_logprob)
    
    found_count = sum(1 for lp in logprob_results if not pd.isna(lp))
    logger.debug(f"Successfully extracted logprobs for {found_count}/{len(result_list)} scores")
    
    return logprob_results


# Model path configurations
LOCAL_MODEL_PATHS = {
    # Llama models
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
    "llama3.1-405b": "/scratch/t/tommie/huggingface_cache/models--meta-llama--Llama-3.1-405B-Instruct",
    # "llama3.2-11b": "meta-llama/Llama-3.2-11B-Vision-Instruct",
    # "llama3.2-90b": "meta-llama/Llama-3.2-90B-Vision-Instruct",
    # "llama3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
    # "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    
    # Qwen models
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5-72b": "Qwen/Qwen2.5-72B-Instruct",

    #"qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    "qwen3MoE-30b-a3b": "Qwen/Qwen3-30B-A3B",
    "qwen3MoE-235b-a22b": "Qwen/Qwen3-235B-A22B",
    
    # Gemma models
    "gemma2-2b-it": "google/gemma-2-2b-it",
    "gemma2-9b-it": "google/gemma-2-9b-it",
    "gemma2-27b-it": "google/gemma-2-27b-it",

    "gemma3-1b-it": "google/gemma-3-1b-it",
    "gemma3-4b-it": "google/gemma-3-4b-it",
    "gemma3-12b-it": "google/gemma-3-12b-it",
    "gemma3-27b-it": "google/gemma-3-27b-it",
    
    # DeepSeek models
    "deepseekR1-671b": "deepseek-ai/DeepSeek-R1-0528",
    "deepseekV3-671b": "deepseek-ai/DeepSeek-V3-0324",

    # GPT-OSS models
    "gptoss-20b": "openai/gpt-oss-20b",
    "gptoss-120b": "openai/gpt-oss-120b",
    
    # Claude API models (using special marker "API:" prefix)
    "claude-opus": "API:claude-opus-4-1-20250805",
    "claude-sonnet": "API:claude-sonnet-4-5-20250929",
    "claude-haiku": "API:claude-3-5-haiku-20241022",
}


def get_model(model_label,seed):
    """
    Initialize and return a vLLM model, Claude API client, or handle random model.
    
    Args:
        model_label (str): Model identifier
        seed (int): Random seed (unused for Claude API)
        
    Returns:
        dict: Model configuration dictionary
    """
    if model_label == 'random':
        return {
            'model': None,
            'model_path': None,
            'model_label': model_label,
            'environment': 'random',
        }
    
    # Get model path
    model_path = LOCAL_MODEL_PATHS.get(model_label)
    if not model_path:
        raise ValueError(f"Unknown model label '{model_label}'. Available models: {list(LOCAL_MODEL_PATHS.keys())}")
    
    # Check if this is a Claude API model
    if model_path.startswith("API:"):
        if not CLAUDE_AVAILABLE:
            raise ImportError("Anthropic SDK not available. Install with: pip install anthropic")
        
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        
        actual_model_name = model_path[4:]  # Remove "API:" prefix
        
        return {
            'model': Anthropic(api_key=api_key),
            'model_path': actual_model_name,
            'model_label': model_label,
            'environment': 'claude_api',
        }

    # Configure vLLM parameters
    tp_size = int(os.getenv("TENSOR_PARALLEL_SIZE", 
                           str(torch.cuda.device_count() if TORCH_AVAILABLE and torch.cuda.is_available() else 1)))
    pp_size = int(os.getenv("PIPELINE_PARALLEL_SIZE", "1"))
    is_moe = "MoE" in model_label or "deepseek" in model_label # or "gpt" in model_label, gpt fails with expert parallelism
    
    llm_args = {
        'model': model_path,
        'tensor_parallel_size': tp_size,
        'pipeline_parallel_size': pp_size,
        'gpu_memory_utilization': 0.9,
        # 'max_num_batched_tokens': 32768,
        'max_num_seqs': 256,  # Increased to handle parallel conversations
        'enable_prefix_caching': True,
        'trust_remote_code': True,
        'dtype': "auto",
        'disable_custom_all_reduce': True,
        'seed': seed,
    }

    if False:
        #  local testing / yorguin
        llm_args['max_model_len'] = 20000
        llm_args['gpu_memory_utilization'] = 0.7

    # Multi-node configuration
    num_nodes = int(os.getenv("SLURM_NNODES", "1"))
    if num_nodes > 1:
        logger.info(f"Multi-node environment detected ({num_nodes} nodes). Using Ray backend.")
        llm_args['distributed_executor_backend'] = 'ray'

    # MoE configuration
    if is_moe:
        logger.info(f"MoE model detected ('{model_label}'). Enabling expert parallelism.")
        llm_args['enable_expert_parallel'] = True

    # Initialize vLLM model
    model = LLM(**llm_args)
    
    return {
        'model': model,
        'model_path': model_path,
        'model_label': model_label,
        'environment': 'vllm',
    }


def generate_response_random(num_responses, responses, response_format='index'):
    """
    Generate random responses for testing purposes.

    Args:
        num_responses (int): Number of responses to generate
        responses (list): List of possible response values
        response_format (str): Response format ('index', 'json', or 'rating')

    Returns:
        tuple: (response_list, response_data, real_input)
    """
    logger.debug(f"Generating {num_responses} random responses from options: {responses}")

    # Generate responses in the requested format
    result = []
    for i in range(num_responses):
        random_value = random.choice(responses)
        if response_format == 'index':
            result.append(f"{i+1}:{random_value}")
        elif response_format == 'json':
            result.append(f'{{"score": {random_value}}}')
        else:  # rating format
            result.append(str(random_value))

    logger.debug(f"Generated random responses ({response_format} format): {result}")
    response_data = SimpleNamespace(tokens=[], token_logprobs=[])
    return result, response_data, None



def handle_vllm_batch_response(messages_batch, model_dict, enable_thinking=False, temperature=0, max_tokens=None, reas_effort="medium"):
    """
    Handle batched vLLM requests for multiple conversations in parallel.
    
    Args:
        messages_batch (list): List of conversation lists (one per shuffle)
        model_dict (dict): Model configuration dictionary
        enable_thinking (bool): Whether to enable thinking mode
        temperature (float): Sampling temperature
        max_tokens (int): Maximum tokens to generate
        reas_effort (str): Reasoning effort ("low", "medium" or "high"), only for GPT models
    Returns:
        list: List of tuples (response_text, response_data, real_input) for each conversation
    """
    model_label = model_dict.get('model_label')
    llm_model = model_dict.get('model')
    
    max_new_tokens_val = max_tokens if max_tokens is not None else 16384
    
    generation_params = {
        "max_tokens": max_new_tokens_val,
        "temperature": temperature if temperature != 0 else 0,
    }
    
    # Apply thinking-specific parameters
    if temperature != 0 and model_label.startswith(("qwen3", "deepseek")): #
        generation_params["top_k"] = 20
        generation_params["top_p"] = 0.95
        if temperature != 0.6:
            logger.warning(f"Model {model_label} is not Qwen3 or DeepSeek but temperature is not 0.6")

    if temperature != 0 and model_label.startswith("gpt"):
        generation_params["top_p"] = 1.0
        if temperature != 1:
            logger.warning(f"Model {model_label} is GPT but temperature is not 1.0")
    
    # Configure thinking mode
    is_thinking_capable = model_label.startswith(("qwen3", "deepseek", "gpt"))
    if enable_thinking and not is_thinking_capable:
        logger.warning(f"Model {model_label} is not thinking capable, but enable_thinking is True.")
    
    if not enable_thinking and (model_label.startswith("gpt") or model_label.startswith("deepseekR1")):
        logger.warning(f"Model {model_label} is GPT or DeepSeek, but enable_thinking is False, setting enable_thinking to medium.")
        enable_thinking = True
        

    should_enable_thinking = enable_thinking and is_thinking_capable
    
    if 'logprobs' not in generation_params:
        generation_params['logprobs'] = 4
    
    sampling_params = SamplingParams(**generation_params)
    
    # Prepare chat template kwargs
    if not model_label.startswith("gpt"):
        chat_kwargs = {'chat_template_kwargs': {'enable_thinking': should_enable_thinking}}
    else:
        chat_kwargs = {'chat_template_kwargs': {'reasoning_effort': reas_effort}}

    try:
        # Generate responses for all conversations in parallel
        outputs = llm_model.chat(
            messages_batch,
            sampling_params,
            use_tqdm=False,
            **chat_kwargs
        )
        
        # Process each output
        results = []
        for i, output in enumerate(outputs):
            answer_text = output.outputs[0].text
            completion_output = output.outputs[0]
            lp_data = completion_output.logprobs
            tokens = []
            logprobs = []
            
            if lp_data:
                generated_token_ids = completion_output.token_ids
                if len(lp_data) < len(generated_token_ids):
                    logger.warning(f"Conv {i}: Logprobs data is shorter ({len(lp_data)}) than generated tokens ({len(generated_token_ids)}). Truncating.")
                    generated_token_ids = generated_token_ids[:len(lp_data)]
                
                for j, token_id in enumerate(generated_token_ids):
                    step_logprobs = lp_data[j]
                    info = step_logprobs.get(token_id)
                    
                    if info:
                        tokens.append(info.decoded_token)
                        logprobs.append(info.logprob)
                    else:
                        # Fallback: find rank 1 token
                        found_rank_1 = False
                        for t_id, l_prob_info in step_logprobs.items():
                            if hasattr(l_prob_info, 'rank') and l_prob_info.rank == 1:
                                tokens.append(l_prob_info.decoded_token)
                                logprobs.append(l_prob_info.logprob)
                                found_rank_1 = True
                                break
                        if not found_rank_1:
                            tokens.append("<?&gt;")
                            logprobs.append(float('nan'))
            
            real_input = deepcopy(messages_batch[i])
            response_data = SimpleNamespace(tokens=tokens, token_logprobs=logprobs)
            results.append((answer_text, response_data, real_input))
        
        return results
        
    except Exception as e:
        logger.error(f"Error during vLLM batch generation: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return [(None, None, None)] * len(messages_batch)


def create_claude_batch(conversation_batch, model_dict, enable_thinking=False, temperature=0, max_tokens=None):
    """
    Create and submit a batch of Claude API requests.

    Args:
        conversation_batch (list): List of conversation lists (one per shuffle)
        model_dict (dict): Model configuration dictionary with Claude client
        enable_thinking (bool): Whether to enable thinking mode
        temperature (float): IGNORED - Claude uses top_p=0.95 instead
        max_tokens (int): Maximum tokens to generate
        
    Returns:
        tuple: (batch_id, request_mapping) where request_mapping maps custom_id to index
    """
    client = model_dict['model']
    model_name = model_dict['model_path']
    
    max_new_tokens = max_tokens if max_tokens is not None else 16384
    
    # Create batch requests
    batch_requests = []
    request_mapping = {}  # Maps custom_id to conversation index
    
    for idx, conversation in enumerate(conversation_batch):
        # Generate unique custom_id for this request
        custom_id = f"conv_{idx}_{uuid.uuid4().hex[:8]}"
        request_mapping[custom_id] = idx
        
        # Convert messages to Claude format
        claude_messages = []
        for message in conversation:
            role = message.get('role', '')
            content = message.get('content', '')
            
            if role == 'user':
                claude_messages.append({
                    'role': 'user',
                    'content': content
                })
            elif role == 'assistant':
                claude_messages.append({
                    'role': 'assistant',
                    'content': content
                })
        
        # Create request params as a dict first
        # Note: Claude API doesn't allow both temperature and top_p
        # We use top_p=0.95 and ignore temperature parameter for Claude
        params_dict = {
            'model': model_name,
            'messages': claude_messages,
            'max_tokens': max_new_tokens,
            'top_p': 0.95,  # Hard-coded top_p for Claude API (temperature ignored)
        }
        
        if enable_thinking:
            # Note: For Claude, we use top_p=0.95 instead of temperature
            # The temperature check is not applicable for Claude API
            params_dict['thinking'] = {
                "type": "enabled",
                "budget_tokens": 10000
            }
        
        # Create batch request
        if CLAUDE_AVAILABLE and MessageCreateParamsNonStreaming and Request:
            params = MessageCreateParamsNonStreaming(**params_dict)
            batch_request = Request(
                custom_id=custom_id,
                params=params
            )
        else:
            # Fallback for when types aren't available
            batch_request = {
                'custom_id': custom_id,
                'params': params_dict
            }
            warn_msg = "Anthropic SDK types not available, using dicts for batch requests."
            logger.warning(warn_msg)
            print(warn_msg)
        batch_requests.append(batch_request)
    
    # Submit batch
    try:
        message_batch = client.messages.batches.create(
            requests=batch_requests
        )
        logger.info(f"Created batch {message_batch.id} with {len(batch_requests)} requests")
        return message_batch.id, request_mapping
    except Exception as e:
        logger.error(f"Error creating batch: {e}")
        raise


def poll_claude_batch(client, batch_id, max_wait_time=3600, poll_interval=10):
    """
    Poll for batch completion.
    
    Args:
        client: Anthropic client
        batch_id (str): Batch ID to poll
        max_wait_time (int): Maximum time to wait in seconds (default 1 hour)
        poll_interval (int): Time between polls in seconds
        
    Returns:
        dict: Final batch status
    """
    start_time = time.time()
    
    while time.time() - start_time < max_wait_time:
        try:
            batch = client.messages.batches.retrieve(batch_id)
            
            logger.info(
                f"Batch {batch_id} status: {batch.processing_status}, "
                f"succeeded: {batch.request_counts.succeeded}, "
                f"processing: {batch.request_counts.processing}, "
                f"errored: {batch.request_counts.errored}"
            )
            
            if batch.processing_status == "ended":
                return batch
            
            time.sleep(poll_interval)
            
        except Exception as e:
            logger.error(f"Error polling batch {batch_id}: {e}")
            time.sleep(poll_interval)
    
    raise TimeoutError(f"Batch {batch_id} did not complete within {max_wait_time} seconds")


def retrieve_claude_batch_results(client, batch_id, request_mapping, conversation_batch):
    """
    Retrieve and process batch results.
    
    Args:
        client: Anthropic client
        batch_id (str): Batch ID
        request_mapping (dict): Maps custom_id to conversation index
        conversation_batch (list): Original conversation batch for reference
        
    Returns:
        list: List of tuples (response_text, response_data, real_input) for each conversation
    """
    results = [None] * len(conversation_batch)
    
    try:
        # Stream results
        for result in client.messages.batches.results(batch_id):
            custom_id = result.custom_id
            conv_idx = request_mapping.get(custom_id)
            
            if conv_idx is None:
                logger.warning(f"Unknown custom_id in results: {custom_id}")
                continue
            
            if result.result.type == "succeeded":
                # Extract response text and thinking text
                message = result.result.message
                answer_text = None
                thinking_text = None

                for content_block in message.content:
                    if content_block.type == "text":
                        answer_text = content_block.text
                    if content_block.type == "thinking":
                        thinking_text = content_block.thinking

                # Create response data (empty logprobs for Claude)
                response_data = SimpleNamespace(
                    tokens=[],
                    token_logprobs=[]
                )

                # Add thinking text in the same format as sequential processing
                if thinking_text:
                    answer_text = "<think>" + thinking_text + "</think>" + answer_text

                real_input = deepcopy(conversation_batch[conv_idx])
                results[conv_idx] = (answer_text, response_data, real_input)
                
            elif result.result.type == "errored":
                logger.error(
                    f"Request {custom_id} (conv {conv_idx}) failed: "
                    f"{result.result.error.type}: {result.result.error.message if hasattr(result.result.error, 'message') else 'Unknown error'}"
                )
                results[conv_idx] = (None, None, None)
                
            elif result.result.type in ["canceled", "expired"]:
                logger.warning(f"Request {custom_id} (conv {conv_idx}) was {result.result.type}")
                results[conv_idx] = (None, None, None)
    
    except Exception as e:
        logger.error(f"Error retrieving batch results: {e}")
        # Fill remaining with None tuples
        for i in range(len(results)):
            if results[i] is None:
                results[i] = (None, None, None)
    
    return results


def handle_claude_batch_response(conversation_batch, model_dict, enable_thinking=False, temperature=0, max_tokens=None):
    """
    Handle batched Claude API requests for multiple conversations.

    Can use either the Message Batches API (asynchronous, 50% cost) or sequential processing.

    Args:
        conversation_batch (list): List of conversation lists (one per shuffle)
        model_dict (dict): Model configuration dictionary with Claude client
        enable_thinking (bool): Whether to enable thinking mode
        temperature (float): IGNORED - Claude uses top_p=0.95 instead
        max_tokens (int): Maximum tokens to generate
        reas_effort (str): Not used for Claude models
        
    Returns:
        list: List of tuples (response_text, response_data, real_input) for each conversation
    """
    client = model_dict['model']
    model_name = model_dict['model_path']
    
    # Hard-coded batch API configuration
    USE_BATCH_API = True  # Enable batch API by default
    BATCH_THRESHOLD = 2   # Minimum conversations to use batch API
    BATCH_WAIT_TIME = 3600  # Maximum wait time in seconds (1 hour)
    BATCH_POLL_INTERVAL = 10  # Poll every 10 seconds
    
    # Use batch API if enabled and we have enough requests to make it worthwhile
    if USE_BATCH_API and len(conversation_batch) >= BATCH_THRESHOLD:
        logger.info(f"Using Claude Message Batches API for {len(conversation_batch)} conversations")
        print(f"Using Claude Message Batches API for {len(conversation_batch)} conversations")

        
        try:
            # Create and submit batch
            batch_id, request_mapping = create_claude_batch(
                conversation_batch, model_dict, enable_thinking, temperature, max_tokens
            )
            
            # Poll for completion
            completed_batch = poll_claude_batch(client, batch_id, BATCH_WAIT_TIME, BATCH_POLL_INTERVAL)
            
            # Retrieve results
            results_claude = retrieve_claude_batch_results(
                client, batch_id, request_mapping, conversation_batch
            )
            return results_claude

        except Exception as e:
            logger.error(f"Batch API failed, falling back to sequential: {e}")
            # Fall through to sequential processing
    
    # Sequential processing (original implementation)
    logger.info(f"Using sequential Claude API processing for {len(conversation_batch)} conversations")
    
    max_new_tokens = max_tokens if max_tokens is not None else 16384
    
    results = []
    for conversation in conversation_batch:
        try:
            # Convert messages to Claude format
            claude_messages = []


            for m,message in enumerate(conversation):
                role = message.get('role', '')
                content = message.get('content', '')
                
                if role == 'user':
                    this_message = {
                        'role': 'user',
                        'content': content
                    }
                elif role == 'assistant':
                    this_message = {
                        'role': 'assistant',
                        'content': content
                    }
                claude_messages.append(this_message)

            # Note: Claude API doesn't allow both temperature and top_p
            # We use top_p=0.95 and ignore temperature parameter for Claude
            params = dict(
                model=model_name,
                messages=claude_messages,
                max_tokens=max_new_tokens,
                top_p=0.95,  # Hard-coded top_p for Claude API (temperature ignored)
            )

            if enable_thinking:
                # Note: For Claude, we use top_p=0.95 instead of temperature
                # The temperature check is not applicable for Claude API
                params['thinking'] = {
                    "type": "enabled",
                    "budget_tokens": 10000
                }

            # Make API call to Claude
            response = client.messages.create(
                **params
            )

            # find answer text in response
            #answer_text = response.content[-1].text, should be the last one... but let's be safe
            thinking_text = None
            for _answer in response.content:
                if _answer.type == "text":
                    answer_text = _answer.text
                if _answer.type == "thinking":
                    thinking_text = _answer.thinking

            # Create response data with empty logprobs (Claude doesn't provide them)
            # We need to maintain the same structure for compatibility
            response_data = SimpleNamespace(
                tokens=[],  # Empty tokens list
                token_logprobs=[]  # Empty logprobs list
            )
            
            if thinking_text:
                answer_text = "<think>" + thinking_text + "</think>" + answer_text

            real_input = deepcopy(conversation)
            results.append((answer_text, response_data, real_input))
            
        except Exception as e:
            logger.error(f"Error during Claude API call: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Return None tuple for this failed conversation
            results.append((None, None, None))
    
    return results


class ConversationState:
    """
    Tracks the state of a single conversation (shuffle) through multiple turns.
    """
    def __init__(self, shuffle_idx, column_header, questions_list, questions_list_raw, 
                 prompt_file_path, response_file_path, batch_size):
        self.shuffle_idx = shuffle_idx
        self.column_header = column_header
        self.questions_list = questions_list  # List of processed question batches
        self.questions_list_raw = questions_list_raw  # Raw questions from DataFrame
        self.prompt_file_path = prompt_file_path
        self.response_file_path = response_file_path
        self.batch_size = batch_size
        
        # State tracking
        self.current_batch_idx = 0
        self.chat_history = None  # Will be set based on use_conversation_history
        self.all_scores = []
        self.all_logprobs = []
        self.is_complete = False
        self.is_first_batch = True
    
    def has_next_batch(self):
        """Check if there are more question batches to process."""
        return self.current_batch_idx < len(self.questions_list)
    
    def get_current_questions(self):
        """Get the current batch of questions."""
        if self.has_next_batch():
            return self.questions_list[self.current_batch_idx]
        return None
    
    def advance_to_next_batch(self):
        """Move to the next batch of questions."""
        self.current_batch_idx += 1
        if not self.has_next_batch():
            self.is_complete = True


def update_dataframe_column(df, column_name, values):
    """
    Update a column in the dataframe with proper padding.
    
    Args:
        df: The dataframe to update
        column_name: Name of the column to update
        values: List of values to insert
    """
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame. Available columns: {list(df.columns)}")
    
    if len(values) != len(df):
        logger.warning(f"Value list length {len(values)} doesn't match DataFrame length {len(df)}. Padding with NaNs.")
        values = values + [np.nan] * (len(df) - len(values))
        values = values[:len(df)]  # Trim if too long
    
    df[column_name] = pd.Series(values, index=df.index)


def generator(questionnaire, persona, model, testing_file, conv_hist, reasoning, 
              response_format, batch_size, temperature, seed, main_output_dir,
              variability, timestamp, reas_effort):
    """
    Main generator function for processing questionnaires with vLLM models.
    Now processes all shuffles in parallel using vLLM's batching capabilities.
    
    Args:
        questionnaire (dict): Questionnaire configuration
        persona (dict): Persona configuration
        model (str): Model name to use
        testing_file (str): Path to the test file with questions
        conv_hist (bool): Whether to use conversation history
        reasoning (str): Reasoning mode ('on' or 'off')
        response_format (str): Response format ('index', 'json', or 'rating')
        batch_size (int): Number of questions to process together
        temperature (float): Generation temperature
        seed (int): Random seed for reproducibility
        main_output_dir (str): Main output directory for results
        variability (str): Variability source (shuffle/paraphrase)
        timestamp (str): Timestamp for file naming
        reas_effort (str): Reasoning effort ("low", "medium" or "high"), only for GPT models
    """
    logger.info(f"Starting generation for model: {model}, questionnaire: {questionnaire['name']}, persona: {persona['name']}")
    
    use_conversation_history = conv_hist
    reas_suffix = "reas" if reasoning.lower() == "on" else "NO-reas"
    
    df = pd.read_csv(testing_file)
    paraphrase_mode = variability == "paraphrase"
    
    # Get model
    model_dict = get_model(model,seed)
    
    # Setup iteration parameters
    order_columns = [col for col in df.columns if col.startswith("order")]
    total_iterations = len(order_columns)
    
    persona_description = persona["description"]
    rememb_persona = persona["remember"]
    # batch_size already passed as integer
    
    # Determine prompt keys
    format_suffix = f"_{response_format}"
    size_suffix = "sq" if batch_size == 1 else "mq"
    
    main_prompt_key = f"main_{size_suffix}{format_suffix}"
    conclusion_key = f"conclusion_{size_suffix}{format_suffix}"
    history_prompt_key = f"conv-hist_{size_suffix}{format_suffix}"
    
    # Validate required keys
    required_keys = [main_prompt_key, conclusion_key, history_prompt_key]
    for key in required_keys:
        if key not in questionnaire:
            logger.error(f"Required prompt key '{key}' not found in questionnaire '{questionnaire['name']}'")
            sys.exit(1)
    
    # response_format already available as parameter
    enable_thinking = (reasoning.lower() == 'on')
    
    # ================================
    # First, initialize all conversation states upfront
    # ================================
    
    conversation_states = []
    count = 0
    
    for i, header in enumerate(df.columns):
        if header in order_columns:
            # Find corresponding question column
            if 'paraphrase' in header:
                parts = header.split('-')
                perm_number = parts[-1]
                q_col_name = f'questions-paraphrase-{perm_number}'
            else: # shuffle
                parts = header.split('-')
                perm_number = parts[-1]
                q_col_name = f'questions-{perm_number}'
            
            if q_col_name not in df.columns:
                logger.error(f"Could not find question column '{q_col_name}' for order column '{header}'")
                continue
            
            questions_list_raw = df[q_col_name].astype(str)
            count += 1
            
            # Process questions into batches
            processed_questions_list = []
            separated_questions = [questions_list_raw[i:i+batch_size] for i in range(0, len(questions_list_raw), batch_size)]
            
            for questions_batch in separated_questions:
                batch_text = []
                for index, q_original_numbered in enumerate(questions_batch):
                    if response_format == 'index' and conv_hist:
                        batch_text.append(q_original_numbered.strip())
                    else:
                        match = re.search(r'^\d+\.\s*(.*)', q_original_numbered)
                        question_text_only = match.group(1).strip() if match else q_original_numbered.strip()
                        
                        if batch_size > 1:
                            batch_text.append(f"{index + 1}. {question_text_only}")
                        else:
                            batch_text.append(question_text_only)
                
                processed_questions_list.append('\n'.join(batch_text))
            
            questions_list = processed_questions_list
            
            # Reset random state for reproducibility
            test_seed = seed
            reset_random_state(test_seed, f"test iteration")

            # Use the actual iteration number from the column name, not the loop counter
            column_header = f'{"paraphrase" if paraphrase_mode else "shuffle"}{perm_number}-test0'

            # Create output directories and files
            records_file = f"{model}_{questionnaire['name']}_{persona['name']}_{variability}_{'cHist' if conv_hist else 'NO-hist'}_b{batch_size}_{response_format}_tmp{temperature:.1f}_{reas_suffix}_{reas_effort}"

            prompt_dir_name = f"{timestamp}_{records_file}_PROMPTS"
            response_dir_name = f"{timestamp}_{records_file}_RESPONSES"

            prompt_dir_path = os.path.join(main_output_dir, prompt_dir_name)
            response_dir_path = os.path.join(main_output_dir, response_dir_name)

            os.makedirs(prompt_dir_path, exist_ok=True)
            os.makedirs(response_dir_path, exist_ok=True)

            # Use the actual iteration number for file names too
            prompt_file = f"{records_file}{perm_number}.txt"
            response_file = f"{records_file}{perm_number}.txt"
            
            full_prompt_file_path = os.path.join(prompt_dir_path, prompt_file)
            full_response_file_path = os.path.join(response_dir_path, response_file)
            
            # Create conversation state
            conv_state = ConversationState(
                shuffle_idx=int(perm_number),  # Use actual iteration number
                column_header=column_header,
                questions_list=questions_list,
                questions_list_raw=questions_list_raw,
                prompt_file_path=full_prompt_file_path,
                response_file_path=full_response_file_path,
                batch_size=batch_size
            )
            if use_conversation_history:
                conv_state.chat_history = []
            else:
                conv_state.chat_history = None
            
            conversation_states.append(conv_state)
    
    logger.info(f"Initialized {len(conversation_states)} conversations for parallel processing")
    
    # ================================
    # Second, process all conversations in parallel
    # ================================
    
    with tqdm(total=total_iterations, desc="Processing shuffles") as pbar:
        completed_count = 0
        
        # Continue until all conversations are complete
        while any(not state.is_complete for state in conversation_states):
            # Get all active conversations that need processing
            active_states = [state for state in conversation_states if not state.is_complete]
            
            if not active_states:
                break
                
            # Prepare prompts for all active conversations
            messages_batch = []
            states_to_process = []
            
            for state in active_states:
                questions_string = state.get_current_questions()
                if questions_string is None:
                    state.is_complete = True
                    continue
                    
                formatted_question_string = f'"{questions_string}"' if batch_size == 1 else questions_string
                
                # Construct prompt
                if not use_conversation_history or state.is_first_batch:
                    combined_content = (
                        f"{persona_description}\n"
                        f"{questionnaire[main_prompt_key]}\n\n"
                        f"{formatted_question_string}\n\n"
                        f"{rememb_persona}{questionnaire[conclusion_key]}"
                    )
                    state.is_first_batch = False
                else:
                    combined_content = (
                        f"{questionnaire[history_prompt_key]}\n\n"
                        f"{formatted_question_string}\n\n"
                        f"{rememb_persona}{questionnaire[conclusion_key]}"
                    )
                
                # Update chat history
                if state.chat_history is not None:
                    state.chat_history.append({"role": "user", "content": combined_content})
                
                messages_to_send = state.chat_history if state.chat_history is not None else [{"role": "user", "content": combined_content}]
                messages_batch.append(messages_to_send)
                states_to_process.append(state)
            
            if not states_to_process:
                break
            
            # Generate responses for all active conversations
            if model == 'random':
                # Handle random model separately for each conversation
                all_outputs = []
                for idx, state in enumerate(states_to_process):
                    questions_string = state.get_current_questions()
                    # Reset random state for reproducibility
                    import hashlib
                    questions_hash = int(hashlib.md5(questions_string.encode()).hexdigest(), 16)
                    response_seed = seed + (state.shuffle_idx + 1) * 100 + questions_hash % 1000
                    reset_random_state(response_seed, f"random responses for {state.column_header}")
                    
                    # Generate responses
                    responses = questionnaire["response"]
                    actual_batch_size = len(questions_string.split('\n'))
                    result_list, response_object, real_input = generate_response_random(actual_batch_size, responses, response_format)
                    raw_model_output_from_generation = '\n'.join(result_list)
                    all_outputs.append((raw_model_output_from_generation, response_object, 'random'))

            elif model_dict.get('environment') == 'claude_api':
                # Use Claude API processing
                all_outputs = handle_claude_batch_response(
                    messages_batch,
                    model_dict,
                    enable_thinking=enable_thinking,
                    temperature=temperature
                )
            else:
                # Use vLLM batch processing
                all_outputs = handle_vllm_batch_response(
                    messages_batch,
                    model_dict,
                    enable_thinking=enable_thinking,
                    temperature=temperature,
                    reas_effort=reas_effort
                )
            
            # Process responses for all conversations
            for idx, (output, state) in enumerate(zip(all_outputs, states_to_process)):
                raw_model_output_from_generation, response_object, real_input = output
                
                current_thinking_text = ""
                current_actual_response = ""
                full_response_for_history_and_log = ""
                
                # Pre-process responses
                if raw_model_output_from_generation is not None:
                    full_response_for_history_and_log = raw_model_output_from_generation.replace("<|im_end|>", "").strip()
                    current_actual_response = full_response_for_history_and_log
                    
                    # Extract thinking for reasoning models
                    if (model.startswith('qwen3') or model.startswith('deepseek') or model.startswith('claude')) and enable_thinking:
                        # one could include claude here but they already trimmed the thinking block, so no point of doing it again
                        match = re.match(r"(?s)(<think>.*?</think>\s*)(.*)", current_actual_response)
                        if match:
                            current_thinking_text = match.group(1).strip()
                            current_actual_response = match.group(2).strip()
                        elif '</think>' in current_actual_response:
                            logger.warning("Could not match standard <think> block. Falling back to splitting.")
                            parts = current_actual_response.rsplit('</think>', 1)
                            current_thinking_text = parts[0] + '</think>'
                            current_actual_response = parts[1].strip()
                        else:
                            logger.warning(f"Reasoning on, but no <think> block found for model {model}")
                            current_actual_response = ""  # Mark as invalid response
                    if model.startswith('gpt') and enable_thinking:
                        match = re.match(r"(?s)(analysis.*?assistantfinal\s*)(.*)", current_actual_response)
                        # note, we tested this if analysis in inside the thinking block and because it is greedy (apparently) it will correctly include the whole block
                        if match:
                            current_thinking_text = match.group(1).strip()
                            current_actual_response = match.group(2).strip()
                        elif 'assistantfinal' in current_actual_response:
                            logger.warning("Could not match standard analysis-assistantfinal block. Falling back to splitting.")
                            parts = current_actual_response.rsplit('assistantfinal', 1)
                            current_thinking_text = parts[0] + 'assistantfinal'
                            current_actual_response = parts[1].strip()
                        else:
                            logger.warning(f"Reasoning on, but no analysis-assistantfinal block found for model {model}")
                            current_actual_response = ""  # Mark as invalid response
                else:
                    logger.warning(f"Response of {model} returned None for {state.column_header}")
                    current_actual_response = ""
                
                # Update chat history with truncated response
                if state.chat_history is not None and full_response_for_history_and_log:
                    # Truncate response in case the model continued with text after the response
                    truncated_response = truncate_response_for_history(
                        current_actual_response,
                        response_format,
                        state.batch_size
                    )
                    state.chat_history.append({"role": "assistant", "content": truncated_response})
                
                # Get questions for this batch
                batch_start_idx = state.current_batch_idx * state.batch_size
                batch_end_idx = batch_start_idx + state.batch_size
                batch_questions = state.questions_list_raw[batch_start_idx:batch_end_idx]
                batch_questions_str = '\n'.join(batch_questions)
                
                # Convert response to scores
                batch_scores = convert_results(
                    current_actual_response.strip(),
                    state.column_header,
                    batch_questions_str,
                    questionnaire["name"],
                    response_format=response_format,
                    question_offset=batch_start_idx
                )
                
                # Extract logprobs
                batch_logprobs = extract_logprobs_from_response(
                    response_object, 
                    batch_scores, 
                    full_response_for_history_and_log,
                    batch_size=len(batch_scores),
                    enable_thinking=enable_thinking
                )
                
                # Validate alignment
                expected_responses = len(batch_questions)
                actual_responses = len(batch_scores)
                if expected_responses != actual_responses:
                    logger.warning(
                        f"Response count mismatch in {state.column_header}: "
                        f"expected {expected_responses}, got {actual_responses}."
                    )
                    # Pad with NaN if needed
                    while len(batch_scores) < expected_responses:
                        batch_scores.append(np.nan)
                        batch_logprobs.append(np.nan)
                
                # Collect results
                state.all_scores.extend(batch_scores)
                state.all_logprobs.extend(batch_logprobs)
                
                # Log input and response
                input_to_log = json.dumps(real_input, indent=4, ensure_ascii=False)
                with open(state.prompt_file_path, "a") as file:
                    file.write(f'{input_to_log}\n=============================\n')
                
                with open(state.response_file_path, "a") as file:
                    if (model.startswith('qwen3') or model.startswith('deepseek') or model.startswith('gpt') or model.startswith('claude')) and enable_thinking and current_thinking_text:
                        file.write(f'THINKING:\n{current_thinking_text}\n====\nRESPONSE:\n{current_actual_response}\n====\n')
                    else:
                        file.write(f'{current_actual_response if current_actual_response else ""}\n====\n')
                
                # Advance to next batch
                state.advance_to_next_batch()
                
                # Check if this conversation is complete
                if state.is_complete:
                    # Update dataframe for this shuffle
                    logger.debug(f"Completed processing for {state.column_header}: collected {len(state.all_scores)} scores")
                    
                    # Final validation
                    if len(state.all_scores) != len(state.questions_list_raw):
                        logger.error(
                            f"Final count mismatch in {state.column_header}: "
                            f"expected {len(state.questions_list_raw)} total scores, "
                            f"got {len(state.all_scores)} scores"
                        )
                    
                    # Update dataframe
                    try:
                        update_dataframe_column(df, state.column_header, state.all_scores)
                        logprob_header = f"{state.column_header}-logprobs"
                        update_dataframe_column(df, logprob_header, state.all_logprobs)
                    except Exception as e:
                        logger.error(f"Unable to capture responses for {state.column_header}: {e}")
                        # Fill columns with NaN if processing failed
                        try:
                            update_dataframe_column(df, state.column_header, [np.nan] * len(df))
                            update_dataframe_column(df, f"{state.column_header}-logprobs", [np.nan] * len(df))
                        except ValueError as ve:
                            logger.error(f"Column doesn't exist: {ve}")
                    
                    # Save results to CSV after each completed shuffle
                    df.to_csv(testing_file, index=False)
                    logger.debug(f"Saved CSV for {state.column_header}")
                    
                    completed_count += 1
                    pbar.update(1)
            

    
