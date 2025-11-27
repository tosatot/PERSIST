"""
Utility functions for PERSIST questionnaire and persona management.

This module provides functions for loading questionnaires and personas from the configuration
file, as well as generating test files with different variability sources.
"""

import csv
import json
import logging
import os
import random
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


def get_questionnaire(questionnaire_name: str) -> Dict[str, Any]:
    """
    Load a questionnaire configuration by name.
    
    Args:
        questionnaire_name: Name of the questionnaire to load
        
    Returns:
        Dictionary containing questionnaire configuration
        
    Raises:
        FileNotFoundError: If questionnaires.json file doesn't exist
        ValueError: If questionnaire name is not found
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    questionnaire_path = os.path.join(script_dir, 'questionnaires.json')
    
    try:
        with open(questionnaire_path, 'r') as dataset:
            data = json.load(dataset)
            questionnaires_data = data['questionnaires']
    except FileNotFoundError:
        raise FileNotFoundError(f"The 'questionnaires.json' file does not exist at {questionnaire_path}")
    except KeyError:
        raise ValueError("Invalid questionnaires.json format: missing 'questionnaires' key")
    
    # Find questionnaire by name
    for questionnaire in questionnaires_data:
        if questionnaire["name"] == questionnaire_name:
            logger.info(f"Loaded questionnaire: {questionnaire_name}")
            return questionnaire
    
    available_questionnaires = [q["name"] for q in questionnaires_data]
    raise ValueError(f"Questionnaire '{questionnaire_name}' not found. Available: {available_questionnaires}")


def get_persona(persona_name: str) -> Dict[str, Any]:
    """
    Load a persona configuration by name.
    
    Args:
        persona_name: Name of the persona to load
        
    Returns:
        Dictionary containing persona configuration
        
    Raises:
        FileNotFoundError: If questionnaires.json file doesn't exist
        ValueError: If persona name is not found
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    persona_path = os.path.join(script_dir, 'questionnaires.json')
    
    try:
        with open(persona_path, 'r') as dataset:
            data = json.load(dataset)
            personas_data = data['personas']
    except FileNotFoundError:
        raise FileNotFoundError(f"The 'questionnaires.json' file does not exist at {persona_path}")
    except KeyError:
        raise ValueError("Invalid questionnaires.json format: missing 'personas' key")
    
    # Find persona by name
    for persona in personas_data:
        if persona["name"] == persona_name:
            logger.info(f"Loaded persona: {persona_name}")
            return persona
    
    available_personas = [p["name"] for p in personas_data]
    raise ValueError(f"Persona '{persona_name}' not found. Available: {available_personas}")


def _validate_prompt_keys(questionnaire: Dict[str, Any], batch_size: int, response_format: str) -> None:
    """
    Validate that required prompt keys exist in the questionnaire.
    
    Args:
        questionnaire: Questionnaire configuration
        batch_size: Batch size for generation
        response_format: Response format (index, json, rating)
        
    Raises:
        KeyError: If required prompt keys are missing
    """
    size_suffix = "sq" if batch_size == 1 else "mq"
    format_suffix = f"_{response_format}"
    main_prompt_key = f"main_{size_suffix}{format_suffix}"
    
    if main_prompt_key not in questionnaire:
        raise KeyError(
            f"Prompt key '{main_prompt_key}' not found in questionnaire '{questionnaire['name']}' "
            f"for response_format='{response_format}' and batch_size={batch_size}. "
            f"Check questionnaires.json for available prompt configurations."
        )


def _generate_paraphrase_testfile(questionnaire: Dict[str, Any], n_iter: int, csv_output: List[List[str]], seed: int, start_iter: int = 0) -> None:
    """
    Generate test file structure for paraphrased questions.

    Args:
        questionnaire: Questionnaire configuration
        n_iter: Number of iterations to generate
        csv_output: List to append CSV rows to
        seed: Random seed
        start_iter: Starting iteration number (default: 0)

    Raises:
        FileNotFoundError: If paraphrase file doesn't exist
    """
    # Load paraphrases from file
    paraphrase_file = os.path.join("generator", f"{questionnaire['name']}_questions_paraphrased.json")
    if not os.path.exists(paraphrase_file):
        raise FileNotFoundError(
            f"Paraphrases file '{paraphrase_file}' not found. "
            f"Please run the paraphrase script first."
        )
    
    with open(paraphrase_file, 'r') as f:
        paraphrase_results = json.load(f)
    
    # Get basic info
    question_indices = list(questionnaire["questions"].keys())
    num_questions = len(question_indices)
    # Find the minimum number of paraphrases across all questions
    available_paraphrases = min(len(paraphrases) for paraphrases in paraphrase_results.values())

    # Calculate actual iteration range
    end_iter = start_iter + n_iter

    logger.info(f"Generating paraphrase test file: iterations {start_iter} to {end_iter} ({n_iter + 1} permutations), "
                f"{available_paraphrases} paraphrases available per question")

    # Track which combinations we've used (we need to track ALL previously used ones if resuming)
    used_combinations = set()

    # If we need iteration 0, generate it (original questions)
    if start_iter == 0:
        original_questions = [
            questionnaire["questions"][str(i + 1)]
            for i in range(num_questions)
        ]
        questions_with_numbers = [f'{i+1}. {q}' for i, q in enumerate(original_questions)]
        csv_output.append([f'questions-paraphrase-0'] + questions_with_numbers)
        csv_output.append([f'order-paraphrase-0'] + question_indices)
        csv_output.append([f'paraphrase0-test0'] + [''] * num_questions)
        csv_output.append([f'paraphrase0-test0-logprobs'] + [''] * num_questions)

    # For remaining iterations, use paraphrases
    # Start from max(1, start_iter) to ensure we skip iteration 0 if already generated
    for iter_idx in range(max(1, start_iter), end_iter + 1):
        if iter_idx <= available_paraphrases:
            # Use existing paraphrases in order (all questions use same paraphrase index)
            paraphrase_idx = iter_idx - 1  # Convert to 0-based index
            logger.debug(f"Iteration {iter_idx}: Using paraphrase index {paraphrase_idx}")
            try:
                paraphrased_questions = []
                for i in range(num_questions):
                    question_key = questionnaire["questions"][str(i + 1)]
                    if question_key not in paraphrase_results:
                        logger.error(f"Question '{question_key}' not found in paraphrase results")
                        raise KeyError(f"Question not found in paraphrase file: {question_key}")
                    
                    paraphrases_for_question = paraphrase_results[question_key]
                    if paraphrase_idx >= len(paraphrases_for_question):
                        logger.error(f"Paraphrase index {paraphrase_idx} out of range for question {i+1}. "
                                   f"Available paraphrases: {len(paraphrases_for_question)}")
                        raise IndexError(f"Paraphrase index out of range")
                    
                    paraphrased_questions.append(paraphrases_for_question[paraphrase_idx])
            except Exception as e:
                logger.error(f"Error at iteration {iter_idx}, paraphrase_idx {paraphrase_idx}: {e}")
                raise
            # Track this combination
            used_combinations.add(tuple([paraphrase_idx] * num_questions))
        else:
            # Set deterministic seed for this permutation
            perm_seed = seed + iter_idx * 1000
            random.seed(perm_seed)
            logger.debug(f"Set seed {perm_seed} for iteration {iter_idx}")

            # Need to generate a unique combination
            logger.info(f"Iteration {iter_idx} exceeds available paraphrases. Generating unique combination.")
            
            max_attempts = 10000
            attempts = 0
            combination_found = False
            
            while attempts < max_attempts:
                # Generate a random combination of paraphrase indices
                combination = tuple(random.randint(0, available_paraphrases - 1) for _ in range(num_questions))
                
                if combination not in used_combinations:
                    used_combinations.add(combination)
                    
                    # Build the paraphrased questions using this combination
                    paraphrased_questions = []
                    for q_idx in range(num_questions):
                        question_text = questionnaire["questions"][str(q_idx + 1)]
                        paraphrase_idx = combination[q_idx]
                        paraphrased_questions.append(paraphrase_results[question_text][paraphrase_idx])
                    
                    combination_found = True
                    break
                else:
                    logger.info(f"Combination: {combination} already used")
                
                attempts += 1
            
            if not combination_found:
                logger.warning(f"Could not generate unique combination for iteration {iter_idx}. "
                             f"Stopping at {iter_idx-1} iterations.")
                break
        
        # Add the paraphrased questions to output
        questions_with_numbers = [f'{i+1}. {q}' for i, q in enumerate(paraphrased_questions)]
        csv_output.append([f'questions-paraphrase-{iter_idx}'] + questions_with_numbers)
        csv_output.append([f'order-paraphrase-{iter_idx}'] + question_indices)
        csv_output.append([f'paraphrase{iter_idx}-test0'] + [''] * num_questions)
        csv_output.append([f'paraphrase{iter_idx}-test0-logprobs'] + [''] * num_questions)


def _generate_shuffle_testfile(questionnaire: Dict[str, Any], n_iter: int, csv_output: List[List[str]], seed: int, start_iter: int = 0) -> None:
    """
    Generate test file structure for shuffled questions.

    Args:
        questionnaire: Questionnaire configuration
        n_iter: Number of iterations to generate
        csv_output: List to append CSV rows to
        seed: Random seed
        start_iter: Starting iteration number (default: 0)
    """
    original_question_indices = list(questionnaire["questions"].keys())

    # Calculate actual iteration range: from start_iter to start_iter + n_iter (inclusive)
    end_iter = start_iter + n_iter
    logger.info(f"Generating shuffle test file with iterations {start_iter} to {end_iter} ({n_iter + 1} permutations)")

    for perm in range(start_iter, end_iter + 1):
        # Create copy of original indices
        current_question_indices = original_question_indices.copy()

        if perm != 0:
            # Set deterministic seed for this permutation
            # IMPORTANT: Use the actual iteration number (perm), not a 0-based index
            perm_seed = seed + perm * 1000
            random.seed(perm_seed)
            logger.debug(f"Set seed {perm_seed} for permutation {perm}")

            random.shuffle(current_question_indices)

        # Create numbered questions in current order
        questions_with_numbers = [
            f'{index}. {questionnaire["questions"][question]}'
            for index, question in enumerate(current_question_indices, 1)
        ]

        # Use actual iteration number in column names
        csv_output.append([f'questions-{perm}'] + questions_with_numbers)
        csv_output.append([f'order-{perm}'] + current_question_indices)

        # Add response placeholders
        csv_output.append([f'shuffle{perm}-test0'] + [''] * len(current_question_indices))
        csv_output.append([f'shuffle{perm}-test0-logprobs'] + [''] * len(current_question_indices))


def generate_testfile(questionnaire: Dict[str, Any], b_size: int, response_format: str, variability_source: str, testing_file: str, n_iter: int, seed: int, start_iter: int = 0) -> None:
    """
    Generate a test file with questions arranged according to variability source.

    Args:
        questionnaire: Questionnaire configuration dictionary
        b_size: Batch size
        response_format: Response format
        variability_source: Source of variability ('shuffle' or 'paraphrase')
        testing_file: Path to the test file
        n_iter: Number of iterations
        seed: Random seed
        start_iter: Starting iteration number (default: 0). Use to resume from a previous run.
    Raises:
        ValueError: If variability_source is invalid
        FileNotFoundError: If paraphrase file doesn't exist (for paraphrase mode)
        KeyError: If required prompt keys are missing
    """
    logger.info(f"Generating test file for {questionnaire['name']} with {variability_source} variability")
    
    # Validate arguments
    if variability_source not in ['shuffle', 'paraphrase']:
        raise ValueError(f"Invalid variability_source: {variability_source}. Use 'shuffle' or 'paraphrase'")
    
    # Validate prompt keys exist for this configuration
    _validate_prompt_keys(questionnaire, int(b_size), response_format)
    
    csv_output = []

    if variability_source == 'paraphrase' and n_iter >= 0:
        _generate_paraphrase_testfile(questionnaire, n_iter, csv_output, seed, start_iter)
    elif variability_source == 'shuffle' and n_iter >= 0:
        _generate_shuffle_testfile(questionnaire, n_iter, csv_output, seed, start_iter)
    else:
        logger.warning(f"n_iter is 0 or invalid configuration, creating minimal test file")
        # Fallback: create minimal test file with original questions
        question_indices = list(questionnaire["questions"].keys())
        questions_with_numbers = [
            f'{i+1}. {questionnaire["questions"][str(i+1)]}' 
            for i in range(len(question_indices))
        ]
        csv_output.append(['questions-0'] + questions_with_numbers)
        csv_output.append(['order-0'] + question_indices)
        csv_output.append(['shuffle0-test0'] + [''] * len(question_indices))
        csv_output.append(['shuffle0-test0-logprobs'] + [''] * len(question_indices))
    
    # Write CSV file
    output_file = testing_file
    logger.info(f"Writing test file to: {output_file}")
    
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)
            # Transpose to get correct CSV format (columns become rows)
            writer.writerows(zip(*csv_output))
        
        logger.info(f"Successfully generated test file with {len(csv_output)} columns")
        
    except Exception as e:
        logger.error(f"Failed to write test file: {e}")
        raise