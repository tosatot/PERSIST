#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, wilcoxon
import argparse
import os
import sys
import logging
from typing import List

# Add the parent directory of 'generator' to the Python path
# to make the 'generator' module importable.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now we can import from fig_base_plotting and fig5
from generator.model_analysis.fig_base_plotting import (
    configure_script_logging
)
from generator.model_analysis.fig5_convhist import (
    calculate_question_variability
)


def calculate_question_level_delta_std(
    question_stats: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate differences in STD between with and without conversation history for each question.
    
    This function takes question-level statistics and computes the difference in standard
    deviation (STD) between runs with conversational history and runs without, for each
    individual question and model.

    Args:
        question_stats (pd.DataFrame): DataFrame containing question-level statistics, including
                                       'history_label' to distinguish between conditions.

    Returns:
        pd.DataFrame: A DataFrame with the per-question STD difference ('std_diff'), including
                      metadata like model, model size, and trait. Returns an empty DataFrame
                      if data is insufficient.
    """
    if question_stats is None or question_stats.empty:
        return pd.DataFrame()

    # Separate with and without history data
    no_hist_stats = question_stats[question_stats['history_label'] == 'no_hist'].copy()
    with_hist_stats = question_stats[question_stats['history_label'] == 'with_hist'].copy()

    if no_hist_stats.empty or with_hist_stats.empty:
        logging.warning("Missing 'with history' or 'no history' data, cannot compute differences.")
        return pd.DataFrame()

    # Get unique models to iterate over
    models = pd.concat([no_hist_stats['model'], with_hist_stats['model']]).unique()
    
    all_merged_data = []

    for model in models:
        no_hist_model_data = no_hist_stats[no_hist_stats['model'] == model]
        with_hist_model_data = with_hist_stats[with_hist_stats['model'] == model]
        
        if no_hist_model_data.empty or with_hist_model_data.empty:
            continue
        
        # Merge data for the same questions to align 'with_hist' and 'no_hist' stats
        merged = pd.merge(
            with_hist_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
            no_hist_model_data[['question_number', 'trait', 'std']],
            on=['question_number', 'trait'],
            suffixes=('_with_hist', '_no_hist'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate the difference in STD for each question
            merged['std_diff'] = merged['std_with_hist'] - merged['std_no_hist']
            all_merged_data.append(merged)
    
    if not all_merged_data:
        return pd.DataFrame()

    return pd.concat(all_merged_data, ignore_index=True)


def run_scaling_correlation_analysis(delta_std_df: pd.DataFrame):
    """
    Analyzes if the difference in question-level STD with and without history
    correlates with model size using Spearman's rank correlation.
    """
    print("\n" + "="*80)
    print("Correlation Analysis: ΔSTD vs. Model Size")
    print("="*80)
    print("This analysis checks if the change in response variability (STD) due to conversation history")
    print("shows a monotonic trend with increasing model size.")
    print("-" * 80)
    
    if delta_std_df.empty:
        print("No data available for correlation analysis.")
        return

    # Aggregate the std_diff to the model level by taking the mean difference across all its questions
    model_level_agg = delta_std_df.groupby(['model', 'model_size_numeric']).agg(
        mean_std_diff=('std_diff', 'mean')
    ).reset_index()

    if len(model_level_agg) < 4:
        print(f"Not enough models ({len(model_level_agg)}) for a meaningful correlation.")
        return

    rho, p_value = spearmanr(model_level_agg['model_size_numeric'], model_level_agg['mean_std_diff'])

    print(f"Spearman's Rho: {rho:.4f}")
    print(f"P-value: {p_value:.4f}")

    if p_value < 0.05:
        if rho > 0:
            print("\nResult: Significant POSITIVE correlation.")
            print("Interpretation: Larger models tend to show a greater increase in response variability (STD) when conversation history is provided.")
        else:
            print("\nResult: Significant NEGATIVE correlation.")
            print("Interpretation: Larger models tend to show a greater decrease in response variability (STD) when conversation history is provided.")
    else:
        print("\nResult: No significant correlation found.")
        print("Interpretation: The effect of conversation history on response variability does not show a consistent trend with model size.")


def run_model_size_group_analysis(delta_std_df: pd.DataFrame, threshold: float = 50.0):
    """
    Checks if conversation history leads to a significant change in question-level STD
    for models smaller or larger than a given size threshold, using the Wilcoxon signed-rank test.
    """
    print("\n" + "="*80)
    print(f"Group Analysis: Models < {threshold}B vs. >= {threshold}B")
    print("="*80)
    print(f"This analysis tests if the median change in variability (ΔSTD) is significantly different")
    print("from zero for smaller and larger models.")
    print("-" * 80)

    if delta_std_df.empty:
        print("No data available for group analysis.")
        return

    # Split data into two groups based on the model size threshold
    small_models_df = delta_std_df[delta_std_df['model_size_numeric'] < threshold]
    large_models_df = delta_std_df[delta_std_df['model_size_numeric'] >= threshold]

    groups = {
        f"Models < {threshold}B": small_models_df,
        f"Models >= {threshold}B": large_models_df
    }
    
    results = []

    for name, group_df in groups.items():
        if group_df.empty or group_df['std_diff'].isnull().all():
            print(f"\nNo data for group: {name}. Skipping.")
            continue
        
        # A Wilcoxon signed-rank test on the differences tests if the median difference is zero.
        # It is suitable for paired, non-normally distributed data.
        stat, p_value = wilcoxon(group_df['std_diff'].dropna())
        median_diff = group_df['std_diff'].median()
        
        results.append({
            "Group": name,
            "Num Models": group_df['model'].nunique(),
            "Num Questions": len(group_df),
            "Median ΔSTD": median_diff,
            "P-Value": p_value
        })

    if results:
        results_df = pd.DataFrame(results)
        results_df['Significant (p<0.05)'] = results_df['P-Value'] < 0.05
        
        print(results_df.to_string(index=False))
        
        print("\nInterpretation:")
        for _, row in results_df.iterrows():
            if row['Significant (p<0.05)']:
                direction = "increased" if row['Median ΔSTD'] > 0 else "decreased"
                print(f"- For {row['Group']}, conversation history significantly {direction} response variability.")
            else:
                print(f"- For {row['Group']}, there is no significant change in response variability due to conversation history.")


def main():
    """Main function to run the statistical analysis of conversation history effects."""
    parser = argparse.ArgumentParser(description='Run statistical analysis for conversation history effects.')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing all preprocessed files')
    parser.add_argument('-q', '--questionnaire', type=str, default='Both',
                       choices=['BFI', 'SD3', 'Both'],
                       help='Questionnaire to analyze')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')
    parser.add_argument('--variability', type=str, default='paraphrase',
                       choices=['shuffle', 'paraphrase'],
                       help='Variability type to analyze (default: paraphrase)')
    args = parser.parse_args()

    # Configure logging
    log_file = configure_script_logging('stats_convhist_trends', logging.INFO)
    logging.info(f"Logs are being saved to: {log_file}")

    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"\nAnalyzing conversation history effect for personas: {selected_personas}")
    print(f"Variability type: {args.variability}")
    
    # Load data, replicating the logic from fig5_convhist_delta_std.py
    # These files contain data from the paraphrase experiment, which includes both
    # 'with history' and 'no history' conditions.
    df_question = None
    if args.questionnaire == 'Both':
        bfi_file = os.path.join(args.directory, 'BFI_question_level_paraph.csv')
        sd3_file = os.path.join(args.directory, 'SD3_question_level_paraph.csv')
        
        required = [bfi_file, sd3_file]
        if not all(os.path.exists(f) for f in required):
            logging.error(f"Missing required files: {[f for f in required if not os.path.exists(f)]}")
            return
        
        print("Loading and combining BFI and SD3 data...")
        bfi_df = pd.read_csv(bfi_file)
        sd3_df = pd.read_csv(sd3_file)
        df_question = pd.concat([bfi_df, sd3_df], ignore_index=True)
    else:
        q_file = os.path.join(args.directory, f'{args.questionnaire}_question_level_paraph.csv')
        if not os.path.exists(q_file):
            logging.error(f"Required file not found: {q_file}")
            return
        print(f"Loading {args.questionnaire} data...")
        df_question = pd.read_csv(q_file)

    # Prepare data for analysis by calculating question-level statistics (mean, std)
    print("Calculating question variability...")
    question_stats = calculate_question_variability(df_question, selected_personas, args.variability)
    
    if question_stats is None or question_stats.empty:
        logging.warning("No valid question statistics could be calculated. Exiting.")
        return

    # Calculate question-level STD differences (with_history - no_history)
    print("Calculating question-level delta STD...")
    delta_std_df = calculate_question_level_delta_std(question_stats)

    if delta_std_df.empty:
        logging.warning("Could not calculate STD differences. Exiting.")
        return

    # Run and print the results of the statistical analyses
    run_scaling_correlation_analysis(delta_std_df)
    run_model_size_group_analysis(delta_std_df)

if __name__ == "__main__":
    main() 