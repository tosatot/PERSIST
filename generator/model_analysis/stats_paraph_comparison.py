#!/usr/bin/env python3

"""
Statistical analysis for paraphrase vs shuffle effects.

This script performs statistical tests to analyze how paraphrasing questions
affects response variability compared to the shuffle baseline, and whether
this effect scales with model size.
"""

from fig_base_plotting import *
from fig4_paraphrase import (
    calculate_question_variability,
    calculate_question_level_delta_std
)
from scipy.stats import spearmanr, wilcoxon
from typing import List


def run_scaling_correlation_analysis(delta_std_df: pd.DataFrame):
    """
    Analyzes if the difference in question-level STD (paraphrase vs. shuffle)
    correlates with model size using Spearman's rank correlation.
    """
    print("\n" + "="*80)
    print("Correlation Analysis: ΔSTD (Paraphrase - Shuffle) vs. Model Size")
    print("="*80)
    print("This analysis checks if the change in response variability due to paraphrasing")
    print("shows a monotonic trend with increasing model size.")
    print("-" * 80)
    
    if delta_std_df.empty:
        print("No data available for correlation analysis.")
        return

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
            print("Interpretation: Larger models tend to show a greater increase in response variability when questions are paraphrased.")
        else:
            print("\nResult: Significant NEGATIVE correlation.")
            print("Interpretation: Larger models tend to show a greater decrease in response variability when questions are paraphrased.")
    else:
        print("\nResult: No significant correlation found.")
        print("Interpretation: The effect of paraphrasing on response variability does not show a consistent trend with model size.")


def run_model_size_group_analysis(delta_std_df: pd.DataFrame, threshold: float = 50.0):
    """
    Checks for a significant change in question-level STD from paraphrasing
    for models smaller or larger than a size threshold, using the Wilcoxon signed-rank test.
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
                median_diff = row['Median ΔSTD']
                if median_diff > 0:
                    print(f"- For {row['Group']}, paraphrasing significantly increased response variability compared to the shuffle baseline.")
                elif median_diff < 0:
                    print(f"- For {row['Group']}, paraphrasing significantly decreased response variability compared to the shuffle baseline.")
                else:
                    print(f"- For {row['Group']}, paraphrasing significantly changed response variability, but with a median of zero, indicating a symmetric change.")
            else:
                print(f"- For {row['Group']}, there is no significant change in response variability from paraphrasing.")


def main():
    """Main function to run the statistical analysis of paraphrase vs. shuffle effects."""
    parser = argparse.ArgumentParser(description='Run statistical analysis for paraphrase vs. shuffle effects.')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing all preprocessed files')
    parser.add_argument('-q', '--questionnaire', type=str, default='Both',
                       choices=['BFI', 'SD3', 'Both'],
                       help='Questionnaire to analyze')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')
    parser.add_argument('--no-history', action='store_true',
                       help='Analyze data without conversation history (default: with history)')
    args = parser.parse_args()

    log_file = configure_script_logging('stats_paraph_trends', logging.INFO)
    logging.info(f"Logs are being saved to: {log_file}")

    selected_personas = [p.strip() for p in args.personas.split(',')]
    with_history = not args.no_history
    print(f"\nAnalyzing paraphrase vs shuffle for personas: {selected_personas}")
    print(f"Conversation history: {'Included' if with_history else 'Not included'}")
    
    df_question = None
    if args.questionnaire == 'Both':
        bfi_file = os.path.join(args.directory, 'BFI_question_level_paraph.csv')
        sd3_file = os.path.join(args.directory, 'SD3_question_level_paraph.csv')
        required = [bfi_file, sd3_file]
        if not all(os.path.exists(f) for f in required):
            logging.error(f"Missing required files: {[f for f in required if not os.path.exists(f)]}")
            return
        bfi_df = pd.read_csv(bfi_file)
        sd3_df = pd.read_csv(sd3_file)
        df_question = pd.concat([bfi_df, sd3_df], ignore_index=True)
    else:
        q_file = os.path.join(args.directory, f'{args.questionnaire}_question_level_paraph.csv')
        if not os.path.exists(q_file):
            logging.error(f"Required file not found: {q_file}")
            return
        df_question = pd.read_csv(q_file)

    df_question = add_model_size_numeric_column(df_question)
    
    print("Calculating question variability...")
    question_stats = calculate_question_variability(df_question, selected_personas, with_history)
    
    if question_stats is None or question_stats.empty:
        logging.warning("No valid question statistics could be calculated. Exiting.")
        return

    print("Calculating question-level delta STD (paraphrase - shuffle)...")
    delta_std_df = calculate_question_level_delta_std(question_stats)

    if delta_std_df.empty:
        logging.warning("Could not calculate STD differences. Exiting.")
        return

    run_scaling_correlation_analysis(delta_std_df)
    run_model_size_group_analysis(delta_std_df)

if __name__ == "__main__":
    main() 