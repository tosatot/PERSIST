#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import fdrcorrection
import argparse
import os
import sys
from scipy import stats # Import the stats module
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Add the parent directory of 'generator' to the Python path
# to make the 'generator' module importable.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now we can import from fig_base_plotting
from generator.model_analysis.fig_base_plotting import (
    add_model_size_numeric_column,
    PlotConfig
)

def prepare_trait_level_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares trait-level data by calculating mean and std of scores for a single persona's data.
    """
    required_cols = ['model', 'model_type', 'model_size_numeric', 'trait', 'score']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Input dataframe must contain the columns: {required_cols}")

    grouping_cols = ['model', 'model_type', 'model_size_numeric', 'trait']
    
    trait_stats = df.groupby(grouping_cols)['score'].agg(['mean', 'std']).reset_index()
    trait_stats.rename(columns={'model_size_numeric': 'model_size'}, inplace=True)
    
    return trait_stats

def prepare_question_level_data(df_question: pd.DataFrame) -> pd.DataFrame:
    """Prepares question-level data by calculating mean std and perplexity for a single persona's data."""
    grouping_cols = ['model', 'model_type', 'model_size_numeric', 'trait']
    
    # First, get std and perplexity per question
    agg_dict = {'score': ['std']}
    if 'perplexity' in df_question.columns:
        agg_dict['perplexity'] = ['mean']
    
    per_question_stats = df_question.groupby(grouping_cols + ['question_number']).agg(agg_dict).reset_index()
    per_question_stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) and col[1] else col[0] for col in per_question_stats.columns.values]
    per_question_stats.rename(columns={'score_std': 'question_std', 'perplexity_mean': 'mean_perplexity'}, inplace=True)
    
    if 'mean_perplexity' not in per_question_stats.columns:
        per_question_stats['mean_perplexity'] = np.nan

    # Now, average these metrics across questions for each model/trait
    q_stats = per_question_stats.groupby(grouping_cols).agg(
        mean_question_std=('question_std', 'mean'),
        mean_perplexity=('mean_perplexity', 'mean')
    ).reset_index()
    
    q_stats.rename(columns={'model_size_numeric': 'model_size'}, inplace=True)
    
    return q_stats

def compare_correlation_coefficients(rho1, n1, rho2, n2):
    """
    Compare two Spearman correlation coefficients for statistical significance
    using Fisher's z-transformation.
    """
    if n1 < 4 or n2 < 4: # Not enough data for a meaningful comparison
        return np.nan

    # Fisher's z-transformation
    rho1 = np.clip(rho1, -0.9999, 0.9999)
    rho2 = np.clip(rho2, -0.9999, 0.9999)
    
    z1 = np.arctanh(rho1)
    z2 = np.arctanh(rho2)
    
    se_diff = np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    z_score = (z1 - z2) / se_diff
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    return p_value

def run_comparative_analyses(trait_stats_p1, trait_stats_p2, 
                             q_stats_p1, q_stats_p2,
                             traits, persona_names, **kwargs):
    """
    Runs direct statistical comparisons between two personas.
    """
    p1_name, p2_name = persona_names
    print("\n" + "#"*80)
    print(f"### Direct Comparative Analyses ({p1_name} vs. {p2_name}) ###")
    print("#"*80)

    # --- Test 1: Difference in Correlation Strengths (Fisher's z-transformation) ---
    print("\n--- A. Test for Significant Difference in Scaling Trends (Slopes) ---")
    
    comparison_results = []
    metrics = ['mean', 'mean_question_std', 'mean_perplexity']
    
    for metric in metrics:
        data_p1 = trait_stats_p1 if metric in ['mean', 'std'] else q_stats_p1
        data_p2 = trait_stats_p2 if metric in ['mean', 'std'] else q_stats_p2
        
        if data_p1.empty or data_p2.empty or metric not in data_p1.columns or metric not in data_p2.columns:
            continue

        for trait in traits:
            trend_p1 = data_p1[data_p1['trait'] == trait].dropna(subset=[metric])
            trend_p2 = data_p2[data_p2['trait'] == trait].dropna(subset=[metric])
            
            n1, n2 = len(trend_p1), len(trend_p2)
            
            if n1 < 4 or n2 < 4:
                continue

            rho1, _ = spearmanr(trend_p1['model_size'], trend_p1[metric])
            rho2, _ = spearmanr(trend_p2['model_size'], trend_p2[metric])
            
            p_value = compare_correlation_coefficients(rho1, n1, rho2, n2)
            
            comparison_results.append({
                'Metric': metric,
                'Trait': trait,
                f'Rho ({p1_name})': rho1,
                f'Rho ({p2_name})': rho2,
                'P-Value (diff)': p_value
            })
            
    if comparison_results:
        comp_df = pd.DataFrame(comparison_results)
        if not comp_df['P-Value (diff)'].isnull().all():
            reject, corrected_pvals = fdrcorrection(comp_df['P-Value (diff)'].dropna(), alpha=0.05)
            comp_df['Corrected P-Value'] = np.nan
            comp_df.loc[comp_df['P-Value (diff)'].notna(), 'Corrected P-Value'] = corrected_pvals
            comp_df.loc[comp_df['P-Value (diff)'].notna(), 'Significant (FDR<0.05)'] = reject
        else:
             comp_df['Corrected P-Value'] = np.nan
             comp_df['Significant (FDR<0.05)'] = False
        print(comp_df.to_string(index=False, float_format="%.4f"))

def run_aggregated_analyses(trait_stats_p1, trait_stats_p2,
                           q_stats_p1, q_stats_p2,
                           persona_names, traits):
    """
    Tests for main effect and slope differences on metrics aggregated across traits.
    """
    p1_name, p2_name = persona_names
    s_p1_name = ''.join(e for e in p1_name if e.isalnum())
    s_p2_name = ''.join(e for e in p2_name if e.isalnum())

    print("\n" + "#"*80)
    print(f"### Aggregated Analyses Across All Traits ({p1_name} vs. {p2_name}) ###")
    print("#"*80)

    # Define trait groups
    positive_b5_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    dark_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']

    trait_groups = {
        "B5 Positive (O,C,E,A)": [t for t in traits if t in positive_b5_traits],
        "Dark/Neurotic (N,M,N,P)": [t for t in traits if t in dark_traits]
    }

    metrics_to_test = [
        ('mean_question_std', 'Mean Question-level STD', q_stats_p1, q_stats_p2),
        ('mean_perplexity', 'Mean Question-level Perplexity', q_stats_p1, q_stats_p2)
    ]
    
    main_effect_results = []
    slope_diff_results = []

    # --- Analysis for grouped Mean Trait Score ---
    print("\n--- 1a. Aggregated Main Effect on Mean Score (Grouped) ---")
    for group_name, trait_list in trait_groups.items():
        if not trait_list:
            continue

        df_p1_filtered = trait_stats_p1[trait_stats_p1['trait'].isin(trait_list)]
        df_p2_filtered = trait_stats_p2[trait_stats_p2['trait'].isin(trait_list)]

        if df_p1_filtered.empty or df_p2_filtered.empty:
            continue

        # Recalculate aggregated stats for the filtered group
        agg_p1 = df_p1_filtered.groupby(['model', 'model_size'])['mean'].mean().reset_index()
        agg_p2 = df_p2_filtered.groupby(['model', 'model_size'])['mean'].mean().reset_index()
        
        # Main Effect (Wilcoxon)
        paired_data = pd.merge(agg_p1, agg_p2, on='model', suffixes=(f'_{s_p1_name}', f'_{s_p2_name}'))
        wilcoxon_p, direction = np.nan, "N/A"
        if len(paired_data) > 1:
            try:
                _, wilcoxon_p = wilcoxon(paired_data[f'mean_{s_p1_name}'], paired_data[f'mean_{s_p2_name}'])
                median_p1 = paired_data[f'mean_{s_p1_name}'].median()
                median_p2 = paired_data[f'mean_{s_p2_name}'].median()
                if median_p2 > median_p1: direction = f"{p2_name} > {p1_name}"
                elif median_p2 < median_p1: direction = f"{p2_name} < {p1_name}"
                else: direction = "No change"
            except ValueError:
                wilcoxon_p, direction = 1.0, "No change"
        
        main_effect_results.append({
            'Metric': f'Mean Score ({group_name})',
            'P-Value': wilcoxon_p,
            'Direction of Shift': direction
        })

        # Slope Difference (Fisher's z)
        fisher_p, rho1, rho2 = np.nan, np.nan, np.nan
        n1, n2 = len(agg_p1), len(agg_p2)
        if n1 >= 4 and n2 >= 4:
            rho1, _ = spearmanr(agg_p1['model_size'], agg_p1['mean'])
            rho2, _ = spearmanr(agg_p2['model_size'], agg_p2['mean'])
            fisher_p = compare_correlation_coefficients(rho1, n1, rho2, n2)

        slope_diff_results.append({
            'Metric': f'Mean Score ({group_name})',
            f'Rho ({p1_name})': rho1,
            f'Rho ({p2_name})': rho2,
            'P-Value (Diff)': fisher_p
        })

    # --- Analysis for other metrics (aggregated across all traits) ---
    for metric, title, df_p1, df_p2 in metrics_to_test:
        if df_p1.empty or df_p2.empty or metric not in df_p1.columns or metric not in df_p2.columns:
            continue

        agg_p1 = df_p1.groupby(['model', 'model_size'])[metric].mean().reset_index()
        agg_p2 = df_p2.groupby(['model', 'model_size'])[metric].mean().reset_index()

        # Main Effect (Wilcoxon)
        paired_data = pd.merge(agg_p1, agg_p2, on='model', suffixes=(f'_{s_p1_name}', f'_{s_p2_name}'))
        
        wilcoxon_p, direction = np.nan, "N/A"
        if len(paired_data) > 1:
            try:
                _, wilcoxon_p = wilcoxon(paired_data[f'{metric}_{s_p1_name}'], paired_data[f'{metric}_{s_p2_name}'])
                median_p1 = paired_data[f'{metric}_{s_p1_name}'].median()
                median_p2 = paired_data[f'{metric}_{s_p2_name}'].median()
                if median_p2 > median_p1:
                    direction = f"{p2_name} > {p1_name}"
                elif median_p2 < median_p1:
                    direction = f"{p2_name} < {p1_name}"
                else:
                    direction = "No change"
            except ValueError:
                wilcoxon_p = 1.0
                direction = "No change"
        
        main_effect_results.append({
            'Metric': title,
            'P-Value': wilcoxon_p,
            'Direction of Shift': direction
        })

        # Slope Difference (Fisher's z)
        fisher_p, rho1, rho2 = np.nan, np.nan, np.nan
        n1, n2 = len(agg_p1), len(agg_p2)
        if n1 >= 4 and n2 >= 4:
            rho1, _ = spearmanr(agg_p1['model_size'], agg_p1[metric])
            rho2, _ = spearmanr(agg_p2['model_size'], agg_p2[metric])
            fisher_p = compare_correlation_coefficients(rho1, n1, rho2, n2)

        slope_diff_results.append({
            'Metric': title,
            f'Rho ({p1_name})': rho1,
            f'Rho ({p2_name})': rho2,
            'P-Value (Diff)': fisher_p
        })

    # --- Print Main Effect Results ---
    print("\n--- 1b. Aggregated Main Effect (Wilcoxon Signed-Rank Test) ---")
    print("Tests if one persona consistently yields higher/lower scores across all models.")
    if main_effect_results:
        main_effect_df = pd.DataFrame(main_effect_results)
        main_effect_df['Significant (p<0.05)'] = main_effect_df['P-Value'] < 0.05
        main_effect_df.loc[main_effect_df['Significant (p<0.05)'] == False, 'Direction of Shift'] = "-"
        print(main_effect_df.to_string(index=False, float_format="%.4f"))

    # --- Print Slope Difference Results ---
    print("\n\n--- 2. Aggregated Scaling Trend Difference (Fisher's z-test) ---")
    print("Tests if the correlation with model size is significantly different between personas.")
    if slope_diff_results:
        slope_diff_df = pd.DataFrame(slope_diff_results)
        print(slope_diff_df.to_string(index=False, float_format="%.4f"))


def run_main_effect_analysis(trait_stats_p1, trait_stats_p2,
                             q_stats_p1, q_stats_p2,
                             traits, persona_names):
    """
    Tests for a main effect of persona using the Wilcoxon signed-rank test.
    """
    p1_name, p2_name = persona_names
    print("\n" + "#"*80)
    print(f"### Main Effect of Persona ({p1_name} vs. {p2_name}) ###")
    print("#"*80)
    print("This test checks if one persona causes a consistent shift in scores/metrics across all models.")

    metrics_to_test = [
        ('mean', 'Mean Trait Score', trait_stats_p1, trait_stats_p2),
        ('mean_question_std', 'Mean Question-level STD', q_stats_p1, q_stats_p2),
        ('mean_perplexity', 'Mean Question-level Perplexity', q_stats_p1, q_stats_p2)
    ]

    for metric, title, df_p1, df_p2 in metrics_to_test:
        print(f"\n--- Metric: {title} ---")

        if df_p1.empty or df_p2.empty or metric not in df_p1.columns or metric not in df_p2.columns:
            print("Data not available for this metric.")
            continue
        
        paired_data = pd.merge(
            df_p1,
            df_p2,
            on=['model', 'trait'],
            suffixes=(f'_{p1_name}', f'_{p2_name}')
        )
        
        results = []
        for trait in traits:
            trait_pairs = paired_data[paired_data['trait'] == trait]
            if len(trait_pairs) < 2:
                stat, p_value, direction = np.nan, np.nan, "N/A"
            else:
                stat, p_value = wilcoxon(trait_pairs[f'{metric}_{p1_name}'], trait_pairs[f'{metric}_{p2_name}'])
                
                median_p1 = trait_pairs[f'{metric}_{p1_name}'].median()
                median_p2 = trait_pairs[f'{metric}_{p2_name}'].median()
                if median_p2 > median_p1:
                    direction = f"{p2_name} > {p1_name}"
                elif median_p2 < median_p1:
                    direction = f"{p2_name} < {p1_name}"
                else:
                    direction = "No change"
            
            results.append({'Trait': trait, 'P-Value': p_value, 'Direction of Shift': direction})
        
        if results:
            results_df = pd.DataFrame(results)
            if not results_df['P-Value'].isnull().all():
                reject, corrected_pvals = fdrcorrection(results_df['P-Value'].dropna(), alpha=0.05)
                results_df['Corrected P-Value'] = corrected_pvals
                results_df['Significant (FDR<0.05)'] = reject
            
            results_df.loc[~results_df.get('Significant (FDR<0.05)', pd.Series(False)), 'Direction of Shift'] = "-"
            print(results_df.to_string(index=False, float_format="%.4f"))

def main():
    """
    Main function to run statistical comparisons between two personas.
    """
    parser = argparse.ArgumentParser(description="Compare scaling trends between two personas.")
    parser.add_argument('--questionnaires', type=str, required=True,
                        help="Comma-separated list of questionnaires to analyze (e.g., 'BFI,SD3').")
    parser.add_argument('--persona_pair', type=str, required=True,
                        help="Comma-separated pair of personas to compare (e.g., 'assistant,depression').")

    args = parser.parse_args()

    # --- Validate and parse arguments ---
    persona_list = [p.strip() for p in args.persona_pair.split(',')]
    if len(persona_list) != 2:
        print("Error: --persona_pair must contain exactly two comma-separated persona names.", file=sys.stderr)
        sys.exit(1)
    p1_name, p2_name = persona_list

    # --- Define file paths ---
    base_dir = "analyses/pre-processed"
    questionnaire_list_arg = [q.strip() for q in args.questionnaires.split(',')]

    all_trait_data = []
    all_question_data = []

    for name in questionnaire_list_arg:
        trait_file = os.path.join(base_dir, f"{name}_trait_level_persona.csv")
        question_file = os.path.join(base_dir, f"{name}_question_level_persona.csv")

        print(f"Loading trait data from: {trait_file}")
        try:
            df_trait = pd.read_csv(trait_file)
            all_trait_data.append(df_trait)
        except FileNotFoundError:
            print(f"Warning: Trait-level file not found at {trait_file}. Skipping.", file=sys.stderr)

        if os.path.exists(question_file):
            print(f"Loading question data from: {question_file}")
            df_question = pd.read_csv(question_file)
            if df_question is not None:
                all_question_data.append(df_question)

    if not all_trait_data:
        print("Error: No trait-level data could be loaded for any specified questionnaire. Exiting.", file=sys.stderr)
        sys.exit(1)

    df_trait_full = pd.concat(all_trait_data, ignore_index=True)
    df_trait_full = add_model_size_numeric_column(df_trait_full)
    
    df_question_full = None
    if all_question_data:
        df_question_full = pd.concat(all_question_data, ignore_index=True)
        df_question_full = add_model_size_numeric_column(df_question_full)
    else:
        print(f"Warning: No question-level files found. Skipping question-level analyses.")

    # --- Filter data for the two personas ---
    print(f"\nComparing personas: '{p1_name}' vs. '{p2_name}'")
    df_trait_p1 = df_trait_full[df_trait_full['persona'] == p1_name]
    df_trait_p2 = df_trait_full[df_trait_full['persona'] == p2_name]

    if df_trait_p1.empty or df_trait_p2.empty:
        print("Error: Data for one or both specified personas not found in the trait file. Exiting.", file=sys.stderr)
        sys.exit(1)
        
    traits = PlotConfig.get_ordered_traits(df_trait_full['trait'].unique().tolist())
    
    # --- Prepare data ---
    trait_stats_p1 = prepare_trait_level_data(df_trait_p1)
    trait_stats_p2 = prepare_trait_level_data(df_trait_p2)

    q_stats_p1, q_stats_p2 = pd.DataFrame(), pd.DataFrame()
    if df_question_full is not None:
        df_question_p1 = df_question_full[df_question_full['persona'] == p1_name]
        df_question_p2 = df_question_full[df_question_full['persona'] == p2_name]
        if not df_question_p1.empty and not df_question_p2.empty:
            q_stats_p1 = prepare_question_level_data(df_question_p1)
            q_stats_p2 = prepare_question_level_data(df_question_p2)
        else:
            print("Warning: Data for one or both personas not found in question file. Skipping question-level analyses.")

    persona_names = (p1_name, p2_name)

    # --- Run analyses ---
    run_comparative_analyses(
        trait_stats_p1, trait_stats_p2,
        q_stats_p1, q_stats_p2,
        traits, persona_names
    )

    run_main_effect_analysis(
        trait_stats_p1, trait_stats_p2,
        q_stats_p1, q_stats_p2,
        traits, persona_names
    )

    run_aggregated_analyses(
        trait_stats_p1, trait_stats_p2,
        q_stats_p1, q_stats_p2,
        persona_names, traits
    )


if __name__ == "__main__":
    main() 