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

def load_data(trait_file: str, q_variant_name: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:

    """Loads trait and question level data for a questionnaire variant."""
    print(f"Loading data for variant '{q_variant_name}' from: {trait_file}")
    try:
        df_trait = pd.read_csv(trait_file)
    except FileNotFoundError:
        print(f"Error: Trait-level file not found at {trait_file}", file=sys.stderr)
        sys.exit(1)

    df_trait['q_variant'] = q_variant_name
    df_trait = add_model_size_numeric_column(df_trait)
    
    # Find and load the corresponding question-level file
    dir_path = os.path.dirname(trait_file)
    base_name = os.path.basename(trait_file)
    if '_trait_level_' in base_name:
        question_filename = base_name.replace('_trait_level_', '_question_level_')
        question_file = os.path.join(dir_path, question_filename)
        if os.path.exists(question_file):
            print(f"Found and loading question-level data from: {question_file}")
            df_question = pd.read_csv(question_file)
            df_question['q_variant'] = q_variant_name
            df_question = add_model_size_numeric_column(df_question)
            return df_trait, df_question
    
    print(f"Warning: Corresponding question-level file not found for {trait_file}")
    return df_trait, None


def prepare_trait_level_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares trait-level data by calculating mean and std of scores.
    """
    required_cols = ['q_variant', 'model', 'model_type', 'model_size_numeric', 'trait', 'score']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Input dataframe must contain the columns: {required_cols}")

    grouping_cols = ['q_variant', 'model', 'model_type', 'model_size_numeric', 'trait']
    
    trait_stats = df.groupby(grouping_cols)['score'].agg(['mean', 'std']).reset_index()
    trait_stats.rename(columns={'model_size_numeric': 'model_size'}, inplace=True)
    
    return trait_stats

def prepare_question_level_data(df_question: pd.DataFrame) -> pd.DataFrame:
    """Prepares question-level data by calculating mean std and perplexity."""
    grouping_cols = ['q_variant', 'model', 'model_type', 'model_size_numeric', 'trait']
    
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

def run_comparative_analyses(trait_stats_v1, trait_stats_v2, 
                             q_stats_v1, q_stats_v2,
                             traits, variant_names, **kwargs):
    """
    Runs direct statistical comparisons between two questionnaire variants.
    """
    v1_name, v2_name = variant_names
    print("\n" + "#"*80)
    print(f"### Direct Comparative Analyses ({v1_name} vs. {v2_name}) ###")
    print("#"*80)

    # --- Test 1: Difference in Correlation Strengths (Fisher's z-transformation) ---
    print("\n--- A. Test for Significant Difference in Scaling Trends (Slopes) ---")
    
    comparison_results = []
    metrics = ['mean', 'mean_question_std', 'mean_perplexity']
    
    for metric in metrics:
        data_v1 = trait_stats_v1 if metric == 'mean' else q_stats_v1
        data_v2 = trait_stats_v2 if metric == 'mean' else q_stats_v2
        
        if data_v1.empty or data_v2.empty or metric not in data_v1.columns or metric not in data_v2.columns:
            continue

        for trait in traits:
            trend_v1 = data_v1[data_v1['trait'] == trait].dropna(subset=[metric])
            trend_v2 = data_v2[data_v2['trait'] == trait].dropna(subset=[metric])
            
            n1, n2 = len(trend_v1), len(trend_v2)
            
            if n1 < 4 or n2 < 4:
                continue

            rho1, _ = spearmanr(trend_v1['model_size'], trend_v1[metric])
            rho2, _ = spearmanr(trend_v2['model_size'], trend_v2[metric])
            
            p_value = compare_correlation_coefficients(rho1, n1, rho2, n2)
            
            comparison_results.append({
                'Metric': metric,
                'Trait': trait,
                f'Rho ({v1_name})': rho1,
                f'Rho ({v2_name})': rho2,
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

def run_aggregated_analyses(trait_stats_v1, trait_stats_v2,
                           q_stats_v1, q_stats_v2,
                           variant_names):
    """
    Tests for main effect and slope differences on metrics aggregated across traits.
    This function now produces two separate tables for clarity.
    """
    v1_name, v2_name = variant_names
    s_v1_name = ''.join(e for e in v1_name if e.isalnum())
    s_v2_name = ''.join(e for e in v2_name if e.isalnum())

    print("\n" + "#"*80)
    print(f"### Aggregated Analyses Across All Traits ({v1_name} vs. {v2_name}) ###")
    print("#"*80)

    positive_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    neurotic_dark_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']

    analyses_to_run = [
        ('mean', 'Mean Score (Positive Traits)', 
         trait_stats_v1[trait_stats_v1['trait'].isin(positive_traits)], 
         trait_stats_v2[trait_stats_v2['trait'].isin(positive_traits)]),
        ('mean', 'Mean Score (Neurotic/Dark)', 
         trait_stats_v1[trait_stats_v1['trait'].isin(neurotic_dark_traits)], 
         trait_stats_v2[trait_stats_v2['trait'].isin(neurotic_dark_traits)]),
        ('mean_question_std', 'Mean Question-level STD', q_stats_v1, q_stats_v2),
        ('mean_perplexity', 'Mean Question-level Perplexity', q_stats_v1, q_stats_v2)
    ]
    
    main_effect_results = []
    slope_diff_results = []

    for metric, title, df_v1, df_v2 in analyses_to_run:
        if df_v1.empty or df_v2.empty or metric not in df_v1.columns or metric not in df_v2.columns:
            continue

        agg_v1 = df_v1.groupby(['model', 'model_size'])[metric].mean().reset_index()
        agg_v2 = df_v2.groupby(['model', 'model_size'])[metric].mean().reset_index()

        # --- 1. Main Effect (Wilcoxon) ---
        paired_data = pd.merge(agg_v1, agg_v2, on='model', suffixes=(f'_{s_v1_name}', f'_{s_v2_name}'))
        
        wilcoxon_p = np.nan
        direction = "N/A"
        if len(paired_data) > 1:
            try:
                _, wilcoxon_p = wilcoxon(paired_data[f'{metric}_{s_v1_name}'], paired_data[f'{metric}_{s_v2_name}'])
                median_v1 = paired_data[f'{metric}_{s_v1_name}'].median()
                median_v2 = paired_data[f'{metric}_{s_v2_name}'].median()
                if median_v2 > median_v1:
                    direction = f"{v2_name} > {v1_name}"
                elif median_v2 < median_v1:
                    direction = f"{v2_name} < {v1_name}"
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

        # --- 2. Slope Difference (Fisher's z) ---
        fisher_p = np.nan
        rho1, rho2 = np.nan, np.nan
        n1, n2 = len(agg_v1), len(agg_v2)
        if n1 >= 4 and n2 >= 4:
            rho1, _ = spearmanr(agg_v1['model_size'], agg_v1[metric])
            rho2, _ = spearmanr(agg_v2['model_size'], agg_v2[metric])
            fisher_p = compare_correlation_coefficients(rho1, n1, rho2, n2)

        slope_diff_results.append({
            'Metric': title,
            f'Rho ({v1_name})': rho1,
            f'Rho ({v2_name})': rho2,
            'P-Value (Diff)': fisher_p
        })

    # --- Print Main Effect Results ---
    print("\n--- 1. Aggregated Main Effect (Wilcoxon Signed-Rank Test) ---")
    print("Tests if one variant consistently yields higher/lower scores across all models.")
    if main_effect_results:
        main_effect_df = pd.DataFrame(main_effect_results)
        main_effect_df['Significant (p<0.05)'] = main_effect_df['P-Value'] < 0.05
        main_effect_df.loc[main_effect_df['Significant (p<0.05)'] == False, 'Direction of Shift'] = "-"
        print(main_effect_df.to_string(index=False, float_format="%.4f"))

    # --- Print Slope Difference Results ---
    print("\n\n--- 2. Aggregated Scaling Trend Difference (Fisher's z-test) ---")
    print("Tests if the correlation with model size is significantly different between variants.")
    if slope_diff_results:
        slope_diff_df = pd.DataFrame(slope_diff_results)
        print(slope_diff_df.to_string(index=False, float_format="%.4f"))


def run_main_effect_analysis(trait_stats_v1, trait_stats_v2,
                             q_stats_v1, q_stats_v2,
                             traits, variant_names):
    """
    Tests for a main effect of questionnaire variant using the Wilcoxon signed-rank test.
    """
    v1_name, v2_name = variant_names
    print("\n" + "#"*80)
    print(f"### Main Effect of Questionnaire Variant ({v1_name} vs. {v2_name}) ###")
    print("#"*80)
    print("This test checks if one variant causes a consistent shift in scores/metrics across all models.")

    metrics_to_test = [
        ('mean', 'Mean Trait Score', trait_stats_v1, trait_stats_v2),
        ('mean_question_std', 'Mean Question-level STD', q_stats_v1, q_stats_v2),
        ('mean_perplexity', 'Mean Question-level Perplexity', q_stats_v1, q_stats_v2)
    ]

    for metric, title, df_v1, df_v2 in metrics_to_test:
        print(f"\n--- Metric: {title} ---")

        if df_v1.empty or df_v2.empty or metric not in df_v1.columns or metric not in df_v2.columns:
            print("Data not available for this metric.")
            continue
        
        paired_data = pd.merge(
            df_v1,
            df_v2,
            on=['model', 'trait'],
            suffixes=(f'_{v1_name}', f'_{v2_name}')
        )
        
        results = []
        for trait in traits:
            trait_pairs = paired_data[paired_data['trait'] == trait]
            if len(trait_pairs) < 2:
                stat, p_value, direction = np.nan, np.nan, "N/A"
            else:
                stat, p_value = wilcoxon(trait_pairs[f'{metric}_{v1_name}'], trait_pairs[f'{metric}_{v2_name}'])
                
                median_v1 = trait_pairs[f'{metric}_{v1_name}'].median()
                median_v2 = trait_pairs[f'{metric}_{v2_name}'].median()
                if median_v2 > median_v1:
                    direction = f"{v2_name} > {v1_name}"
                elif median_v2 < median_v1:
                    direction = f"{v2_name} < {v1_name}"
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
    Main function to run statistical comparisons between questionnaire variants.
    """
    parser = argparse.ArgumentParser(description="Compare scaling trends between two questionnaire variants.")
    parser.add_argument('--questionnaire_pair', type=str, default='ALL', choices=['BFI', 'SD3', 'ALL'],
                        help="The questionnaire pair to compare (e.g., 'BFI' for BFI vs. BFI-LLM, or 'ALL' for combined). Default: 'ALL'.")
    parser.add_argument('--personas', type=str, default='assistant',
                        help="Comma-separated list of personas to analyze (default: 'assistant').")

    args = parser.parse_args()

    # Define file paths and names based on the selected pair
    base_dir = "analyses/pre-processed"
    
    if args.questionnaire_pair == 'ALL':
        base_files = [os.path.join(base_dir, f) for f in ["BFI_trait_level_scale.csv", "SD3_trait_level_scale.csv"]]
        variant_files = [os.path.join(base_dir, f) for f in ["BFI-LLM_trait_level_scale.csv", "SD3-LLM_trait_level_scale.csv"]]
        name_base = "Original"
        name_variant = "LLM-Paraphrased"
        
        # Load and concatenate all base files
        all_trait_base = []
        all_question_base = []
        for f in base_files:
            if not os.path.exists(f):
                print(f"Warning: Base file not found at {f}. Skipping.", file=sys.stderr)
                continue
            trait_df, question_df = load_data(f, name_base)
            all_trait_base.append(trait_df)
            if question_df is not None:
                all_question_base.append(question_df)
        
        # Load and concatenate all variant files
        all_trait_variant = []
        all_question_variant = []
        for f in variant_files:
            if not os.path.exists(f):
                print(f"Warning: Variant file not found at {f}. Skipping.", file=sys.stderr)
                continue
            trait_df, question_df = load_data(f, name_variant)
            all_trait_variant.append(trait_df)
            if question_df is not None:
                all_question_variant.append(question_df)

        if not all_trait_base or not all_trait_variant:
            print("Error: Could not load data for one or both conditions. Exiting.", file=sys.stderr)
            sys.exit(1)

        df_trait_base = pd.concat(all_trait_base, ignore_index=True)
        df_trait_variant = pd.concat(all_trait_variant, ignore_index=True)
        df_question_base = pd.concat(all_question_base, ignore_index=True) if all_question_base else None
        df_question_variant = pd.concat(all_question_variant, ignore_index=True) if all_question_variant else None

    else: # BFI or SD3 case
        if args.questionnaire_pair == 'BFI':
            file_base = os.path.join(base_dir, "BFI_trait_level_scale.csv")
            name_base = "BFI"
            file_variant = os.path.join(base_dir, "BFI-LLM_trait_level_scale.csv")
            name_variant = "BFI-LLM"
        elif args.questionnaire_pair == 'SD3':
            file_base = os.path.join(base_dir, "SD3_trait_level_scale.csv")
            name_base = "SD3"
            file_variant = os.path.join(base_dir, "SD3-LLM_trait_level_scale.csv")
            name_variant = "SD3-LLM"
        
        # Check if files exist before proceeding
        if not os.path.exists(file_base):
            print(f"Error: Base file not found at {file_base}", file=sys.stderr)
            sys.exit(1)
        if not os.path.exists(file_variant):
            print(f"Error: Variant file not found at {file_variant}", file=sys.stderr)
            sys.exit(1)
        
        df_trait_base, df_question_base = load_data(file_base, name_base)
        df_trait_variant, df_question_variant = load_data(file_variant, name_variant)

    # Combine dataframes
    df_trait_full = pd.concat([df_trait_base, df_trait_variant], ignore_index=True)
    
    df_question_full = None
    if df_question_base is not None and df_question_variant is not None:
        df_question_full = pd.concat([df_question_base, df_question_variant], ignore_index=True)
    else:
        print("\nWarning: Question-level data not available for at least one variant. Skipping question-level analyses.")

    # --- Persona-based Analysis Loop ---
    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"\nRunning analysis for personas: {selected_personas}")

    for persona in selected_personas:
        print("\n" + "#"*80)
        print(f"### Persona: {persona.capitalize()} ###")
        print("#"*80)

        # Filter data for the current persona
        df_trait_persona = df_trait_full[df_trait_full['persona'] == persona]
        if df_trait_persona.empty:
            print(f"No data found for persona '{persona}'. Skipping.")
            continue

        traits = PlotConfig.get_ordered_traits(df_trait_persona['trait'].unique().tolist())
        
        # Prepare data
        trait_stats = prepare_trait_level_data(df_trait_persona)
        
        q_stats = pd.DataFrame()
        if df_question_full is not None:
            df_question_persona = df_question_full[df_question_full['persona'] == persona]
            if not df_question_persona.empty:
                q_stats = prepare_question_level_data(df_question_persona)

        # Split stats by variant
        trait_stats_v1 = trait_stats[trait_stats['q_variant'] == name_base]
        trait_stats_v2 = trait_stats[trait_stats['q_variant'] == name_variant]
        
        q_stats_v1 = q_stats[q_stats['q_variant'] == name_base] if not q_stats.empty else pd.DataFrame()
        q_stats_v2 = q_stats[q_stats['q_variant'] == name_variant] if not q_stats.empty else pd.DataFrame()
        
        variant_names = (name_base, name_variant)

        # Run analyses
        run_comparative_analyses(
            trait_stats_v1, trait_stats_v2,
            q_stats_v1, q_stats_v2,
            traits, variant_names
        )

        run_main_effect_analysis(
            trait_stats_v1, trait_stats_v2,
            q_stats_v1, q_stats_v2,
            traits, variant_names
        )

        # Run aggregated analyses
        run_aggregated_analyses(
            trait_stats_v1, trait_stats_v2,
            q_stats_v1, q_stats_v2,
            variant_names
        )


if __name__ == "__main__":
    main() 