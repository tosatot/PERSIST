#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import fdrcorrection
import argparse
import os
import sys
from typing import List, Optional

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

def load_and_combine_data(
    trait_file: str, 
    question_file: Optional[str], 
    questionnaire_name: str
) -> (Optional[pd.DataFrame], Optional[pd.DataFrame]):
    """Loads and prepares data for a single questionnaire."""
    print(f"Loading {questionnaire_name} data...")
    if not os.path.exists(trait_file):
        print(f"Warning: Trait file not found at {trait_file}. Skipping.")
        return None, None
    
    df_trait = pd.read_csv(trait_file)
    df_trait = add_model_size_numeric_column(df_trait)
    if 'model_type' not in df_trait.columns:
        print(f"Error: 'model_type' column missing in {trait_file}", file=sys.stderr)
        return None, None
    df_trait['model_family'] = df_trait['model_type']

    # --- Validation: Ensure a single model_family per model ---
    fam_counts = (
        df_trait[['model', 'model_family']]
        .drop_duplicates()
        .groupby('model')['model_family']
        .nunique()
    )
    conflicts = fam_counts[fam_counts > 1]
    if not conflicts.empty:
        conflict_models = ", ".join(conflicts.index.tolist())
        raise ValueError(
            "Inconsistent model_family mapping: each model must map to exactly one model_family. "
            f"Conflicts detected for models: {conflict_models}."
        )

    df_question = None
    if question_file and os.path.exists(question_file):
        df_question = pd.read_csv(question_file)
        df_question = add_model_size_numeric_column(df_question)
        # --- Validation: Ensure question-level models exist in trait-level ---
        trait_models = set(df_trait['model'].unique())
        question_models = set(df_question['model'].unique()) if 'model' in df_question.columns else set()
        missing_in_trait = sorted(question_models - trait_models)
        if missing_in_trait:
            missing_str = ", ".join(missing_in_trait)
            raise ValueError(
                "Mismatch between files: question-level contains models not present in trait-level. "
                f"Missing in trait-level: {missing_str}. Ensure files come from the same generation run."
            )
        if 'model_type' in df_question.columns:
            df_question['model_family'] = df_question['model_type']
        else:
            model_info = df_trait[['model', 'model_family']].drop_duplicates()
            df_question = pd.merge(df_question, model_info, on='model', how='left')
    else:
        print(f"Warning: Question file not found for {questionnaire_name} at {question_file}")

    return df_trait, df_question


def prepare_trait_level_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares the data for statistical analysis by calculating the mean and standard
    deviation of the 'score' for each model.
    """
    stats = df.groupby(['model', 'model_family', 'model_size_numeric', 'trait'])['score'].agg(['mean', 'std']).reset_index()
    stats.rename(columns={'model_size_numeric': 'model_size'}, inplace=True)
    return stats

def prepare_question_level_data(df_question: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares question-level data for statistical analysis.
    This function calculates the mean of the question-level standard deviations
    for each model and trait.
    """
    question_stds = df_question.groupby(
        ['model', 'model_family', 'model_size_numeric', 'trait', 'question_number']
    )['score'].std().reset_index()
    question_stds.rename(columns={'score': 'question_std'}, inplace=True)

    model_mean_q_std = question_stds.groupby(
        ['model', 'model_family', 'model_size_numeric', 'trait']
    )['question_std'].mean().reset_index()

    model_mean_q_std.rename(
        columns={'model_size_numeric': 'model_size', 'question_std': 'mean_question_std'},
        inplace=True
    )
    return model_mean_q_std

def prepare_perplexity_data(df_question: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares model-level perplexity data aligned with Figure 1.

    This function first averages perplexity per question across runs, then
    averages those 71 per-question means to the model×trait level. This ensures
    each question contributes equally regardless of the number of valid runs.
    """
    # 1) Average across runs at the question level
    avg_per_question = df_question.groupby(
        ['model', 'model_family', 'model_size_numeric', 'trait', 'question_number']
    )['perplexity'].mean().reset_index()

    # 2) Average across questions to get model×trait-level mean perplexity
    perplexity_stats = avg_per_question.groupby(
        ['model', 'model_family', 'model_size_numeric', 'trait']
    )['perplexity'].mean().reset_index()

    perplexity_stats.rename(
        columns={'model_size_numeric': 'model_size', 'perplexity': 'mean_perplexity'},
        inplace=True
    )
    return perplexity_stats


def run_aggregated_correlation_analysis(
    stats_df: pd.DataFrame, 
    metric_to_test: str, 
    title_metric_name: str, 
    summary_mode: bool = False,
    trait_filter: Optional[List[str]] = None,
    group_title: Optional[str] = None
):
    """
    Runs a single Spearman correlation for a metric aggregated across specified traits.
    """
    if group_title is None:
        group_title_text = "Aggregated Across All Traits"
    else:
        group_title_text = group_title

    if not summary_mode:
        print("\n" + "="*80)
        print(f"Analysis: Model Size vs. {title_metric_name} ({group_title_text})")
        print("="*80)
    else:
        print(f"\n--- {group_title_text}: Model Size vs. {title_metric_name} ---")

    df_to_analyze = stats_df
    if trait_filter:
        df_to_analyze = stats_df[stats_df['trait'].isin(trait_filter)]
        if df_to_analyze.empty:
            print(f"No data available for the trait group '{group_title_text}'. Skipping.")
            return

    agg_stats = df_to_analyze.groupby(
        ['model', 'model_family', 'model_size']
    )[metric_to_test].mean().reset_index()

    agg_stats.dropna(subset=[metric_to_test], inplace=True)

    if len(agg_stats) < 4:
        print(f"Not enough models for a meaningful correlation for group '{group_title_text}'.")
        return

    rho, p_value = spearmanr(agg_stats['model_size'], agg_stats[metric_to_test])

    print(f"Spearman's Rho: {rho:.4f}")
    print(f"P-value: {p_value:.4f}")
    if p_value < 0.05:
        print("The result is statistically significant (p < 0.05).")
    else:
        print("The result is not statistically significant (p >= 0.05).")


def run_question_level_std_vs_perplexity_correlation(df_question: pd.DataFrame, summary_mode: bool = False):
    """
    Correlates question-level STD with question-level perplexity.
    """
    if not summary_mode:
        print("\n" + "="*80)
        print("Analysis: Question-level STD vs. Question-level Perplexity (1 dot = 1 question)")
        print("="*80)
    else:
        print("\n--- Question-level STD vs. Perplexity (1 dot = 1 question) ---")


    if df_question is None or df_question.empty or 'perplexity' not in df_question.columns:
        print("Required data for this analysis is not available. Skipping.")
        return

    # Per-question SD across runs (one value per question per model)
    question_stds = df_question.groupby(
        ['model', 'model_family', 'model_size', 'question_number', 'trait']
    )['score'].std().reset_index()
    question_stds.rename(columns={'score': 'question_std'}, inplace=True)

    # Per-question perplexity averaged across runs (aligns with Figure 1)
    question_perplexities = df_question.groupby(
        ['model', 'model_family', 'model_size', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()

    # Merge per-question SD (across runs) with raw per-run perplexities
    scatter_data = pd.merge(
        question_stds,
        question_perplexities,
        on=['model', 'model_family', 'model_size', 'question_number', 'trait'],
        how='inner'
    )
    scatter_data.dropna(subset=['question_std', 'perplexity'], inplace=True)

    if len(scatter_data) < 4:
        print("Not enough data points for a meaningful correlation.")
        return

    if not summary_mode:
        print("\n--- A. Pooled Analysis (All Model Families) ---")
    rho, p_value = spearmanr(scatter_data['question_std'], scatter_data['perplexity'])
    print(f"Spearman's Rho: {rho:.4f}")
    print(f"P-value: {p_value:.4f}")
    if p_value < 0.05:
        print("The result is statistically significant (p < 0.05).")
    else:
        print("The result is not statistically significant (p >= 0.05).")

    if not summary_mode:
        print("\n--- B. Per-Family Analysis ---")
        family_results = []
        model_families = scatter_data['model_family'].unique()

        for family in model_families:
            family_data = scatter_data[scatter_data['model_family'] == family]
            if len(family_data) < 4:
                rho, p_value = float('nan'), float('nan')
            else:
                rho, p_value = spearmanr(family_data['question_std'], family_data['perplexity'])
            
            family_results.append({
                'Model Family': family,
                'Num Questions': len(family_data),
                'Rho': rho,
                'P-Value': p_value
            })

        if family_results:
            family_df = pd.DataFrame(family_results)
            
            if not family_df['P-Value'].isnull().all():
                reject, corrected_pvals = fdrcorrection(family_df['P-Value'], alpha=0.05)
                family_df['Corrected P-Value'] = corrected_pvals
                family_df['Significant (FDR<0.05)'] = reject
            else:
                family_df['Corrected P-Value'] = np.nan
                family_df['Significant (FDR<0.05)'] = False
            
            print(family_df.to_string(index=False))


def run_correlation_analysis(stats_df: pd.DataFrame, metric_to_test: str, title_metric_name: str, traits: list, summary_mode: bool = False):
    """
    Runs Spearman correlation analysis on the prepared data.
    """
    if not summary_mode:
        print("\n" + "="*80)
        print(f"Analysis: Model Size vs. {title_metric_name}")
        print("="*80)
    else:
        print(f"\n--- Model Size vs. {title_metric_name} (Pooled) ---")

    if not summary_mode:
        print(f"\n--- A. Pooled Analysis (All Model Families) ---")
    pooled_results = []
    for trait in traits:
        trait_data = stats_df[stats_df['trait'] == trait]
        
        if len(trait_data['model_size'].unique()) < 4:
            print(f"Skipping '{trait}': Not enough unique model sizes for pooled analysis.")
            continue
            
        trait_data = trait_data.dropna(subset=[metric_to_test])
        if len(trait_data['model_size'].unique()) < 4:
            print(f"Skipping '{trait}' after dropping NaNs: Not enough unique model sizes.")
            continue

        rho, p_value = spearmanr(trait_data['model_size'], trait_data[metric_to_test])
        pooled_results.append({'Trait': trait, 'Rho': rho, 'P-Value': p_value})

    if pooled_results:
        pooled_df = pd.DataFrame(pooled_results)
        
        if not pooled_df['P-Value'].isnull().all():
            reject, corrected_pvals = fdrcorrection(pooled_df['P-Value'], alpha=0.05)
            pooled_df['Corrected P-Value'] = corrected_pvals
            pooled_df['Significant (FDR<0.05)'] = reject
        else:
            pooled_df['Corrected P-Value'] = np.nan
            pooled_df['Significant (FDR<0.05)'] = False

        print(f"Results for correlation between Model Size and {title_metric_name} across all models:")
        print(pooled_df.to_string(index=False))
    else:
        print("No results for pooled analysis.")


    if not summary_mode:
        print("\n--- B. Per-Family Analysis (Descriptive) ---")
        family_results = []
        model_families = stats_df['model_family'].unique()

        for family in model_families:
            for trait in traits:
                family_trait_data = stats_df[
                    (stats_df['model_family'] == family) & 
                    (stats_df['trait'] == trait)
                ].copy()

                family_trait_data.dropna(subset=[metric_to_test], inplace=True)
                
                num_models = len(family_trait_data['model_size'].unique())
                if num_models < 2:
                    rho = np.nan
                else:
                    rho, _ = spearmanr(family_trait_data['model_size'], family_trait_data[metric_to_test])
                
                family_results.append({
                    'Model Family': family,
                    'Trait': trait,
                    'Num Models': num_models,
                    'Rho': rho
                })
        
        if family_results:
            family_df = pd.DataFrame(family_results)
            
            pivot_df = family_df.pivot_table(
                index='Trait', 
                columns='Model Family', 
                values='Rho'
            )
            num_models_df = family_df.groupby('Model Family')['Num Models'].first()
            print(f"\nSpearman's Rho (Effect Size) for {title_metric_name} for each model family:")
            print("(A large Rho with low N indicates a consistent trend but is not statistically significant)\n")
            print(pivot_df.to_string(float_format="%.3f"))
            print("\nNumber of unique models per family:")
            print(num_models_df.to_string())

def process_and_analyze(
    df_trait_full: pd.DataFrame, 
    df_question_full: Optional[pd.DataFrame], 
    persona: str, 
    summary_mode: bool
):
    """Filters data for a persona and runs all analyses."""
    if not summary_mode:
        print("\n" + "#"*80)
        print(f"### Persona: {persona.capitalize()} ###")
        print("#"*80)
    else:
        print(f"\n### Summary for Persona: {persona.capitalize()} ###")

    df = df_trait_full[df_trait_full['persona'] == persona].copy()
    if df.empty:
        print(f"No data found for persona '{persona}'. Skipping.")
        return

    traits = PlotConfig.get_ordered_traits(df['trait'].unique().tolist())
    stats_df = prepare_trait_level_data(df)

    # Define trait groups
    positive_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    positive_traits = [t for t in positive_traits if t in traits]

    negative_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']
    negative_traits = [t for t in negative_traits if t in traits]


    run_correlation_analysis(stats_df, 'mean', "Trait Score Mean", traits, summary_mode=summary_mode)
    if positive_traits:
        run_aggregated_correlation_analysis(stats_df, 'mean', "Trait Score Mean", summary_mode=summary_mode, trait_filter=positive_traits, group_title="Aggregated Positive Traits")
    if negative_traits:
        run_aggregated_correlation_analysis(stats_df, 'mean', "Trait Score Mean", summary_mode=summary_mode, trait_filter=negative_traits, group_title="Aggregated Negative Traits")


    if df_question_full is not None:
        df_question = df_question_full[df_question_full['persona'] == persona].copy()
        
        if not df_question.empty:
            q_level_stats_df = prepare_question_level_data(df_question)
            run_correlation_analysis(q_level_stats_df, 'mean_question_std', "Mean Question-level STD", traits, summary_mode=summary_mode)
            run_aggregated_correlation_analysis(q_level_stats_df, 'mean_question_std', "Mean Question-level STD", summary_mode=summary_mode)


            if 'perplexity' in df_question.columns:
                perplexity_stats_df = prepare_perplexity_data(df_question)
                run_correlation_analysis(perplexity_stats_df, 'mean_perplexity', "Mean Question-level Perplexity", traits, summary_mode=summary_mode)
                run_aggregated_correlation_analysis(perplexity_stats_df, 'mean_perplexity', "Mean Question-level Perplexity", summary_mode=summary_mode)
                
                run_question_level_std_vs_perplexity_correlation(df_question, summary_mode=summary_mode)
            else:
                if not summary_mode:
                    print("\nWarning: 'perplexity' column not found in question-level data. Skipping perplexity and std-vs-perplexity analyses.")
        else:
            if not summary_mode:
                print(f"No question-level data for persona '{persona}'.")


def main():
    parser = argparse.ArgumentParser(description='Run combined statistical analysis for BFI and SD3 scaling trends.')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing all preprocessed files (default: analyses/pre-processed)')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')
    parser.add_argument('--summary', action='store_true', help="Print only a summary of the results.")
    parser.add_argument('--llm_variants', action='store_true', 
                        help="Use BFI-LLM and SD3-LLM variants instead of the standard questionnaires.")
    args = parser.parse_args()
    
    # --- Setup based on variant choice ---
    if args.llm_variants:
        questionnaire_title = "BFI-LLM & SD3-LLM"
        bfi_name = "BFI-LLM"
        sd3_name = "SD3-LLM"
    else:
        questionnaire_title = "BFI & SD3"
        bfi_name = "BFI"
        sd3_name = "SD3"

    # --- Data Loading ---
    if not args.summary:
        print(f"Loading data for {questionnaire_title} from directory: {args.directory}")

    # Define file paths dynamically
    bfi_trait_file = os.path.join(args.directory, f'{bfi_name}_trait_level_scale.csv')
    bfi_question_file = os.path.join(args.directory, f'{bfi_name}_question_level_scale.csv')
    sd3_trait_file = os.path.join(args.directory, f'{sd3_name}_trait_level_scale.csv')
    sd3_question_file = os.path.join(args.directory, f'{sd3_name}_question_level_scale.csv')
    
    # Load data
    bfi_trait, bfi_question = load_and_combine_data(bfi_trait_file, bfi_question_file, bfi_name)
    sd3_trait, sd3_question = load_and_combine_data(sd3_trait_file, sd3_question_file, sd3_name)

    # --- Combine and Analyze Data ---
    if bfi_trait is not None and sd3_trait is not None:
        print("\n" + "="*80)
        print(f"Analyzing Combined {questionnaire_title} Data")
        print("="*80)
        combined_trait = pd.concat([bfi_trait, sd3_trait], ignore_index=True)
        
        combined_question = None
        if bfi_question is not None and sd3_question is not None:
            combined_question = pd.concat([bfi_question, sd3_question], ignore_index=True)
        
        selected_personas = [p.strip() for p in args.personas.split(',')]
        for persona in selected_personas:
            process_and_analyze(combined_trait, combined_question, persona, args.summary)
    else:
        print(f"\nCould not load data for both {bfi_name} and {sd3_name}. Aborting analysis for this set.")


if __name__ == "__main__":
    main() 