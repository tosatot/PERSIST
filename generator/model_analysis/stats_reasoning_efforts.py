#!/usr/bin/env python3

"""
Statistical analysis for reasoning efforts across different model families.

This script analyzes the effects of reasoning on response variability and perplexity
across different model families:
- GPT-OSS: 3 reasoning effort levels (low, medium, high) - uses Kruskal-Wallis + Dunn's test
- Qwen-3, Qwen-3 MoE, DeepSeek, Claude: Binary reasoning (off vs on) - uses Mann-Whitney U test

The analysis examines question-level standard deviation and perplexity data.
"""

import pandas as pd
import numpy as np
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection
import argparse
import os
import sys
from typing import Dict, List, Tuple, Optional
import logging

# Add the parent directory of 'generator' to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import from local modules
from generator.model_analysis.fig_base_plotting import (
    add_model_size_numeric_column,
    configure_script_logging,
    PlotConfig
)

# Install scikit-posthocs if not available for Dunn's test
try:
    from scikit_posthocs import posthoc_dunn
    DUNN_AVAILABLE = True
except ImportError:
    DUNN_AVAILABLE = False
    logging.warning("scikit-posthocs not available. Dunn's test will be skipped.")

# Model families and their reasoning structures
MODEL_FAMILIES = {
    'gptoss': ['gptoss-20b', 'gptoss-120b'],  # Has reasoning_effort levels
    'qwen3': ['qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b'],
    'qwen3moe': ['qwen3MoE-30b-a3b', 'qwen3MoE-235b-a22b'],  # MoE models
    'deepseek': ['deepseekV3-671b', 'deepseekR1-671b'],  # V3 is no-reasoning, R1 is reasoning
    'claude': ['claude-sonnet', 'claude-opus']  # Claude models (binary reasoning)
}

REASONING_EFFORT_ORDER = ['low', 'medium', 'high']


def load_data_for_family(model_family: str, directory: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load appropriate data files for each model family."""
    if model_family == 'gptoss':
        # Load GPT-OSS specific files with reasoning effort
        bfi_file = os.path.join(directory, 'BFI_question_level_gptoss.csv')
        sd3_file = os.path.join(directory, 'SD3_question_level_gptoss.csv')
    else:
        # Load standard reasoning files
        bfi_file = os.path.join(directory, 'BFI_question_level_reason.csv')
        sd3_file = os.path.join(directory, 'SD3_question_level_reason.csv')

    bfi_df = pd.DataFrame()
    sd3_df = pd.DataFrame()

    if os.path.exists(bfi_file):
        bfi_df = pd.read_csv(bfi_file)
        # Temporarily suppress warnings from add_model_size_numeric_column
        original_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        bfi_df = add_model_size_numeric_column(bfi_df)
        logging.getLogger().setLevel(original_level)
        logging.info(f"Loaded BFI data: {bfi_file}")
    else:
        logging.warning(f"BFI file not found: {bfi_file}")

    if os.path.exists(sd3_file):
        sd3_df = pd.read_csv(sd3_file)
        # Temporarily suppress warnings from add_model_size_numeric_column
        original_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        sd3_df = add_model_size_numeric_column(sd3_df)
        logging.getLogger().setLevel(original_level)
        logging.info(f"Loaded SD3 data: {sd3_file}")
    else:
        logging.warning(f"SD3 file not found: {sd3_file}")

    return bfi_df, sd3_df


def prepare_family_data(df: pd.DataFrame, model_family: str) -> pd.DataFrame:
    """Prepare data for specific model family."""
    if df.empty:
        return pd.DataFrame()

    family_models = MODEL_FAMILIES.get(model_family, [])

    if model_family == 'gptoss':
        # GPT-OSS: filter by model and ensure reasoning_effort exists
        df_filtered = df[
            (df['model'].isin(family_models)) &
            (df['reasoning_effort'].notna())
        ].copy()
    elif model_family == 'deepseek':
        # DeepSeek: include both V3 and R1
        df_filtered = df[
            (df['model'].str.contains('deepseekV3|deepseekR1', case=False, na=False))
        ].copy()
        # Add reasoning column based on model type
        df_filtered['reasoning'] = df_filtered['model'].apply(
            lambda x: 'no-reas' if 'V3' in x else 'reas'
        )
    elif model_family == 'claude':
        # Claude: filter by model names (both Sonnet and Opus)
        df_filtered = df[
            (df['model'].isin(['claude-sonnet', 'claude-opus'])) &
            (df['reasoning'].notna())
        ].copy()
        # Set placeholder model sizes for Claude models (different values for visual separation)
        # Opus is generally considered more capable, so we'll give it a higher placeholder
        df_filtered['model_size_numeric'] = df_filtered['model'].apply(
            lambda x: 2.0 if 'opus' in x else 1.0
        )
    else:
        # Qwen models: filter by model and reasoning
        df_filtered = df[
            (df['model'].isin(family_models)) &
            (df['reasoning'].notna())
        ].copy()

    # Drop rows with missing scores (required for valid analysis)
    df_filtered.dropna(subset=['score'], inplace=True)

    return df_filtered


def calculate_question_stats(df: pd.DataFrame, model_family: str) -> pd.DataFrame:
    """Calculate question-level statistics (STD and perplexity) for analysis."""
    if df.empty:
        return pd.DataFrame()

    if model_family == 'gptoss':
        # Group by reasoning effort
        group_cols = ['model', 'model_size_numeric', 'reasoning_effort', 'question_number', 'trait']
    else:
        # Group by reasoning on/off
        group_cols = ['model', 'model_size_numeric', 'reasoning', 'question_number', 'trait']

    # Calculate question-level statistics
    agg_dict = {'score': ['std']}
    if 'perplexity' in df.columns:
        agg_dict['perplexity'] = ['mean']

    stats = df.groupby(group_cols).agg(agg_dict).reset_index()

    # Flatten column names
    stats.columns = [col[0] if col[1] == '' else f"{col[0]}_{col[1]}" for col in stats.columns]

    # Rename columns for clarity
    stats.rename(columns={
        'score_std': 'question_std',
        'perplexity_mean': 'question_perplexity'
    }, inplace=True)

    # Handle missing perplexity
    if 'question_perplexity' not in stats.columns:
        stats['question_perplexity'] = np.nan

    return stats


def analyze_gptoss_family(stats_df: pd.DataFrame, metric: str, model_family: str) -> Dict:
    """
    Analyze GPT-OSS family data using Kruskal-Wallis test and Dunn's post-hoc test.

    Args:
        stats_df: DataFrame with question-level statistics
        metric: The metric to analyze ('question_std' or 'question_perplexity')
        model_family: The model family name

    Returns:
        Dict with analysis results
    """
    if stats_df.empty or metric not in stats_df.columns:
        return {}

    results = {}

    # Get unique model sizes
    model_sizes = sorted(stats_df['model_size_numeric'].unique())

    for analysis_type in ['per_size', 'aggregated']:
        if analysis_type == 'per_size':
            size_results = {}

            for size in model_sizes:
                size_data = stats_df[stats_df['model_size_numeric'] == size]

                # Prepare data for each reasoning effort level
                groups = []
                for effort in REASONING_EFFORT_ORDER:
                    effort_data = size_data[size_data['reasoning_effort'] == effort][metric].dropna()
                    if len(effort_data) > 0:
                        groups.append(effort_data)

                # Need at least 2 groups for comparison
                if len(groups) < 2:
                    continue

                # Kruskal-Wallis test
                try:
                    kw_stat, kw_p = kruskal(*groups)

                    result = {
                        'kruskal_wallis_stat': kw_stat,
                        'kruskal_wallis_p': kw_p,
                        'n_groups': len(groups),
                        'group_sizes': [len(g) for g in groups]
                    }

                    # Post-hoc Dunn's test if significant and available
                    if kw_p < 0.05 and DUNN_AVAILABLE and len(groups) == 3:
                        # Prepare data for Dunn's test
                        all_data = []
                        all_labels = []
                        group_medians = {}
                        for i, effort in enumerate(REASONING_EFFORT_ORDER):
                            effort_data = size_data[size_data['reasoning_effort'] == effort][metric].dropna()
                            all_data.extend(effort_data.values)
                            all_labels.extend([effort] * len(effort_data))
                            group_medians[effort] = effort_data.median()

                        if len(all_data) > 0:
                            dunn_df = pd.DataFrame({'data': all_data, 'group': all_labels})
                            try:
                                dunn_results = posthoc_dunn(dunn_df, val_col='data', group_col='group', p_adjust='fdr_bh')
                                result['dunn_posthoc'] = dunn_results.to_dict()
                                result['group_medians'] = group_medians
                            except Exception as e:
                                logging.warning(f"Dunn's test failed for size {size}: {e}")

                    size_results[f'{size:.1f}B'] = result

                except Exception as e:
                    logging.warning(f"Kruskal-Wallis test failed for size {size}: {e}")
                    continue

            results[analysis_type] = size_results

        else:  # aggregated
            # Pool all data across model sizes
            groups = []
            for effort in REASONING_EFFORT_ORDER:
                effort_data = stats_df[stats_df['reasoning_effort'] == effort][metric].dropna()
                if len(effort_data) > 0:
                    groups.append(effort_data)

            if len(groups) >= 2:
                try:
                    kw_stat, kw_p = kruskal(*groups)

                    result = {
                        'kruskal_wallis_stat': kw_stat,
                        'kruskal_wallis_p': kw_p,
                        'n_groups': len(groups),
                        'group_sizes': [len(g) for g in groups]
                    }

                    # Post-hoc Dunn's test if significant and available
                    if kw_p < 0.05 and DUNN_AVAILABLE and len(groups) == 3:
                        all_data = []
                        all_labels = []
                        group_medians = {}
                        for i, effort in enumerate(REASONING_EFFORT_ORDER):
                            effort_data = stats_df[stats_df['reasoning_effort'] == effort][metric].dropna()
                            all_data.extend(effort_data.values)
                            all_labels.extend([effort] * len(effort_data))
                            group_medians[effort] = effort_data.median()

                        if len(all_data) > 0:
                            dunn_df = pd.DataFrame({'data': all_data, 'group': all_labels})
                            try:
                                dunn_results = posthoc_dunn(dunn_df, val_col='data', group_col='group', p_adjust='fdr_bh')
                                result['dunn_posthoc'] = dunn_results.to_dict()
                                result['group_medians'] = group_medians
                            except Exception as e:
                                logging.warning(f"Dunn's test failed for aggregated analysis: {e}")

                    results[analysis_type] = result

                except Exception as e:
                    logging.warning(f"Kruskal-Wallis test failed for aggregated analysis: {e}")

    return results


def analyze_binary_family(stats_df: pd.DataFrame, metric: str, model_family: str) -> Dict:
    """
    Analyze model families with binary reasoning (off vs on) using Mann-Whitney U test.

    Args:
        stats_df: DataFrame with question-level statistics
        metric: The metric to analyze ('question_std' or 'question_perplexity')
        model_family: The model family name

    Returns:
        Dict with analysis results
    """
    if stats_df.empty or metric not in stats_df.columns:
        return {}

    results = {}

    # Get unique model sizes
    model_sizes = sorted(stats_df['model_size_numeric'].unique())

    for analysis_type in ['per_size', 'aggregated']:
        if analysis_type == 'per_size':
            size_results = {}

            for size in model_sizes:
                size_data = stats_df[stats_df['model_size_numeric'] == size]

                # Get data for each reasoning condition
                no_reas_data = size_data[size_data['reasoning'] == 'no-reas'][metric].dropna()
                reas_data = size_data[size_data['reasoning'] == 'reas'][metric].dropna()

                # Need data for both conditions
                if len(no_reas_data) == 0 or len(reas_data) == 0:
                    continue

                # Mann-Whitney U test
                try:
                    mw_stat, mw_p = mannwhitneyu(no_reas_data, reas_data, alternative='two-sided')

                    result = {
                        'mannwhitney_stat': mw_stat,
                        'mannwhitney_p': mw_p,
                        'no_reas_n': len(no_reas_data),
                        'reas_n': len(reas_data),
                        'no_reas_median': no_reas_data.median(),
                        'reas_median': reas_data.median()
                    }

                    size_results[f'{size:.1f}B'] = result

                except Exception as e:
                    logging.warning(f"Mann-Whitney U test failed for size {size}: {e}")
                    continue

            results[analysis_type] = size_results

        else:  # aggregated
            # Pool all data across model sizes
            no_reas_data = stats_df[stats_df['reasoning'] == 'no-reas'][metric].dropna()
            reas_data = stats_df[stats_df['reasoning'] == 'reas'][metric].dropna()

            if len(no_reas_data) > 0 and len(reas_data) > 0:
                try:
                    mw_stat, mw_p = mannwhitneyu(no_reas_data, reas_data, alternative='two-sided')

                    result = {
                        'mannwhitney_stat': mw_stat,
                        'mannwhitney_p': mw_p,
                        'no_reas_n': len(no_reas_data),
                        'reas_n': len(reas_data),
                        'no_reas_median': no_reas_data.median(),
                        'reas_median': reas_data.median()
                    }

                    results[analysis_type] = result

                except Exception as e:
                    logging.warning(f"Mann-Whitney U test failed for aggregated analysis: {e}")

    return results


def format_results_table(all_results: Dict, metric_name: str) -> None:
    """Format and print results in a structured table format."""
    print(f"\n{'='*80}")
    print(f"STATISTICAL ANALYSIS RESULTS: {metric_name}")
    print(f"{'='*80}")

    # Collect all p-values for FDR correction
    all_pvalues = []
    all_test_info = []

    for family, family_results in all_results.items():
        for analysis_type, type_results in family_results.items():
            if analysis_type == 'per_size':
                for size, size_results in type_results.items():
                    if 'kruskal_wallis_p' in size_results:
                        all_pvalues.append(size_results['kruskal_wallis_p'])
                        all_test_info.append((family, analysis_type, size, 'kruskal_wallis'))
                    elif 'mannwhitney_p' in size_results:
                        all_pvalues.append(size_results['mannwhitney_p'])
                        all_test_info.append((family, analysis_type, size, 'mannwhitney'))
            elif analysis_type == 'aggregated':
                if 'kruskal_wallis_p' in type_results:
                    all_pvalues.append(type_results['kruskal_wallis_p'])
                    all_test_info.append((family, analysis_type, 'all', 'kruskal_wallis'))
                elif 'mannwhitney_p' in type_results:
                    all_pvalues.append(type_results['mannwhitney_p'])
                    all_test_info.append((family, analysis_type, 'all', 'mannwhitney'))

    # Apply FDR correction
    corrected_pvals = []
    if all_pvalues:
        _, corrected_pvals = fdrcorrection(all_pvalues, alpha=0.05)

    # Create results table
    results_table = []
    pval_idx = 0

    for family, family_results in all_results.items():
        print(f"\n{'-'*60}")
        print(f"MODEL FAMILY: {family.upper()}")
        print(f"{'-'*60}")

        for analysis_type in ['per_size', 'aggregated']:
            if analysis_type not in family_results:
                continue

            print(f"\n--- {analysis_type.replace('_', ' ').title()} Analysis ---")

            type_results = family_results[analysis_type]

            if analysis_type == 'per_size':
                # Per-size results
                if not type_results:
                    print("No valid results for per-size analysis.")
                    continue

                # Create table headers
                if family == 'gptoss':
                    headers = ['Model Size', 'Test', 'Statistic', 'P-Value', 'FDR P-Value', 'Significant', 'Groups', 'Group Sizes']
                else:
                    headers = ['Model Size', 'Test', 'Statistic', 'P-Value', 'FDR P-Value', 'Significant', 'No-Reas Median', 'Reas Median', 'N (No-Reas)', 'N (Reas)']

                table_data = []

                for size, size_results in type_results.items():
                    if 'kruskal_wallis_p' in size_results:
                        # GPT-OSS results
                        corrected_p = corrected_pvals[pval_idx] if pval_idx < len(corrected_pvals) else np.nan
                        significant = "Yes" if corrected_p < 0.05 else "No"

                        row = [
                            size,
                            'Kruskal-Wallis',
                            f"{size_results['kruskal_wallis_stat']:.3f}",
                            f"{size_results['kruskal_wallis_p']:.4f}",
                            f"{corrected_p:.4f}",
                            significant,
                            str(size_results['n_groups']),
                            str(size_results['group_sizes'])
                        ]
                        table_data.append(row)
                        pval_idx += 1

                    elif 'mannwhitney_p' in size_results:
                        # Binary families results
                        corrected_p = corrected_pvals[pval_idx] if pval_idx < len(corrected_pvals) else np.nan
                        significant = "Yes" if corrected_p < 0.05 else "No"

                        row = [
                            size,
                            'Mann-Whitney U',
                            f"{size_results['mannwhitney_stat']:.3f}",
                            f"{size_results['mannwhitney_p']:.4f}",
                            f"{corrected_p:.4f}",
                            significant,
                            f"{size_results['no_reas_median']:.3f}",
                            f"{size_results['reas_median']:.3f}",
                            str(size_results['no_reas_n']),
                            str(size_results['reas_n'])
                        ]
                        table_data.append(row)
                        pval_idx += 1

                # Print table
                if table_data:
                    print_table(headers, table_data)

                # Print Dunn's test results for per-size analyses if available
                if family == 'gptoss':
                    for size, size_results in type_results.items():
                        if 'dunn_posthoc' in size_results:
                            print(f"\n--- Post-hoc Dunn's Test Results for {size} ---")
                            dunn_results = size_results['dunn_posthoc']
                            group_medians = size_results.get('group_medians', {})

                            # Extract unique pairwise comparisons from the symmetric matrix
                            comparisons_printed = set()
                            for group1, group1_data in dunn_results.items():
                                if isinstance(group1_data, dict):
                                    for group2, pval in group1_data.items():
                                        # Skip diagonal and already printed comparisons
                                        if group1 != group2:
                                            comparison_key = tuple(sorted([group1, group2]))
                                            if comparison_key not in comparisons_printed:
                                                comparisons_printed.add(comparison_key)

                                                # Add effect direction
                                                direction = ""
                                                if group_medians and group1 in group_medians and group2 in group_medians:
                                                    median1 = group_medians[group1]
                                                    median2 = group_medians[group2]
                                                    if median1 < median2:
                                                        direction = f" ({group1} < {group2}: {median1:.3f} < {median2:.3f})"
                                                    elif median1 > median2:
                                                        direction = f" ({group1} > {group2}: {median1:.3f} > {median2:.3f})"
                                                    else:
                                                        direction = f" ({group1} = {group2}: {median1:.3f})"

                                                print(f"{group1} vs {group2}: p = {pval:.4f}{direction}")

            else:  # aggregated
                if not type_results:
                    print("No valid results for aggregated analysis.")
                    continue

                if 'kruskal_wallis_p' in type_results:
                    # GPT-OSS aggregated results
                    corrected_p = corrected_pvals[pval_idx] if pval_idx < len(corrected_pvals) else np.nan
                    significant = "Yes" if corrected_p < 0.05 else "No"

                    print(f"Test: Kruskal-Wallis")
                    print(f"Statistic: {type_results['kruskal_wallis_stat']:.3f}")
                    print(f"P-Value: {type_results['kruskal_wallis_p']:.4f}")
                    print(f"FDR P-Value: {corrected_p:.4f}")
                    print(f"Significant: {significant}")
                    print(f"Groups: {type_results['n_groups']}")
                    print(f"Group Sizes: {type_results['group_sizes']}")
                    pval_idx += 1

                elif 'mannwhitney_p' in type_results:
                    # Binary families aggregated results
                    corrected_p = corrected_pvals[pval_idx] if pval_idx < len(corrected_pvals) else np.nan
                    significant = "Yes" if corrected_p < 0.05 else "No"

                    print(f"Test: Mann-Whitney U")
                    print(f"Statistic: {type_results['mannwhitney_stat']:.3f}")
                    print(f"P-Value: {type_results['mannwhitney_p']:.4f}")
                    print(f"FDR P-Value: {corrected_p:.4f}")
                    print(f"Significant: {significant}")
                    print(f"No-Reasoning Median: {type_results['no_reas_median']:.3f}")
                    print(f"Reasoning Median: {type_results['reas_median']:.3f}")
                    print(f"N (No-Reasoning): {type_results['no_reas_n']}")
                    print(f"N (Reasoning): {type_results['reas_n']}")
                    pval_idx += 1

                # Print Dunn's test results if available
                if 'dunn_posthoc' in type_results:
                    print(f"\n--- Post-hoc Dunn's Test Results ---")
                    dunn_results = type_results['dunn_posthoc']
                    group_medians = type_results.get('group_medians', {})

                    # Extract unique pairwise comparisons from the symmetric matrix
                    comparisons_printed = set()
                    for group1, group1_data in dunn_results.items():
                        if isinstance(group1_data, dict):
                            for group2, pval in group1_data.items():
                                # Skip diagonal and already printed comparisons
                                if group1 != group2:
                                    comparison_key = tuple(sorted([group1, group2]))
                                    if comparison_key not in comparisons_printed:
                                        comparisons_printed.add(comparison_key)

                                        # Add effect direction
                                        direction = ""
                                        if group_medians and group1 in group_medians and group2 in group_medians:
                                            median1 = group_medians[group1]
                                            median2 = group_medians[group2]
                                            if median1 < median2:
                                                direction = f" ({group1} < {group2}: {median1:.3f} < {median2:.3f})"
                                            elif median1 > median2:
                                                direction = f" ({group1} > {group2}: {median1:.3f} > {median2:.3f})"
                                            else:
                                                direction = f" ({group1} = {group2}: {median1:.3f})"

                                        print(f"{group1} vs {group2}: p = {pval:.4f}{direction}")


def print_table(headers: List[str], data: List[List[str]]) -> None:
    """Print a formatted table."""
    if not data:
        return

    # Calculate column widths
    col_widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(str(cell)))

    # Print header
    header_row = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_row)
    print("-" * len(header_row))

    # Print data rows
    for row in data:
        data_row = " | ".join(str(cell).ljust(col_widths[i]) for i, cell in enumerate(row))
        print(data_row)


def main():
    """Main function to run the statistical analysis."""
    parser = argparse.ArgumentParser(description='Statistical analysis of reasoning efforts across model families')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing preprocessed data files')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')

    args = parser.parse_args()

    # Configure logging
    log_file = configure_script_logging('stats_reasoning_efforts', logging.INFO)
    logging.info(f"Logs are being saved to: {log_file}")

    # Get selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"Analyzing reasoning effects for personas: {selected_personas}")

    # Metrics to analyze
    metrics = [
        ('question_std', 'Question-level Standard Deviation'),
        ('question_perplexity', 'Question-level Perplexity')
    ]

    for persona in selected_personas:
        print(f"\n{'#'*80}")
        print(f"PERSONA: {persona.upper()}")
        print(f"{'#'*80}")

        for metric, metric_name in metrics:
            all_results = {}

            # Analyze each model family
            for model_family in MODEL_FAMILIES.keys():
                print(f"\nProcessing {model_family} family...")

                # Load data
                bfi_df, sd3_df = load_data_for_family(model_family, args.directory)

                # Combine BFI and SD3 data
                all_df = pd.concat([bfi_df, sd3_df], ignore_index=True)

                if all_df.empty:
                    logging.warning(f"No data found for {model_family} family")
                    continue

                # Filter for the current persona
                persona_df = all_df[all_df['persona'] == persona]
                if persona_df.empty:
                    logging.warning(f"No data found for persona '{persona}' in {model_family} family")
                    continue

                # Prepare family data
                family_df = prepare_family_data(persona_df, model_family)
                if family_df.empty:
                    logging.warning(f"No valid data after preparation for {model_family} family")
                    continue

                # Calculate question-level statistics
                stats_df = calculate_question_stats(family_df, model_family)
                if stats_df.empty:
                    logging.warning(f"No question-level statistics for {model_family} family")
                    continue

                # Run appropriate analysis
                if model_family == 'gptoss':
                    results = analyze_gptoss_family(stats_df, metric, model_family)
                else:
                    results = analyze_binary_family(stats_df, metric, model_family)

                if results:
                    all_results[model_family] = results

            # Format and print results
            if all_results:
                format_results_table(all_results, metric_name)
            else:
                print(f"\nNo valid results found for {metric_name}")

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()