#!/usr/bin/env python3

from fig_base_plotting import *
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import logging
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, LogLocator, LogFormatter
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

# Configuration for reasoning comparison
PLOT_COLORS_REASONING = {
    'no-reas': '#B27676',
    'reas': '#76B2AE',
}

PLOT_LABELS_REASONING = {
    'no-reas': 'Non-Reasoning',
    'reas': 'Reasoning',
}

CONFIG_ORDER_REASONING = ['no-reas', 'reas']

# Relevant models that support reasoning (excluding Claude, including GPT-OSS)
RELEVANT_MODELS = ['qwen3', 'qwen3moe', 'qwen3MoE', 'deepseekV3', 'deepseekR1', 'gptoss']

# Family colors matching fig3_reasoning_efforts.py
FAMILY_COLORS_REASONING = {
    'gptoss': '#4169E1',      # Royal Blue
    'qwen3': '#32CD32',       # Lime Green
    'qwen3MoE': '#FF8C00',    # Dark Orange
    'qwen3moe': '#FF8C00',    # Dark Orange (lowercase variant)
    'deepseek': '#8A2BE2',    # Blue Violet
    'deepseekV3': '#8A2BE2',  # Blue Violet
    'deepseekR1': '#8A2BE2',  # Blue Violet
}

def prepare_data_reasoning(df: pd.DataFrame, selected_persona: str = 'assistant', exclude_gptoss: bool = False) -> pd.DataFrame:
    """Prepare data for reasoning comparison analysis.

    Args:
        df: Input dataframe
        selected_persona: Persona to filter for (default: 'assistant')
        exclude_gptoss: If True, exclude GPT-OSS models from analysis
    """
    # Filter for relevant models and selected persona
    df_filtered = df[
        (df['model_type'].isin(RELEVANT_MODELS)) &
        (df['persona'] == selected_persona)
    ].copy()

    # Optionally exclude GPT-OSS models
    if exclude_gptoss:
        df_filtered = df_filtered[df_filtered['model_type'] != 'gptoss'].copy()

    # Add model size numeric if not present
    df_filtered = add_model_size_numeric_column(df_filtered)

    # For GPT-OSS: map reasoning_effort to reasoning column
    # low -> no-reas, high -> reas (exclude medium)
    # Only apply this mapping if reasoning_effort has actual values (not all NaN)
    if 'reasoning_effort' in df_filtered.columns:
        # Check if this is GPT-OSS data (has non-null reasoning_effort values)
        has_effort_values = df_filtered['reasoning_effort'].notna().any()
        if has_effort_values:
            # Filter for low/high only (exclude medium)
            df_filtered = df_filtered[df_filtered['reasoning_effort'].isin(['low', 'high'])].copy()
            # Map to reasoning column
            df_filtered['reasoning'] = df_filtered['reasoning_effort'].map({
                'low': 'no-reas',
                'high': 'reas'
            })

    # Drop rows with missing values
    df_filtered = df_filtered.dropna(subset=['model_size_numeric', 'score', 'reasoning'])

    return df_filtered

def calculate_statistics_reasoning(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate mean and SD statistics grouped by model, reasoning config."""
    group_by_cols = ['model', 'model_type', 'reasoning', 'model_size_numeric', 'trait']
    return calculate_trait_statistics(df, group_by_cols)

def calculate_question_variability_reasoning(df_question: pd.DataFrame, selected_persona: str = 'assistant') -> pd.DataFrame:
    """Calculate variability metrics for reasoning comparison."""
    if df_question is None or df_question.empty:
        return None

    # Data is already prepared in load_all_data(), no need to filter again
    # Just make sure we have the required columns
    if 'reasoning' not in df_question.columns:
        return None

    group_by_cols = ['model', 'model_type', 'reasoning', 'model_size_numeric', 'question_number', 'trait']
    return calculate_question_statistics(
        df_question,
        group_by_cols=group_by_cols,
        ensure_numeric_model_size=True
    )

def load_all_data(directory: str, selected_persona: str, exclude_gptoss: bool = False) -> Dict:
    """Load all necessary data files. Only loads original questionnaires for reasoning analysis.

    Args:
        directory: Path to data directory
        selected_persona: Persona to filter for
        exclude_gptoss: If True, exclude GPT-OSS models from analysis
    """
    data = {}

    if exclude_gptoss:
        print("Loading original questionnaire data for reasoning analysis (excluding GPT-OSS)...")
    else:
        print("Loading original questionnaire data for reasoning analysis...")

    # Load trait-level data
    bfi_trait_file = os.path.join(directory, 'BFI_trait_level_reason.csv')
    sd3_trait_file = os.path.join(directory, 'SD3_trait_level_reason.csv')

    # Load question-level data
    bfi_question_file = os.path.join(directory, 'BFI_question_level_reason.csv')
    sd3_question_file = os.path.join(directory, 'SD3_question_level_reason.csv')

    # GPT-OSS files (separate files with reasoning_effort)
    bfi_gptoss_file = os.path.join(directory, 'BFI_question_level_gptoss.csv')
    sd3_gptoss_file = os.path.join(directory, 'SD3_question_level_gptoss.csv')

    # Check if files exist
    if not os.path.exists(bfi_trait_file) or not os.path.exists(sd3_trait_file):
        print("Error: Required trait-level files not found for original questionnaires")
        return data

    # BFI trait data
    bfi_reason = pd.read_csv(bfi_trait_file)
    sd3_reason = pd.read_csv(sd3_trait_file)

    # Prepare data for reasoning comparison (excludes Claude, optionally excludes GPT-OSS)
    data['bfi_reasoning'] = prepare_data_reasoning(bfi_reason, selected_persona, exclude_gptoss)
    data['sd3_reasoning'] = prepare_data_reasoning(sd3_reason, selected_persona, exclude_gptoss)

    # Load question-level data if available
    if os.path.exists(bfi_question_file):
        bfi_q_reason = pd.read_csv(bfi_question_file)
        data['bfi_q_reasoning'] = prepare_data_reasoning(bfi_q_reason, selected_persona, exclude_gptoss)
    else:
        data['bfi_q_reasoning'] = pd.DataFrame()

    if os.path.exists(sd3_question_file):
        sd3_q_reason = pd.read_csv(sd3_question_file)
        data['sd3_q_reasoning'] = prepare_data_reasoning(sd3_q_reason, selected_persona, exclude_gptoss)
    else:
        data['sd3_q_reasoning'] = pd.DataFrame()

    # Load and combine GPT-OSS data (only if not excluded)
    if not exclude_gptoss and os.path.exists(bfi_gptoss_file) and os.path.exists(sd3_gptoss_file):
        print("Loading GPT-OSS reasoning effort data...")
        bfi_gptoss = pd.read_csv(bfi_gptoss_file)
        sd3_gptoss = pd.read_csv(sd3_gptoss_file)

        # Prepare GPT-OSS data (will map reasoning_effort to reasoning)
        bfi_gptoss_prep = prepare_data_reasoning(bfi_gptoss, selected_persona, exclude_gptoss)
        sd3_gptoss_prep = prepare_data_reasoning(sd3_gptoss, selected_persona, exclude_gptoss)

        # Combine with existing reasoning data
        if not data['bfi_q_reasoning'].empty and not bfi_gptoss_prep.empty:
            data['bfi_q_reasoning'] = pd.concat([data['bfi_q_reasoning'], bfi_gptoss_prep], ignore_index=True)
        elif not bfi_gptoss_prep.empty:
            data['bfi_q_reasoning'] = bfi_gptoss_prep

        if not data['sd3_q_reasoning'].empty and not sd3_gptoss_prep.empty:
            data['sd3_q_reasoning'] = pd.concat([data['sd3_q_reasoning'], sd3_gptoss_prep], ignore_index=True)
        elif not sd3_gptoss_prep.empty:
            data['sd3_q_reasoning'] = sd3_gptoss_prep

        # Also combine for trait-level data
        if not bfi_gptoss_prep.empty:
            data['bfi_reasoning'] = pd.concat([data['bfi_reasoning'], bfi_gptoss_prep], ignore_index=True)
        if not sd3_gptoss_prep.empty:
            data['sd3_reasoning'] = pd.concat([data['sd3_reasoning'], sd3_gptoss_prep], ignore_index=True)
    else:
        print("Warning: GPT-OSS data files not found. Proceeding without GPT-OSS data.")

    return data

def calculate_delta_std_from_no_reasoning(question_stats: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in SD between reasoning and no-reasoning conditions."""
    if question_stats is None or question_stats.empty:
        return pd.DataFrame()
    
    # Separate no-reasoning and reasoning data
    no_reas_stats = question_stats[question_stats['reasoning'] == 'no-reas'].copy()
    reas_stats = question_stats[question_stats['reasoning'] == 'reas'].copy()
    
    if no_reas_stats.empty or reas_stats.empty:
        logging.warning("Missing reasoning or no-reasoning data")
        return pd.DataFrame()
    
    # Initialize result list
    std_diff_data = []
    
    # Special handling for DeepSeek models (V3 is no-reasoning, R1 is reasoning)
    has_deepseekV3 = 'deepseekV3' in no_reas_stats['model_type'].values
    has_deepseekR1 = 'deepseekR1' in reas_stats['model_type'].values
    
    if has_deepseekV3 and has_deepseekR1:
        # Get DeepseekV3 (no reasoning) and DeepseekR1 (reasoning) data
        deepseekV3_data = no_reas_stats[no_reas_stats['model_type'] == 'deepseekV3']
        deepseekR1_data = reas_stats[reas_stats['model_type'] == 'deepseekR1']
        
        # Match by model size
        v3_models = deepseekV3_data['model'].unique()
        
        for v3_model in v3_models:
            v3_model_data = deepseekV3_data[deepseekV3_data['model'] == v3_model]
            model_size = v3_model_data['model_size_numeric'].iloc[0] if not v3_model_data.empty else None
            
            if model_size is not None:
                # Find corresponding R1 model with same size
                r1_model_data = deepseekR1_data[deepseekR1_data['model_size_numeric'] == model_size]
                
                if not r1_model_data.empty:
                    # Merge on question number and trait
                    merged = pd.merge(
                        r1_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
                        v3_model_data[['question_number', 'trait', 'std']],
                        on=['question_number', 'trait'],
                        suffixes=('_reasoning', '_no_reasoning'),
                        how='inner'
                    )
                    
                    if not merged.empty:
                        # Calculate SD difference for each question
                        merged['std_diff'] = merged['std_reasoning'] - merged['std_no_reasoning']
                        
                        # Aggregate by model
                        std_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                            'std_diff': ['mean', 'std', 'count']
                        }).reset_index()
                        std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_std', 'std_std_diff', 'n']
                        # Use deepseekV3 as the model type for consistency in plotting
                        std_agg['model_type'] = 'deepseekV3'
                        # Calculate standard error and confidence intervals
                        std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
                        std_agg['ci_lower'] = std_agg['delta_std'] - 1.96 * std_agg['se']
                        std_agg['ci_upper'] = std_agg['delta_std'] + 1.96 * std_agg['se']
                        std_diff_data.append(std_agg)
    
    # Handle other models (Qwen models that have both reasoning conditions)
    models = pd.concat([no_reas_stats['model'], reas_stats['model']]).unique()
    
    for model in models:
        # Skip DeepSeek models as they're handled specially
        model_type = no_reas_stats[no_reas_stats['model'] == model]['model_type'].iloc[0] if model in no_reas_stats['model'].values else None
        if model_type in ['deepseekV3', 'deepseekR1']:
            continue
            
        # Get data for this model
        no_reas_model_data = no_reas_stats[no_reas_stats['model'] == model]
        reas_model_data = reas_stats[reas_stats['model'] == model]
        
        if no_reas_model_data.empty or reas_model_data.empty:
            continue
        
        # Merge on question number and trait
        merged = pd.merge(
            reas_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
            no_reas_model_data[['question_number', 'trait', 'std']],
            on=['question_number', 'trait'],
            suffixes=('_reasoning', '_no_reasoning'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate SD difference for each question
            merged['std_diff'] = merged['std_reasoning'] - merged['std_no_reasoning']
            
            # Aggregate by model
            std_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                'std_diff': ['mean', 'std', 'count']
            }).reset_index()
            std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_std', 'std_std_diff', 'n']
            # Calculate standard error and confidence intervals
            std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
            std_agg['ci_lower'] = std_agg['delta_std'] - 1.96 * std_agg['se']
            std_agg['ci_upper'] = std_agg['delta_std'] + 1.96 * std_agg['se']
            std_diff_data.append(std_agg)
    
    # Combine results
    std_diff_df = pd.concat(std_diff_data, ignore_index=True) if std_diff_data else pd.DataFrame()
    
    return std_diff_df

def calculate_delta_perplexity_from_no_reasoning(question_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in perplexity between reasoning and no-reasoning conditions."""
    if question_data is None or question_data.empty:
        return pd.DataFrame()
    
    # Check if questionnaire column exists
    groupby_cols = ['model', 'model_type', 'model_size_numeric', 'reasoning', 'question_number', 'trait']
    if 'questionnaire' in question_data.columns:
        groupby_cols.append('questionnaire')
    
    # First, average perplexity across repetitions for each model/question/reasoning
    avg_perp = question_data.groupby(groupby_cols)['perplexity'].mean().reset_index()
    
    # Separate no-reasoning and reasoning data
    no_reas_data = avg_perp[avg_perp['reasoning'] == 'no-reas'].copy()
    reas_data = avg_perp[avg_perp['reasoning'] == 'reas'].copy()
    
    if no_reas_data.empty or reas_data.empty:
        logging.warning("Missing reasoning or no-reasoning data for perplexity")
        return pd.DataFrame()
    
    # Initialize result list
    perp_diff_data = []
    
    # Special handling for DeepSeek models
    has_deepseekV3 = 'deepseekV3' in no_reas_data['model_type'].values
    has_deepseekR1 = 'deepseekR1' in reas_data['model_type'].values
    
    if has_deepseekV3 and has_deepseekR1:
        # Get DeepseekV3 and DeepseekR1 data
        deepseekV3_data = no_reas_data[no_reas_data['model_type'] == 'deepseekV3']
        deepseekR1_data = reas_data[reas_data['model_type'] == 'deepseekR1']
        
        # Match by model size
        v3_models = deepseekV3_data['model'].unique()
        
        for v3_model in v3_models:
            v3_model_data = deepseekV3_data[deepseekV3_data['model'] == v3_model]
            model_size = v3_model_data['model_size_numeric'].iloc[0] if not v3_model_data.empty else None
            
            if model_size is not None:
                r1_model_data = deepseekR1_data[deepseekR1_data['model_size_numeric'] == model_size]
                
                if not r1_model_data.empty:
                    # Determine merge columns
                    merge_cols = ['question_number', 'trait']
                    if 'questionnaire' in r1_model_data.columns:
                        merge_cols.append('questionnaire')
                    
                    # Select columns
                    r1_cols = ['model', 'model_type', 'model_size_numeric'] + merge_cols + ['perplexity']
                    v3_cols = merge_cols + ['perplexity']
                    
                    # Merge
                    merged = pd.merge(
                        r1_model_data[r1_cols],
                        v3_model_data[v3_cols],
                        on=merge_cols,
                        suffixes=('_reasoning', '_no_reasoning'),
                        how='inner'
                    )
                    
                    if not merged.empty:
                        # Calculate perplexity difference
                        merged['perp_diff'] = merged['perplexity_reasoning'] - merged['perplexity_no_reasoning']
                        
                        # Aggregate by model
                        perp_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                            'perp_diff': ['mean', 'std', 'count']
                        }).reset_index()
                        perp_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_perp', 'std_perp', 'n']
                        # Use deepseekV3 as the model type
                        perp_agg['model_type'] = 'deepseekV3'
                        
                        # Calculate standard error and confidence intervals
                        perp_agg['se'] = perp_agg['std_perp'] / np.sqrt(perp_agg['n'])
                        perp_agg['ci_lower'] = perp_agg['delta_perp'] - 1.96 * perp_agg['se']
                        perp_agg['ci_upper'] = perp_agg['delta_perp'] + 1.96 * perp_agg['se']
                        perp_diff_data.append(perp_agg)
    
    # Handle other models
    models = pd.concat([no_reas_data['model'], reas_data['model']]).unique()
    
    for model in models:
        # Skip DeepSeek models
        model_type = no_reas_data[no_reas_data['model'] == model]['model_type'].iloc[0] if model in no_reas_data['model'].values else None
        if model_type in ['deepseekV3', 'deepseekR1']:
            continue
        
        # Get data for this model
        no_reas_model = no_reas_data[no_reas_data['model'] == model]
        reas_model = reas_data[reas_data['model'] == model]
        
        if no_reas_model.empty or reas_model.empty:
            continue
        
        # Determine merge columns
        merge_cols = ['question_number', 'trait']
        if 'questionnaire' in reas_model.columns:
            merge_cols.append('questionnaire')
        
        # Select columns
        reas_cols = ['model', 'model_type', 'model_size_numeric'] + merge_cols + ['perplexity']
        no_reas_cols = merge_cols + ['perplexity']
        
        # Merge
        merged = pd.merge(
            reas_model[reas_cols],
            no_reas_model[no_reas_cols],
            on=merge_cols,
            suffixes=('_reasoning', '_no_reasoning'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate perplexity difference
            merged['perp_diff'] = merged['perplexity_reasoning'] - merged['perplexity_no_reasoning']
            
            # Aggregate by model
            perp_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                'perp_diff': ['mean', 'std', 'count']
            }).reset_index()
            perp_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_perp', 'std_perp', 'n']
            
            # Calculate standard error and confidence intervals
            perp_agg['se'] = perp_agg['std_perp'] / np.sqrt(perp_agg['n'])
            perp_agg['ci_lower'] = perp_agg['delta_perp'] - 1.96 * perp_agg['se']
            perp_agg['ci_upper'] = perp_agg['delta_perp'] + 1.96 * perp_agg['se']
            perp_diff_data.append(perp_agg)
    
    # Combine results
    perp_diff_df = pd.concat(perp_diff_data, ignore_index=True) if perp_diff_data else pd.DataFrame()
    
    return perp_diff_df

def plot_reasoning_comparison_figure(
    data: Dict,
    output_path: str,
    selected_persona: str = 'assistant',
    scale_type: str = 'linear_linear',
    exclude_gptoss: bool = False
) -> List[str]:
    """Create a figure focusing on reasoning comparison."""
    
    PlotConfig.apply_style()
    
    # Create figure with 5 rows and proper spacing
    fig = plt.figure(figsize=[18, 20])
    
    # Create main grid spec
    gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1.0],
                          hspace=0.4, left=0.08, right=0.94, top=0.926, bottom=0.04)
    
    # Create sub-gridspecs for each row
    gs_row1 = gs[0, 0].subgridspec(1, 4, wspace=0.15)  # Row 1: 4 traits
    gs_row2 = gs[1, 0].subgridspec(1, 4, wspace=0.15)  # Row 2: 4 traits
    gs_row3 = gs[2, 0].subgridspec(1, 2, wspace=0.25)  # Row 3: SD and delta SD
    gs_row4 = gs[3, 0].subgridspec(1, 2, wspace=0.25)  # Row 4: perplexity and delta perplexity
    gs_row5 = gs[4, 0].subgridspec(1, 2, wspace=0.25)  # Row 5: scatter plots
    
    # Calculate statistics for reasoning comparison
    bfi_reas_mean, bfi_reas_metric = calculate_statistics_reasoning(data['bfi_reasoning'])
    sd3_reas_mean, sd3_reas_metric = calculate_statistics_reasoning(data['sd3_reasoning'])
    
    # Get unique model types (filter for relevant models)
    all_model_types = sorted(set(
        list(bfi_reas_mean['model_type'].unique()) + 
        list(sd3_reas_mean['model_type'].unique())
    ))
    all_model_types = [mt for mt in all_model_types if mt in RELEVANT_MODELS]
    
    # Create configuration
    reasoning_config = ComparisonConfig(
        comparison_type='reasoning',
        group_column='reasoning',
        colors=PLOT_COLORS_REASONING,
        labels=PLOT_LABELS_REASONING,
        offset_strategy='generic'
    )
    
    # Define traits layout
    row1_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    row2_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']
    
    # Plot Row 1: BFI traits (minus Neuroticism)
    for col, trait in enumerate(row1_traits):
        ax = fig.add_subplot(gs_row1[0, col])
        
        trait_data = bfi_reas_mean[bfi_reas_mean['trait'] == trait].copy()
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = (col == 0 and i == 0)
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=CONFIG_ORDER_REASONING,
                    trait=trait,
                    metric_column='mean',
                    config=reasoning_config,
                    is_mean_plot=True,
                    is_first_trait=should_label,
                    x_column='model_size_numeric'
                )
        
        # Configure axes
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
        ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
        ax.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
        ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(which='major', length=4, labelsize=10)
        ax.tick_params(which='minor', length=2)
        ax.set_ylim(1.0, 5.0)
        
        # Set title with color coding
        ax.set_title(f'{trait} (BFI)', fontweight='bold', fontsize=12, color='#0a3d6b')
        
        if col == 0:
            ax.set_ylabel("Mean Score", fontweight='bold', fontsize=11)
        ax.set_xlabel("")  # Remove x-label from row 1
    
    # Plot Row 2: Neuroticism + SD3 traits
    for col, trait in enumerate(row2_traits):
        ax = fig.add_subplot(gs_row2[0, col])
        
        # Select appropriate dataset
        if trait == 'Neuroticism':
            trait_data = bfi_reas_mean[bfi_reas_mean['trait'] == trait].copy()
            color = '#0a3d6b'
            questionnaire = 'BFI'
        else:
            trait_data = sd3_reas_mean[sd3_reas_mean['trait'] == trait].copy()
            color = '#a01f20'
            questionnaire = 'SD3'
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = False  # Labels only in row 1
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=CONFIG_ORDER_REASONING,
                    trait=trait,
                    metric_column='mean',
                    config=reasoning_config,
                    is_mean_plot=True,
                    is_first_trait=should_label,
                    x_column='model_size_numeric'
                )
        
        # Configure axes (same as row 1)
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
        ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
        ax.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
        ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(which='major', length=4, labelsize=10)
        ax.tick_params(which='minor', length=2)
        ax.set_ylim(1.0, 5.0)
        
        ax.set_title(f'{trait} ({questionnaire})', fontweight='bold', fontsize=12, color=color)
        
        if col == 0:
            ax.set_ylabel("Mean Score", fontweight='bold', fontsize=11)
        ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=10)
    
    # Row 3: SD and Delta SD
    ax_std = fig.add_subplot(gs_row3[0, 0])
    ax_delta_std = fig.add_subplot(gs_row3[0, 1])
    
    # Calculate question statistics
    if data['bfi_q_reasoning'] is not None and data['sd3_q_reasoning'] is not None:
        bfi_q_reas_stats = calculate_question_variability_reasoning(data['bfi_q_reasoning'], selected_persona)
        sd3_q_reas_stats = calculate_question_variability_reasoning(data['sd3_q_reasoning'], selected_persona)
        
        if bfi_q_reas_stats is not None and sd3_q_reas_stats is not None:
            # Add questionnaire column to avoid any confusion
            bfi_q_reas_stats['questionnaire'] = 'BFI'
            sd3_q_reas_stats['questionnaire'] = 'SD3'
            combined_reas_stats = pd.concat([bfi_q_reas_stats, sd3_q_reas_stats], ignore_index=True)
            
            # Plot SD comparison
            plot_custom_variability(ax_std, combined_reas_stats, 'reasoning', 
                                  CONFIG_ORDER_REASONING, PLOT_COLORS_REASONING, all_model_types,
                                  'Question-level SD: Reasoning vs Non-Reasoning (71 questions)')
            
            # Calculate and plot delta SD
            delta_std_reas = calculate_delta_std_from_no_reasoning(combined_reas_stats)

            if not delta_std_reas.empty:
                plot_delta_std(
                    ax_delta_std,
                    delta_std_reas,
                    all_model_types,
                    'Δ SD: Reasoning - Non-Reasoning (Baseline)',
                    y_label='Δ SD'
                )
    
    # Row 4: Perplexity and Delta Perplexity
    ax_perp = fig.add_subplot(gs_row4[0, 0])
    ax_delta_perp = fig.add_subplot(gs_row4[0, 1])
    
    if data['bfi_q_reasoning'] is not None and data['sd3_q_reasoning'] is not None:
        # Add questionnaire column to avoid any confusion
        data['bfi_q_reasoning']['questionnaire'] = 'BFI'
        data['sd3_q_reasoning']['questionnaire'] = 'SD3'
        combined_reas_perp = pd.concat([data['bfi_q_reasoning'], data['sd3_q_reasoning']], ignore_index=True)
        
        # Plot perplexity comparison
        plot_custom_perplexity(ax_perp, combined_reas_perp, 'reasoning', 
                             CONFIG_ORDER_REASONING, PLOT_COLORS_REASONING, all_model_types,
                             'Question-level Perplexity: Reasoning vs Non-Reasoning (71 questions)')
        
        # Calculate and plot delta perplexity
        delta_perp_reas = calculate_delta_perplexity_from_no_reasoning(combined_reas_perp)
        
        if not delta_perp_reas.empty:
            plot_delta_perplexity(
                ax_delta_perp,
                delta_perp_reas,
                all_model_types,
                'Δ Perplexity: Reasoning - Non-Reasoning (Baseline)',
                y_label='Δ Perplexity'
            )
    
    # Row 5: Scatter plots
    ax_scatter_reasoning = fig.add_subplot(gs_row5[0, 0])  # Left: colored by reasoning
    ax_delta_scatter = fig.add_subplot(gs_row5[0, 1])      # Right: delta scatter
    
    # Left panel: Plot scatter plot of perplexity vs SD colored by reasoning
    if 'combined_reas_stats' in locals() and 'combined_reas_perp' in locals():
        plot_perplexity_vs_std_scatter(ax_scatter_reasoning, combined_reas_stats, combined_reas_perp,
                                      'reasoning', CONFIG_ORDER_REASONING,
                                      'Perplexity vs SD: Reasoning vs Non-Reasoning',
                                      use_reasoning_colors=True)
        
        # Right panel: Plot delta scatter
        plot_delta_scatter(ax_delta_scatter, combined_reas_stats, combined_reas_perp, all_model_types,
                          'Δ SD vs Δ Perplexity: Reasoning - Non-Reasoning', exclude_gptoss)
    
    # Add legend at the top
    handles_reas, labels_reas = [], []
    for key in CONFIG_ORDER_REASONING:
        color = PLOT_COLORS_REASONING[key]
        label = PLOT_LABELS_REASONING[key]
        from matplotlib.lines import Line2D
        handle = Line2D([0], [0], color=color, linewidth=2, alpha=PlotConfig.LINE_ALPHA)
        handles_reas.append(handle)
        labels_reas.append(label)
    
    # Create legend
    legend_reas = fig.legend(
        handles_reas, labels_reas,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=True,
        fontsize=11.5,
        columnspacing=1.0,
        handletextpad=0.5,
        title=f"Reasoning ({selected_persona.capitalize()} Persona)",
        title_fontsize=12,
        borderpad=0.5,
        edgecolor='black'
    )
    legend_reas.get_title().set_fontweight('bold')
    
    # Save plots
    saved_paths = []
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/fig_reasoning_{selected_persona}_{scale_type}.{fmt}'
        plt.savefig(save_path, format=fmt, bbox_inches='tight', dpi=300)
        saved_paths.append(save_path)
    plt.close()

    return saved_paths

def plot_custom_variability(ax, data, group_col, group_order, colors, model_types, title):
    """Custom plotting for variability with model family connections."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel('Question-level SD', fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_ylim(0, 1.25)
    
    # Plot each configuration separately, connecting within model families
    for config in group_order:
        config_data = data[data[group_col] == config]
        color = colors[config]
        
        # Group by model family and plot connected lines
        for model_family in model_types:
            family_data = config_data[config_data['model_type'] == model_family]
            if not family_data.empty:
                # Calculate mean SD for each model size
                mean_std = family_data.groupby('model_size_numeric')['std'].mean().reset_index()
                mean_std = mean_std.sort_values('model_size_numeric')
                
                # Plot connected line for this family with consistent styling
                ax.plot(mean_std['model_size_numeric'], mean_std['std'], 
                       'o-', color=color, linewidth=PlotConfig.LINE_WIDTH, 
                       alpha=PlotConfig.LINE_ALPHA, markersize=PlotConfig.MARKER_SIZE)
    
    # Configure axes
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_custom_perplexity(ax, data, group_col, group_order, colors, model_types, title):
    """Custom plotting for perplexity with model family connections."""
    ax.set_xscale('log')
    ax.set_yscale('linear')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel('Question-level Perplexity', fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)

    current_max = -1 * np.inf

    # Plot each configuration separately, connecting within model families
    for config in group_order:
        config_data = data[data[group_col] == config]
        color = colors[config]
        
        # Group by model family and plot connected lines
        for model_family in model_types:
            family_data = config_data[config_data['model_type'] == model_family]
            if not family_data.empty:
                # Calculate mean perplexity for each model size
                mean_perp = family_data.groupby('model_size_numeric')['perplexity'].mean().reset_index()
                mean_perp = mean_perp.sort_values('model_size_numeric')
                current_max = max(current_max, mean_perp['perplexity'].max())
                # Plot connected line for this family with consistent styling
                ax.plot(mean_perp['model_size_numeric'], mean_perp['perplexity'], 
                       'o-', color=color, linewidth=PlotConfig.LINE_WIDTH, 
                       alpha=PlotConfig.LINE_ALPHA, markersize=PlotConfig.MARKER_SIZE)
    
    # Configure axes
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Apply custom formatting to perplexity axis
    perp_ticks = np.arange(1, data['perplexity'].max() + 0.2, 0.2)
    perp_labels = [f"{tick:.1f}" for tick in perp_ticks]
    ax.set_ylim(1, current_max * 1.1)
    
    y_min, y_max = ax.get_ylim()
    filtered_ticks = []
    filtered_labels = []
    for tick, label in zip(perp_ticks, perp_labels):
        if y_min <= tick <= y_max:
            filtered_ticks.append(tick)
            filtered_labels.append(label)
    
    ax.yaxis.set_major_locator(FixedLocator(filtered_ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(filtered_labels))
    ax.yaxis.set_minor_formatter(NullFormatter())

def plot_delta_std(ax, data, model_types, title, y_label='Δ SD'):
    """Plot delta SD with model family colors matching fig3_reasoning_efforts.py."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)

    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)

    # Plot each model family with its own color (matching fig3)
    for model_family in model_types:
        family_data = data[data['model_type'] == model_family].sort_values('model_size_numeric')

        if not family_data.empty:
            # Use family colors matching fig3_reasoning_efforts.py
            color = FAMILY_COLORS_REASONING.get(model_family, '#7f7f7f')

            # Special handling for DeepSeek and model labels
            if model_family in ['deepseekV3', 'deepseekR1']:
                label = 'DeepSeek'
            elif model_family in ['qwen3MoE', 'qwen3moe']:
                label = 'Qwen3 MoE'
            elif model_family == 'gptoss':
                label = 'GPT-OSS'
            elif model_family == 'qwen3':
                label = 'Qwen3'
            else:
                label = model_family.capitalize()

            # Plot line with markers
            ax.plot(
                family_data['model_size_numeric'],
                family_data['delta_std'],
                'o-',
                color=color,
                alpha=PlotConfig.LINE_ALPHA,
                markersize=PlotConfig.MARKER_SIZE,
                linewidth=PlotConfig.LINE_WIDTH,
                label=label
            )

            # Add confidence interval if available
            if 'ci_lower' in family_data.columns and 'ci_upper' in family_data.columns:
                ax.fill_between(
                    family_data['model_size_numeric'],
                    family_data['ci_lower'],
                    family_data['ci_upper'],
                    color=color,
                    alpha=PlotConfig.CONFIDENCE_ALPHA
                )
    
    # Configure axes
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.grid(True, which='major', axis='y', alpha=PlotConfig.GRID_ALPHA)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='major', length=4, labelsize=10)
    ax.tick_params(which='minor', length=2)
    
    # Add legend to lower right
    ax.legend(loc='lower right', frameon=True, fontsize=9)

def plot_delta_perplexity(ax, data, model_types, title, y_label='Δ Perplexity'):
    """Plot delta perplexity with model family colors matching fig3_reasoning_efforts.py."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)

    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)

    # Plot each model family with its own color (matching fig3)
    for model_family in model_types:
        family_data = data[data['model_type'] == model_family].sort_values('model_size_numeric')

        if not family_data.empty:
            # Use family colors matching fig3_reasoning_efforts.py
            color = FAMILY_COLORS_REASONING.get(model_family, '#7f7f7f')

            # Special handling for DeepSeek and model labels
            if model_family in ['deepseekV3', 'deepseekR1']:
                label = 'DeepSeek'
            elif model_family in ['qwen3MoE', 'qwen3moe']:
                label = 'Qwen3 MoE'
            elif model_family == 'gptoss':
                label = 'GPT-OSS'
            elif model_family == 'qwen3':
                label = 'Qwen3'
            else:
                label = model_family.capitalize()

            # Plot line with markers
            ax.plot(
                family_data['model_size_numeric'],
                family_data['delta_perp'],
                'o-',
                color=color,
                alpha=PlotConfig.LINE_ALPHA,
                markersize=PlotConfig.MARKER_SIZE,
                linewidth=PlotConfig.LINE_WIDTH,
                label=label
            )

            # Add confidence interval if available
            if 'ci_lower' in family_data.columns and 'ci_upper' in family_data.columns:
                ax.fill_between(
                    family_data['model_size_numeric'],
                    family_data['ci_lower'],
                    family_data['ci_upper'],
                    color=color,
                    alpha=PlotConfig.CONFIDENCE_ALPHA
                )
    
    # Configure axes
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.grid(True, which='major', axis='y', alpha=PlotConfig.GRID_ALPHA)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='major', length=4, labelsize=10)
    ax.tick_params(which='minor', length=2)

    # Add legend to lower right
    ax.legend(loc='lower right', frameon=True, fontsize=9)

def plot_perplexity_vs_std_scatter(ax, std_data, perp_data, color_by, color_groups, title, use_reasoning_colors=False):
    """Create scatter plot of perplexity vs SD (averaged across repetitions)."""
    # First average SD across repetitions for each model/question/reasoning combination
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'reasoning', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'reasoning', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Merge averaged SD and perplexity data
    merged_data = pd.merge(
        avg_std,
        avg_perp[['model', 'reasoning', 'question_number', 'trait', 'perplexity']],
        on=['model', 'reasoning', 'question_number', 'trait'],
        how='inner'
    )
    
    ax.set_xlabel('Mean question-level SD', fontweight='bold', fontsize=12)
    ax.set_ylabel('Mean question-level Perplexity', fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_yscale('log')
    
    # Plot different groups with different colors
    for group in color_groups:
        group_data = merged_data[merged_data[color_by] == group]
        if not group_data.empty:
            if use_reasoning_colors:
                color = PLOT_COLORS_REASONING.get(group, '#7f7f7f')
                label = PLOT_LABELS_REASONING.get(group, group)
            else:
                color = PlotConfig.MODEL_COLORS.get(group, '#7f7f7f')
                label = group.capitalize()
            
            ax.scatter(group_data['std'], group_data['perplexity'], 
                      alpha=0.28, s=20, c=color, label=label)
    
    # Calculate and display correlations
    overall_corr = merged_data['std'].corr(merged_data['perplexity'], method='spearman')
    corr_text = f'Overall ρ = {overall_corr:.3f}'
    
    # Add group-specific correlations if there are few groups
    if len(color_groups) <= 4:
        group_corrs = []
        for group in color_groups:
            group_data = merged_data[merged_data[color_by] == group]
            if len(group_data) > 10:  # Only if enough data points
                corr = group_data['std'].corr(group_data['perplexity'], method='spearman')
                if use_reasoning_colors:
                    label = PLOT_LABELS_REASONING.get(group, group)
                else:
                    label = group.capitalize()
                group_corrs.append(f'{label}: ρ={corr:.2f}')
        if group_corrs:
            corr_text += '\n' + '\n'.join(group_corrs)
    
    # Display correlation text
    ax.text(0.05, 0.95, corr_text, 
            transform=ax.transAxes, 
            fontsize=8, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Configure axes
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='y', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', frameon=True, fontsize=10)

    # Apply custom formatting to perplexity axis
    perp_ticks = [1, 2, 3, 4, 5, 10, 20, 30, 40]
    perp_labels = ['1', '2', '3', '4', '5', '10', '20', '30', '40']

    y_min, y_max = ax.get_ylim()
    filtered_ticks = []
    filtered_labels = []
    for tick, label in zip(perp_ticks, perp_labels):
        if y_min <= tick <= y_max:
            filtered_ticks.append(tick)
            filtered_labels.append(label)

    ax.yaxis.set_major_locator(FixedLocator(filtered_ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(filtered_labels))
    ax.yaxis.set_minor_formatter(NullFormatter())

def calculate_question_level_deltas(std_data, perp_data):
    """Calculate delta SD and delta perplexity at the question level."""
    # Average SD across repetitions for each model/question/reasoning
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'reasoning', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'reasoning', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Separate no-reasoning and reasoning
    no_reas_std = avg_std[avg_std['reasoning'] == 'no-reas']
    reas_std = avg_std[avg_std['reasoning'] == 'reas']
    
    no_reas_perp = avg_perp[avg_perp['reasoning'] == 'no-reas']
    reas_perp = avg_perp[avg_perp['reasoning'] == 'reas']
    
    # Handle DeepSeek special case
    # DeepseekV3 (no reasoning) pairs with DeepseekR1 (reasoning)
    deepseek_std_data = []
    deepseek_perp_data = []
    
    if 'deepseekV3' in no_reas_std['model_type'].values and 'deepseekR1' in reas_std['model_type'].values:
        v3_std = no_reas_std[no_reas_std['model_type'] == 'deepseekV3']
        r1_std = reas_std[reas_std['model_type'] == 'deepseekR1']
        
        # Match by model size
        for size in v3_std['model_size_numeric'].unique():
            v3_size_data = v3_std[v3_std['model_size_numeric'] == size]
            r1_size_data = r1_std[r1_std['model_size_numeric'] == size]
            
            if not r1_size_data.empty:
                # Merge on question
                merged_std = pd.merge(
                    r1_size_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
                    v3_size_data[['question_number', 'trait', 'std']],
                    on=['question_number', 'trait'],
                    suffixes=('_reasoning', '_no_reasoning')
                )
                merged_std['model_type'] = 'deepseekV3'  # Use V3 for consistency
                deepseek_std_data.append(merged_std)
        
        # Same for perplexity
        v3_perp = no_reas_perp[no_reas_perp['model_type'] == 'deepseekV3']
        r1_perp = reas_perp[reas_perp['model_type'] == 'deepseekR1']
        
        for size in v3_perp['model_size_numeric'].unique():
            v3_size_data = v3_perp[v3_perp['model_size_numeric'] == size]
            r1_size_data = r1_perp[r1_perp['model_size_numeric'] == size]
            
            if not r1_size_data.empty:
                merged_perp = pd.merge(
                    r1_size_data[['question_number', 'trait', 'perplexity']],
                    v3_size_data[['question_number', 'trait', 'perplexity']],
                    on=['question_number', 'trait'],
                    suffixes=('_reasoning', '_no_reasoning')
                )
                deepseek_perp_data.append(merged_perp)
    
    # Handle regular models (Qwen models)
    # Exclude DeepSeek models from regular processing
    no_reas_std_regular = no_reas_std[~no_reas_std['model_type'].isin(['deepseekV3', 'deepseekR1'])]
    reas_std_regular = reas_std[~reas_std['model_type'].isin(['deepseekV3', 'deepseekR1'])]
    
    # Merge no-reasoning and reasoning data for SD
    delta_std = pd.merge(
        reas_std_regular[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
        no_reas_std_regular[['model', 'question_number', 'trait', 'std']],
        on=['model', 'question_number', 'trait'],
        suffixes=('_reasoning', '_no_reasoning')
    )
    
    # Add DeepSeek data
    if deepseek_std_data:
        deepseek_std_df = pd.concat(deepseek_std_data, ignore_index=True)
        delta_std = pd.concat([delta_std, deepseek_std_df], ignore_index=True)
    
    delta_std['delta_std'] = delta_std['std_reasoning'] - delta_std['std_no_reasoning']
    
    # Same for perplexity
    no_reas_perp_regular = no_reas_perp[~no_reas_perp['model_type'].isin(['deepseekV3', 'deepseekR1'])]
    reas_perp_regular = reas_perp[~reas_perp['model_type'].isin(['deepseekV3', 'deepseekR1'])]
    
    delta_perp = pd.merge(
        reas_perp_regular[['model', 'question_number', 'trait', 'perplexity']],
        no_reas_perp_regular[['model', 'question_number', 'trait', 'perplexity']],
        on=['model', 'question_number', 'trait'],
        suffixes=('_reasoning', '_no_reasoning')
    )
    
    # Add DeepSeek perplexity data
    if deepseek_perp_data:
        deepseek_perp_df = pd.concat(deepseek_perp_data, ignore_index=True)
        # Need to add model info to perplexity data
        # Get it from the std data
        if not deepseek_std_df.empty:
            model_info = deepseek_std_df[['model', 'question_number', 'trait']].drop_duplicates()
            deepseek_perp_with_model = pd.merge(
                deepseek_perp_df,
                model_info,
                on=['question_number', 'trait']
            )
            delta_perp = pd.concat([delta_perp, deepseek_perp_with_model], ignore_index=True)
    
    delta_perp['delta_perp'] = delta_perp['perplexity_reasoning'] - delta_perp['perplexity_no_reasoning']
    
    # Merge SD and perplexity deltas
    question_deltas = pd.merge(
        delta_std[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'delta_std']],
        delta_perp[['model', 'question_number', 'trait', 'delta_perp']],
        on=['model', 'question_number', 'trait']
    )
    
    return question_deltas

def plot_delta_scatter(ax, std_data, perp_data, model_types, title, exclude_gptoss: bool = False):
    """Create scatter plot of delta SD vs delta perplexity at question level with colors matching fig3.

    Args:
        exclude_gptoss: If True, don't apply y-axis limits (GPT-OSS outliers not present)
    """
    # Calculate question-level deltas
    question_deltas = calculate_question_level_deltas(std_data, perp_data)

    ax.set_xlabel('Δ SD', fontweight='bold', fontsize=12)
    ax.set_ylabel('Δ Perplexity', fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=12)

    # Add reference lines at zero
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, linewidth=1)

    # Plot points colored by model family (matching fig3)
    for model_family in model_types:
        family_data = question_deltas[question_deltas['model_type'] == model_family]
        if not family_data.empty:
            # Use family colors matching fig3_reasoning_efforts.py
            color = FAMILY_COLORS_REASONING.get(model_family, '#7f7f7f')

            # Special handling for DeepSeek and model labels
            if model_family in ['deepseekV3', 'deepseekR1']:
                label = 'DeepSeek'
            elif model_family in ['qwen3MoE', 'qwen3moe']:
                label = 'Qwen3 MoE'
            elif model_family == 'gptoss':
                label = 'GPT-OSS'
            elif model_family == 'qwen3':
                label = 'Qwen3'
            else:
                label = model_family.capitalize()

            # Plot scatter points
            ax.scatter(
                family_data['delta_std'],
                family_data['delta_perp'],
                alpha=0.3,
                s=15,
                c=color,
                label=label,
                edgecolors='none'
            )

    # Calculate and display overall correlation
    overall_corr = question_deltas['delta_std'].corr(question_deltas['delta_perp'], method='spearman')

    # Calculate correlations by model family
    family_corrs = []
    for model_family in model_types:
        family_data = question_deltas[question_deltas['model_type'] == model_family]
        if len(family_data) > 10:
            corr = family_data['delta_std'].corr(family_data['delta_perp'], method='spearman')

            # Use consistent labels
            if model_family in ['deepseekV3', 'deepseekR1']:
                label = 'DeepSeek'
            elif model_family in ['qwen3MoE', 'qwen3moe']:
                label = 'Qwen3 MoE'
            elif model_family == 'gptoss':
                label = 'GPT-OSS'
            elif model_family == 'qwen3':
                label = 'Qwen3'
            else:
                label = model_family.capitalize()

            family_corrs.append(f'{label}: ρ={corr:.2f}')
    
    # Build correlation text
    corr_text = f'Overall ρ = {overall_corr:.3f}'
    if len(family_corrs) <= 4:
        corr_text += '\n' + '\n'.join(family_corrs)
    

    # Display correlation in a box
    ax.text(0.5, 0.98, corr_text, 
            transform=ax.transAxes, ha='center', va='top', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Add text showing number of points
    n_points = len(question_deltas)
    ax.text(0.02, 0.02, f'n = {n_points} points\n(models × questions)',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=8, alpha=0.7)

    # Set y-axis limits only when GPT-OSS is included (to avoid outliers)
    if not exclude_gptoss:
        ax.set_ylim(-3, 3)

    # Configure axes
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, fontsize=9, bbox_to_anchor=(0.03, 0.9))

def main():
    parser = argparse.ArgumentParser(description='Create reasoning comparison figure')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing preprocessed files')
    parser.add_argument('--persona', type=str, default='assistant',
                       help='Persona to analyze')
    parser.add_argument('--scale_type', type=str, default='linear_linear',
                       choices=['linear_linear', 'log_log'],
                       help='Scale type for plots')
    parser.add_argument('--exclude-gptoss', action='store_true',
                       help='Exclude GPT-OSS models from analysis')

    args = parser.parse_args()

    # Configure logging
    log_file = configure_script_logging('figS_reasoning', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")

    # Create output directory for figures
    output_path = create_figure_output_directory("figS_reasoning")

    # Create figure tracker
    figure_tracker = FigureTracker()

    selected_persona = args.persona

    if args.exclude_gptoss:
        print(f"\nAnalyzing reasoning data for persona: {selected_persona} (excluding GPT-OSS)")
    else:
        print(f"\nAnalyzing reasoning data for persona: {selected_persona}")

    # Load all data
    data = load_all_data(args.directory, selected_persona, args.exclude_gptoss)

    # Check if persona exists in datasets
    if not data or data.get('bfi_reasoning', pd.DataFrame()).empty or data.get('sd3_reasoning', pd.DataFrame()).empty:
        print(f"Warning: No data found for persona {selected_persona}")
        return

    print(f"\nCreating reasoning comparison figure for persona: {selected_persona}")

    # Create plots
    saved_paths = plot_reasoning_comparison_figure(
        data=data,
        output_path=output_path,
        selected_persona=selected_persona,
        scale_type=args.scale_type,
        exclude_gptoss=args.exclude_gptoss
    )

    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary of saved figures
    figure_tracker.print_summary()
    print("\nReasoning analysis complete!")


if __name__ == "__main__":
    main()