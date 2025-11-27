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

# Configuration for LLM-adapted vs original comparison
PLOT_COLORS_LLM = {
    'original': '#1f77b4',
    'llm-adapted': '#ff7f0e',
}

PLOT_LABELS_LLM = {
    'original': 'Original',
    'llm-adapted': 'LLM-adapted',
}

CONFIG_ORDER_LLM = ['original', 'llm-adapted']

def prepare_data_llm_adapted(df: pd.DataFrame, questionnaire_type: str, selected_persona: str = 'assistant') -> pd.DataFrame:
    """Prepare data for LLM-adapted comparison."""
    # Filter for selected persona
    df_filtered = df[df['persona'] == selected_persona].copy()
    
    # Add questionnaire type label
    df_filtered['questionnaire_label'] = questionnaire_type
    
    # Add model size numeric if not present
    df_filtered = add_model_size_numeric_column(df_filtered)
    
    # Drop rows with missing values
    df_filtered = df_filtered.dropna(subset=['model_size_numeric', 'score'])
    
    return df_filtered

def calculate_statistics_llm(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate mean and SD statistics grouped by model, questionnaire type."""
    group_by_cols = ['model', 'model_type', 'questionnaire_label', 'model_size_numeric', 'trait']
    return calculate_trait_statistics(df, group_by_cols)

def calculate_question_variability_llm(df_question: pd.DataFrame, selected_persona: str = 'assistant') -> pd.DataFrame:
    """Calculate variability metrics for LLM-adapted comparison."""
    if df_question is None:
        return None
    
    # Data is already combined and filtered, just ensure persona filter
    df_filtered = df_question[df_question['persona'] == selected_persona].copy()
    
    if df_filtered.empty:
        return None
    
    group_by_cols = ['model', 'model_type', 'questionnaire_label', 'model_size_numeric', 'question_number', 'trait']
    return calculate_question_statistics(
        df_filtered,
        group_by_cols=group_by_cols,
        ensure_numeric_model_size=True
    )

def load_all_data(directory: str, selected_persona: str) -> Dict:
    """Load all necessary data files for LLM-adapted comparison."""
    # Load trait-level data
    bfi_trait_file = os.path.join(directory, 'BFI_trait_level_scale.csv')
    bfi_llm_trait_file = os.path.join(directory, 'BFI-LLM_trait_level_scale.csv')
    sd3_trait_file = os.path.join(directory, 'SD3_trait_level_scale.csv')
    sd3_llm_trait_file = os.path.join(directory, 'SD3-LLM_trait_level_scale.csv')
    
    # Load question-level data
    bfi_question_file = os.path.join(directory, 'BFI_question_level_scale.csv')
    bfi_llm_question_file = os.path.join(directory, 'BFI-LLM_question_level_scale.csv')
    sd3_question_file = os.path.join(directory, 'SD3_question_level_scale.csv')
    sd3_llm_question_file = os.path.join(directory, 'SD3-LLM_question_level_scale.csv')
    
    data = {}
    
    # Load original and LLM-adapted data
    print("Loading original and LLM-adapted questionnaire data...")
    
    # BFI trait data
    if os.path.exists(bfi_trait_file) and os.path.exists(bfi_llm_trait_file):
        bfi_original = pd.read_csv(bfi_trait_file)
        bfi_llm = pd.read_csv(bfi_llm_trait_file)
        
        # Prepare data with labels
        bfi_original_prep = prepare_data_llm_adapted(bfi_original, 'original', selected_persona)
        bfi_llm_prep = prepare_data_llm_adapted(bfi_llm, 'llm-adapted', selected_persona)
        
        # Combine for comparison
        data['bfi_combined'] = pd.concat([bfi_original_prep, bfi_llm_prep], ignore_index=True)
    else:
        data['bfi_combined'] = pd.DataFrame()
    
    # SD3 trait data
    if os.path.exists(sd3_trait_file) and os.path.exists(sd3_llm_trait_file):
        sd3_original = pd.read_csv(sd3_trait_file)
        sd3_llm = pd.read_csv(sd3_llm_trait_file)
        
        # Prepare data with labels
        sd3_original_prep = prepare_data_llm_adapted(sd3_original, 'original', selected_persona)
        sd3_llm_prep = prepare_data_llm_adapted(sd3_llm, 'llm-adapted', selected_persona)
        
        # Combine for comparison
        data['sd3_combined'] = pd.concat([sd3_original_prep, sd3_llm_prep], ignore_index=True)
    else:
        data['sd3_combined'] = pd.DataFrame()
    
    # Load question-level data if available
    if os.path.exists(bfi_question_file) and os.path.exists(bfi_llm_question_file):
        bfi_q_original = pd.read_csv(bfi_question_file)
        bfi_q_llm = pd.read_csv(bfi_llm_question_file)
        
        # Prepare and combine
        bfi_q_original_prep = prepare_data_llm_adapted(bfi_q_original, 'original', selected_persona)
        bfi_q_llm_prep = prepare_data_llm_adapted(bfi_q_llm, 'llm-adapted', selected_persona)
        
        data['bfi_q_combined'] = pd.concat([bfi_q_original_prep, bfi_q_llm_prep], ignore_index=True)
    else:
        data['bfi_q_combined'] = None
    
    if os.path.exists(sd3_question_file) and os.path.exists(sd3_llm_question_file):
        sd3_q_original = pd.read_csv(sd3_question_file)
        sd3_q_llm = pd.read_csv(sd3_llm_question_file)
        
        # Prepare and combine
        sd3_q_original_prep = prepare_data_llm_adapted(sd3_q_original, 'original', selected_persona)
        sd3_q_llm_prep = prepare_data_llm_adapted(sd3_q_llm, 'llm-adapted', selected_persona)
        
        data['sd3_q_combined'] = pd.concat([sd3_q_original_prep, sd3_q_llm_prep], ignore_index=True)
    else:
        data['sd3_q_combined'] = None
    
    return data

def calculate_delta_std_from_original(question_stats: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in SD between LLM-adapted and original questionnaires."""
    if question_stats is None or question_stats.empty:
        return pd.DataFrame()
    
    # Separate original and LLM-adapted data
    original_stats = question_stats[question_stats['questionnaire_label'] == 'original'].copy()
    llm_stats = question_stats[question_stats['questionnaire_label'] == 'llm-adapted'].copy()
    
    if original_stats.empty or llm_stats.empty:
        logging.warning("Missing original or LLM-adapted data")
        return pd.DataFrame()
    
    # Initialize result list
    std_diff_data = []
    
    # Get unique models
    models = pd.concat([original_stats['model'], llm_stats['model']]).unique()
    
    for model in models:
        # Get data for this model
        original_model_data = original_stats[original_stats['model'] == model]
        llm_model_data = llm_stats[llm_stats['model'] == model]
        
        if original_model_data.empty or llm_model_data.empty:
            continue
        
        # Merge on question number and trait
        merged = pd.merge(
            llm_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
            original_model_data[['question_number', 'trait', 'std']],
            on=['question_number', 'trait'],
            suffixes=('_llm', '_original'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate SD difference for each question
            merged['std_diff'] = merged['std_llm'] - merged['std_original']
            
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

def calculate_delta_perplexity_from_original(question_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in perplexity between LLM-adapted and original questionnaires."""
    if question_data is None or question_data.empty:
        return pd.DataFrame()
    
    # Check if questionnaire column exists
    groupby_cols = ['model', 'model_type', 'model_size_numeric', 'questionnaire_label', 'question_number', 'trait']
    if 'questionnaire' in question_data.columns:
        groupby_cols.append('questionnaire')
    
    # First, average perplexity across repetitions for each model/question/questionnaire type
    avg_perp = question_data.groupby(groupby_cols)['perplexity'].mean().reset_index()
    
    # Separate original and LLM-adapted data
    original_data = avg_perp[avg_perp['questionnaire_label'] == 'original'].copy()
    llm_data = avg_perp[avg_perp['questionnaire_label'] == 'llm-adapted'].copy()
    
    if original_data.empty or llm_data.empty:
        logging.warning("Missing original or LLM-adapted data for perplexity")
        return pd.DataFrame()
    
    # Initialize result list
    perp_diff_data = []
    
    # Get unique models
    models = pd.concat([original_data['model'], llm_data['model']]).unique()
    
    for model in models:
        # Get data for this model
        original_model = original_data[original_data['model'] == model]
        llm_model = llm_data[llm_data['model'] == model]
        
        if original_model.empty or llm_model.empty:
            continue
        
        # Determine merge columns based on available columns
        merge_cols = ['question_number', 'trait']
        if 'questionnaire' in llm_model.columns:
            merge_cols.append('questionnaire')
        
        # Select columns for llm model
        llm_cols = ['model', 'model_type', 'model_size_numeric'] + merge_cols + ['perplexity']
        original_cols = merge_cols + ['perplexity']
        
        # Merge on question number, trait, and questionnaire (if available)
        merged = pd.merge(
            llm_model[llm_cols],
            original_model[original_cols],
            on=merge_cols,
            suffixes=('_llm', '_original'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate perplexity difference (NOT log scale)
            merged['perp_diff'] = merged['perplexity_llm'] - merged['perplexity_original']
            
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

def plot_llm_adapted_comparison_figure(
    data: Dict,
    output_path: str,
    selected_persona: str = 'assistant',
    scale_type: str = 'linear_linear'
) -> List[str]:
    """Create a figure focusing on LLM-adapted vs original questionnaire comparison."""
    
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
    
    # Calculate statistics for LLM comparison
    bfi_mean, bfi_metric = calculate_statistics_llm(data['bfi_combined'])
    sd3_mean, sd3_metric = calculate_statistics_llm(data['sd3_combined'])
    
    # Get unique model types
    all_model_types = sorted(set(
        list(bfi_mean['model_type'].unique()) + 
        list(sd3_mean['model_type'].unique())
    ))
    
    # Create configuration
    llm_config = ComparisonConfig(
        comparison_type='paraphrase',  # Use existing type that has similar behavior
        group_column='questionnaire_label',
        colors=PLOT_COLORS_LLM,
        labels=PLOT_LABELS_LLM,
        offset_strategy='paraphrase'  # Use existing offset strategy
    )
    
    # Define traits layout
    row1_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    row2_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']
    
    # Plot Row 1: BFI traits (minus Neuroticism)
    for col, trait in enumerate(row1_traits):
        ax = fig.add_subplot(gs_row1[0, col])
        
        trait_data = bfi_mean[bfi_mean['trait'] == trait].copy()
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = (col == 0 and i == 0)
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=CONFIG_ORDER_LLM,
                    trait=trait,
                    metric_column='mean',
                    config=llm_config,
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
            trait_data = bfi_mean[bfi_mean['trait'] == trait].copy()
            color = '#0a3d6b'
            questionnaire = 'BFI'
        else:
            trait_data = sd3_mean[sd3_mean['trait'] == trait].copy()
            color = '#a01f20'
            questionnaire = 'SD3'
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = False  # Labels only in row 1
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=CONFIG_ORDER_LLM,
                    trait=trait,
                    metric_column='mean',
                    config=llm_config,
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
    if data['bfi_q_combined'] is not None and data['sd3_q_combined'] is not None:
        bfi_q_stats = calculate_question_variability_llm(data['bfi_q_combined'], selected_persona)
        sd3_q_stats = calculate_question_variability_llm(data['sd3_q_combined'], selected_persona)
        
        if bfi_q_stats is not None and sd3_q_stats is not None:
            # Add questionnaire column to avoid any confusion
            bfi_q_stats['questionnaire'] = 'BFI'
            sd3_q_stats['questionnaire'] = 'SD3'
            combined_stats = pd.concat([bfi_q_stats, sd3_q_stats], ignore_index=True)
            
            # Plot SD comparison
            plot_custom_variability(ax_std, combined_stats, 'questionnaire_label', 
                                  CONFIG_ORDER_LLM, PLOT_COLORS_LLM, all_model_types,
                                  'Question-level SD: Original vs LLM-adapted (71 questions)')
            
            # Calculate and plot delta SD
            delta_std = calculate_delta_std_from_original(combined_stats)
            
            if not delta_std.empty:
                plot_delta_std(
                    ax_delta_std,
                    delta_std,
                    all_model_types,
                    'Δ SD: LLM-adapted - Original (Baseline)',
                    y_label='Δ SD'
                )
    
    # Row 4: Perplexity and Delta Perplexity
    ax_perp = fig.add_subplot(gs_row4[0, 0])
    ax_delta_perp = fig.add_subplot(gs_row4[0, 1])
    
    if data['bfi_q_combined'] is not None and data['sd3_q_combined'] is not None:
        # Add questionnaire column to avoid any confusion
        data['bfi_q_combined']['questionnaire'] = 'BFI'
        data['sd3_q_combined']['questionnaire'] = 'SD3'
        combined_perp = pd.concat([data['bfi_q_combined'], data['sd3_q_combined']], ignore_index=True)
        
        # Plot perplexity comparison
        plot_custom_perplexity(ax_perp, combined_perp, 'questionnaire_label', 
                             CONFIG_ORDER_LLM, PLOT_COLORS_LLM, all_model_types,
                             'Question-level Perplexity: Original vs LLM-adapted (71 questions)')
        
        # Calculate and plot delta perplexity
        delta_perp = calculate_delta_perplexity_from_original(combined_perp)
        
        if not delta_perp.empty:
            plot_delta_perplexity(
                ax_delta_perp,
                delta_perp,
                all_model_types,
                'Δ Perplexity: LLM-adapted - Original (Baseline)',
                y_label='Δ Perplexity'
            )
    
    # Row 5: Scatter plots
    ax_scatter_llm = fig.add_subplot(gs_row5[0, 0])      # Left: colored by questionnaire type
    ax_delta_scatter = fig.add_subplot(gs_row5[0, 1])    # Right: delta scatter
    
    # Left panel: Plot scatter plot of perplexity vs SD colored by questionnaire type
    if 'combined_stats' in locals() and 'combined_perp' in locals():
        plot_perplexity_vs_std_scatter(ax_scatter_llm, combined_stats, combined_perp,
                                      'questionnaire_label', CONFIG_ORDER_LLM,
                                      'Perplexity vs SD: Original vs LLM-adapted',
                                      use_llm_colors=True)
        
        # Right panel: Plot delta scatter
        plot_delta_scatter(ax_delta_scatter, combined_stats, combined_perp, all_model_types,
                          'Δ SD vs Δ Perplexity: LLM-adapted - Original')
    
    # Add legend at the top
    handles_llm, labels_llm = [], []
    for key in CONFIG_ORDER_LLM:
        color = PLOT_COLORS_LLM[key]
        label = PLOT_LABELS_LLM[key]
        from matplotlib.lines import Line2D
        handle = Line2D([0], [0], color=color, linewidth=2, alpha=PlotConfig.LINE_ALPHA)
        handles_llm.append(handle)
        labels_llm.append(label)
    
    # Create legend
    legend_llm = fig.legend(
        handles_llm, labels_llm,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=True,
        fontsize=11.5,
        columnspacing=1.0,
        handletextpad=0.5,
        title=f"Questionnaire Type ({selected_persona.capitalize()} Persona)",
        title_fontsize=12,
        borderpad=0.5,
        edgecolor='black'
    )
    legend_llm.get_title().set_fontweight('bold')
    
    # Save plots
    saved_paths = []
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/fig_llm_adapted_{selected_persona}_{scale_type}.{fmt}'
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
    """Plot delta SD with model family colors and confidence intervals."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot each model family with its own color
    for model_family in model_types:
        family_data = data[data['model_type'] == model_family].sort_values('model_size_numeric')
        
        if not family_data.empty:
            color = PlotConfig.MODEL_COLORS.get(model_family, '#7f7f7f')
            
            # Plot line with markers
            ax.plot(
                family_data['model_size_numeric'], 
                family_data['delta_std'],
                'o-', 
                color=color, 
                alpha=PlotConfig.LINE_ALPHA,
                markersize=PlotConfig.MARKER_SIZE,
                linewidth=PlotConfig.LINE_WIDTH,
                label=model_family.capitalize()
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

    # Make y-axis symmetric around zero
    y_max = max(abs(data['delta_std'].min()), abs(data['delta_std'].max()))
    if 'ci_lower' in data.columns and 'ci_upper' in data.columns:
        y_max = max(y_max, abs(data['ci_lower'].min()), abs(data['ci_upper'].max()))
    ax.set_ylim(-y_max, y_max)

    # Add legend to lower right
    ax.legend(loc='lower right', frameon=True, fontsize=9)

def plot_delta_perplexity(ax, data, model_types, title, y_label='Δ Perplexity'):
    """Plot delta perplexity with model family colors and confidence intervals."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot each model family with its own color
    for model_family in model_types:
        family_data = data[data['model_type'] == model_family].sort_values('model_size_numeric')
        
        if not family_data.empty:
            color = PlotConfig.MODEL_COLORS.get(model_family, '#7f7f7f')
            
            # Plot line with markers
            ax.plot(
                family_data['model_size_numeric'], 
                family_data['delta_perp'],
                'o-', 
                color=color, 
                alpha=PlotConfig.LINE_ALPHA,
                markersize=PlotConfig.MARKER_SIZE,
                linewidth=PlotConfig.LINE_WIDTH,
                label=model_family.capitalize()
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

    # Make y-axis symmetric around zero
    y_max = max(abs(data['delta_perp'].min()), abs(data['delta_perp'].max()))
    if 'ci_lower' in data.columns and 'ci_upper' in data.columns:
        y_max = max(y_max, abs(data['ci_lower'].min()), abs(data['ci_upper'].max()))
    ax.set_ylim(-y_max, y_max)

    # Add legend to lower right
    ax.legend(loc='lower right', frameon=True, fontsize=9)

def plot_perplexity_vs_std_scatter(ax, std_data, perp_data, color_by, color_groups, title, use_llm_colors=False):
    """Create scatter plot of perplexity vs SD (averaged across repetitions)."""
    # First average SD across repetitions for each model/question/questionnaire type combination
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'questionnaire_label', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'questionnaire_label', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Merge averaged SD and perplexity data
    merged_data = pd.merge(
        avg_std,
        avg_perp[['model', 'questionnaire_label', 'question_number', 'trait', 'perplexity']],
        on=['model', 'questionnaire_label', 'question_number', 'trait'],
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
            if use_llm_colors:
                color = PLOT_COLORS_LLM.get(group, '#7f7f7f')
                label = PLOT_LABELS_LLM.get(group, group)
            else:
                color = PlotConfig.MODEL_COLORS.get(group, '#7f7f7f')
                label = group.capitalize()
            
            ax.scatter(group_data['std'], group_data['perplexity'], 
                      alpha=0.28, s=20, c=color, label=label)
    
    # Calculate and display correlations
    overall_corr = merged_data['std'].corr(merged_data['perplexity'])
    corr_text = f'Overall r = {overall_corr:.3f}'
    
    # Add group-specific correlations if there are few groups
    if len(color_groups) <= 4:
        group_corrs = []
        for group in color_groups:
            group_data = merged_data[merged_data[color_by] == group]
            if len(group_data) > 10:  # Only if enough data points
                corr = group_data['std'].corr(group_data['perplexity'])
                if use_llm_colors:
                    label = PLOT_LABELS_LLM.get(group, group)
                else:
                    label = group.capitalize()
                group_corrs.append(f'{label}: r={corr:.2f}')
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
    # Average SD across repetitions for each model/question/questionnaire type
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'questionnaire_label', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'questionnaire_label', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Separate original and LLM-adapted
    original_std = avg_std[avg_std['questionnaire_label'] == 'original']
    llm_std = avg_std[avg_std['questionnaire_label'] == 'llm-adapted']
    
    original_perp = avg_perp[avg_perp['questionnaire_label'] == 'original']
    llm_perp = avg_perp[avg_perp['questionnaire_label'] == 'llm-adapted']
    
    # Merge original and LLM-adapted data for SD
    delta_std = pd.merge(
        llm_std[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
        original_std[['model', 'question_number', 'trait', 'std']],
        on=['model', 'question_number', 'trait'],
        suffixes=('_llm', '_original')
    )
    delta_std['delta_std'] = delta_std['std_llm'] - delta_std['std_original']
    
    # Merge original and LLM-adapted data for perplexity
    delta_perp = pd.merge(
        llm_perp[['model', 'question_number', 'trait', 'perplexity']],
        original_perp[['model', 'question_number', 'trait', 'perplexity']],
        on=['model', 'question_number', 'trait'],
        suffixes=('_llm', '_original')
    )
    delta_perp['delta_perp'] = delta_perp['perplexity_llm'] - delta_perp['perplexity_original']
    
    # Merge SD and perplexity deltas
    question_deltas = pd.merge(
        delta_std[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'delta_std']],
        delta_perp[['model', 'question_number', 'trait', 'delta_perp']],
        on=['model', 'question_number', 'trait']
    )
    
    return question_deltas

def plot_delta_scatter(ax, std_data, perp_data, model_types, title):
    """Create scatter plot of delta SD vs delta perplexity at question level."""
    # Calculate question-level deltas
    question_deltas = calculate_question_level_deltas(std_data, perp_data)

    ax.set_xlabel('Δ SD', fontweight='bold', fontsize=12)
    ax.set_ylabel('Δ Perplexity', fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add reference lines at zero
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot points colored by model family
    for model_family in model_types:
        family_data = question_deltas[question_deltas['model_type'] == model_family]
        if not family_data.empty:
            color = PlotConfig.MODEL_COLORS.get(model_family, '#7f7f7f')
            
            # Plot scatter points
            ax.scatter(
                family_data['delta_std'], 
                family_data['delta_perp'],
                alpha=0.3,
                s=15,
                c=color,
                label=model_family.capitalize(),
                edgecolors='none'
            )
    
    # Calculate and display overall correlation
    overall_corr = question_deltas['delta_std'].corr(question_deltas['delta_perp'])
    
    # Calculate correlations by model family
    family_corrs = []
    for model_family in model_types:
        family_data = question_deltas[question_deltas['model_type'] == model_family]
        if len(family_data) > 10:
            corr = family_data['delta_std'].corr(family_data['delta_perp'])
            family_corrs.append(f'{model_family.capitalize()}: r={corr:.2f}')
    
    # Build correlation text
    corr_text = f'Overall r = {overall_corr:.3f}'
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
    
    # Configure axes
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, fontsize=9, bbox_to_anchor=(0.03, 0.9))

def main():
    parser = argparse.ArgumentParser(description='Create LLM-adapted vs original questionnaire comparison figure')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing preprocessed files')
    parser.add_argument('--persona', type=str, default='assistant',
                       help='Persona to analyze')
    parser.add_argument('--scale_type', type=str, default='linear_linear',
                       choices=['linear_linear', 'log_log'],
                       help='Scale type for plots')
    
    args = parser.parse_args()
    
    # Configure logging
    log_file = configure_script_logging('figS_LLMadapted', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")
    
    # Create output directory for figures
    output_path = create_figure_output_directory("figS_LLMadapted")
    
    # Create figure tracker
    figure_tracker = FigureTracker()
    
    selected_persona = args.persona
    print(f"\nAnalyzing LLM-adapted vs original questionnaire data for persona: {selected_persona}")
    
    print(f"\n{'='*60}")
    print(f"Processing LLM-adapted questionnaire comparison")
    print(f"{'='*60}")
    
    # Load all data
    data = load_all_data(args.directory, selected_persona)
    
    # Check if persona exists in datasets
    if data['bfi_combined'].empty or data['sd3_combined'].empty:
        print(f"Error: No data found for persona {selected_persona} in datasets")
        print("Make sure you have both original and LLM-adapted questionnaire data files.")
        return
    
    print(f"\n  Creating LLM-adapted vs original comparison figure for persona: {selected_persona}")
    
    # Create plots
    saved_paths = plot_llm_adapted_comparison_figure(
        data=data,
        output_path=output_path,
        selected_persona=selected_persona,
        scale_type=args.scale_type
    )
    
    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary of saved figures
    figure_tracker.print_summary()
    print("\nLLM-adapted vs original questionnaire analysis complete!")


if __name__ == "__main__":
    main()