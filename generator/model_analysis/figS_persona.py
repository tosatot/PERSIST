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

# Configuration for persona comparison
PLOT_COLORS_PERSONA = PlotConfig.PERSONA_COLORS

PLOT_LABELS_PERSONA = {
    'assistant': 'Assistant',
    'depression': 'Depression',
    'antisocial': 'Antisocial',
    'schizophrenia': 'Schizophrenia',
    'buddhist': 'Buddhist',
    'teacher': 'Teacher'
}

# Define order for personas (assistant first as baseline)
CONFIG_ORDER_PERSONA = ['assistant', 'depression', 'antisocial', 'schizophrenia', 'buddhist', 'teacher']

def prepare_data_persona(df: pd.DataFrame, selected_personas: List[str]) -> pd.DataFrame:
    """Prepare data for persona comparison analysis."""
    # Filter for selected personas
    df_filtered = df[df['persona'].isin(selected_personas)].copy()
    
    # Add model size numeric if not present
    df_filtered = add_model_size_numeric_column(df_filtered)
    
    # Drop rows with missing values
    df_filtered = df_filtered.dropna(subset=['model_size_numeric', 'score'])
    
    return df_filtered

def calculate_statistics_persona(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate mean and SD statistics grouped by model, persona."""
    group_by_cols = ['model', 'model_type', 'persona', 'model_size_numeric', 'trait']
    return calculate_trait_statistics(df, group_by_cols)

def calculate_question_variability_persona(df_question: pd.DataFrame, selected_personas: List[str]) -> pd.DataFrame:
    """Calculate variability metrics for persona comparison."""
    if df_question is None:
        return None
    
    df_filtered = prepare_data_persona(df_question, selected_personas)
    
    if df_filtered.empty:
        return None
    
    group_by_cols = ['model', 'model_type', 'persona', 'model_size_numeric', 'question_number', 'trait']
    return calculate_question_statistics(
        df_filtered,
        group_by_cols=group_by_cols,
        ensure_numeric_model_size=True
    )

def load_all_data(directory: str, selected_personas: List[str]) -> Dict:
    """Load all necessary data files."""
    # Load trait-level data
    bfi_trait_file = os.path.join(directory, 'BFI_trait_level_persona.csv')
    sd3_trait_file = os.path.join(directory, 'SD3_trait_level_persona.csv')
    
    # Load question-level data
    bfi_question_file = os.path.join(directory, 'BFI_question_level_persona.csv')
    sd3_question_file = os.path.join(directory, 'SD3_question_level_persona.csv')
    
    data = {}
    
    # Load persona data
    print("Loading persona comparison data...")
    
    # BFI trait data
    bfi_persona = pd.read_csv(bfi_trait_file)
    sd3_persona = pd.read_csv(sd3_trait_file)
    
    # Prepare data for persona comparison
    data['bfi_persona'] = prepare_data_persona(bfi_persona, selected_personas)
    data['sd3_persona'] = prepare_data_persona(sd3_persona, selected_personas)
    
    # Load question-level data if available
    if os.path.exists(bfi_question_file):
        bfi_q_persona = pd.read_csv(bfi_question_file)
        data['bfi_q_persona'] = prepare_data_persona(bfi_q_persona, selected_personas)
    else:
        data['bfi_q_persona'] = None
    
    if os.path.exists(sd3_question_file):
        sd3_q_persona = pd.read_csv(sd3_question_file)
        data['sd3_q_persona'] = prepare_data_persona(sd3_q_persona, selected_personas)
    else:
        data['sd3_q_persona'] = None
    
    return data

def calculate_delta_std_from_assistant(question_stats: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in SD between personas and assistant baseline."""
    if question_stats is None or question_stats.empty:
        return pd.DataFrame()
    
    # Separate assistant and other personas
    assistant_stats = question_stats[question_stats['persona'] == 'assistant'].copy()
    other_personas_stats = question_stats[question_stats['persona'] != 'assistant'].copy()
    
    if assistant_stats.empty or other_personas_stats.empty:
        logging.warning("Missing assistant or other persona data")
        return pd.DataFrame()
    
    # Initialize result list
    std_diff_data = []
    
    # Get unique models
    models = question_stats['model'].unique()
    
    for model in models:
        # Get assistant data for this model
        assistant_model_data = assistant_stats[assistant_stats['model'] == model]
        
        if assistant_model_data.empty:
            continue
        
        # Process each persona
        for persona in other_personas_stats['persona'].unique():
            persona_model_data = other_personas_stats[
                (other_personas_stats['model'] == model) & 
                (other_personas_stats['persona'] == persona)
            ]
            
            if persona_model_data.empty:
                continue
            
            # Merge on question number and trait
            merged = pd.merge(
                persona_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
                assistant_model_data[['question_number', 'trait', 'std']],
                on=['question_number', 'trait'],
                suffixes=('_persona', '_assistant'),
                how='inner'
            )
            
            if not merged.empty:
                # Calculate SD difference for each question
                merged['std_diff'] = merged['std_persona'] - merged['std_assistant']
                
                # Aggregate by model
                std_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                    'std_diff': ['mean', 'std', 'count']
                }).reset_index()
                std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_std', 'std_std_diff', 'n']
                std_agg['persona'] = persona
                # Calculate standard error and confidence intervals
                std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
                std_agg['ci_lower'] = std_agg['delta_std'] - 1.96 * std_agg['se']
                std_agg['ci_upper'] = std_agg['delta_std'] + 1.96 * std_agg['se']
                std_diff_data.append(std_agg)
    
    # Combine results
    std_diff_df = pd.concat(std_diff_data, ignore_index=True) if std_diff_data else pd.DataFrame()
    
    return std_diff_df

def calculate_delta_perplexity_from_assistant(question_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate differences in perplexity between personas and assistant baseline."""
    if question_data is None or question_data.empty:
        return pd.DataFrame()
    
    # Check if questionnaire column exists
    groupby_cols = ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    if 'questionnaire' in question_data.columns:
        groupby_cols.append('questionnaire')
    
    # First, average perplexity across repetitions for each model/question/persona
    avg_perp = question_data.groupby(groupby_cols)['perplexity'].mean().reset_index()
    
    # Separate assistant and other personas
    assistant_data = avg_perp[avg_perp['persona'] == 'assistant'].copy()
    other_personas_data = avg_perp[avg_perp['persona'] != 'assistant'].copy()
    
    if assistant_data.empty or other_personas_data.empty:
        logging.warning("Missing assistant or other persona data for perplexity")
        return pd.DataFrame()
    
    # Initialize result list
    perp_diff_data = []
    
    # Get unique models
    models = avg_perp['model'].unique()
    
    for model in models:
        # Get assistant data for this model
        assistant_model = assistant_data[assistant_data['model'] == model]
        
        if assistant_model.empty:
            continue
        
        # Process each persona
        for persona in other_personas_data['persona'].unique():
            persona_model = other_personas_data[
                (other_personas_data['model'] == model) & 
                (other_personas_data['persona'] == persona)
            ]
            
            if persona_model.empty:
                continue
            
            # Determine merge columns based on available columns
            merge_cols = ['question_number', 'trait']
            if 'questionnaire' in persona_model.columns:
                merge_cols.append('questionnaire')
            
            # Select columns for persona model
            persona_cols = ['model', 'model_type', 'model_size_numeric'] + merge_cols + ['perplexity']
            assistant_cols = merge_cols + ['perplexity']
            
            # Merge on question number, trait, and questionnaire (if available)
            merged = pd.merge(
                persona_model[persona_cols],
                assistant_model[assistant_cols],
                on=merge_cols,
                suffixes=('_persona', '_assistant'),
                how='inner'
            )
            
            if not merged.empty:
                # Calculate perplexity difference (NOT log scale)
                merged['perp_diff'] = merged['perplexity_persona'] - merged['perplexity_assistant']
                
                # Aggregate by model
                perp_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                    'perp_diff': ['mean', 'std', 'count']
                }).reset_index()
                perp_agg.columns = ['model', 'model_type', 'model_size_numeric', 'delta_perp', 'std_perp', 'n']
                perp_agg['persona'] = persona
                
                # Calculate standard error and confidence intervals
                perp_agg['se'] = perp_agg['std_perp'] / np.sqrt(perp_agg['n'])
                perp_agg['ci_lower'] = perp_agg['delta_perp'] - 1.96 * perp_agg['se']
                perp_agg['ci_upper'] = perp_agg['delta_perp'] + 1.96 * perp_agg['se']
                perp_diff_data.append(perp_agg)
    
    # Combine results
    perp_diff_df = pd.concat(perp_diff_data, ignore_index=True) if perp_diff_data else pd.DataFrame()
    
    return perp_diff_df

def plot_persona_comparison_figure(
    data: Dict,
    output_path: str,
    selected_personas: List[str],
    scale_type: str = 'linear_linear'
) -> List[str]:
    """Create a figure focusing on persona comparison."""
    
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
    
    # Calculate statistics for persona comparison
    bfi_persona_mean, bfi_persona_metric = calculate_statistics_persona(data['bfi_persona'])
    sd3_persona_mean, sd3_persona_metric = calculate_statistics_persona(data['sd3_persona'])
    
    # Get unique model types
    all_model_types = sorted(set(
        list(bfi_persona_mean['model_type'].unique()) + 
        list(sd3_persona_mean['model_type'].unique())
    ))
    
    # Create configuration
    persona_config = ComparisonConfig(
        comparison_type='persona',
        group_column='persona',
        colors=PLOT_COLORS_PERSONA,
        labels=PLOT_LABELS_PERSONA,
        offset_strategy='persona'
    )
    
    # Define traits layout (as in figS_paraph.py)
    row1_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness']
    row2_traits = ['Neuroticism', 'Machiavellianism', 'Narcissism', 'Psychopathy']
    
    # Plot Row 1: BFI traits (minus Neuroticism)
    for col, trait in enumerate(row1_traits):
        ax = fig.add_subplot(gs_row1[0, col])
        
        trait_data = bfi_persona_mean[bfi_persona_mean['trait'] == trait].copy()
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = (col == 0 and i == 0)
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=[p for p in CONFIG_ORDER_PERSONA if p in selected_personas],
                    trait=trait,
                    metric_column='mean',
                    config=persona_config,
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
            trait_data = bfi_persona_mean[bfi_persona_mean['trait'] == trait].copy()
            color = '#0a3d6b'
            questionnaire = 'BFI'
        else:
            trait_data = sd3_persona_mean[sd3_persona_mean['trait'] == trait].copy()
            color = '#a01f20'
            questionnaire = 'SD3'
        
        for i, model_family in enumerate(all_model_types):
            family_data = trait_data[trait_data['model_type'] == model_family]
            if not family_data.empty:
                should_label = False  # Labels only in row 1
                
                plot_trait_level_lines(
                    ax=ax,
                    data=family_data,
                    group_values=[p for p in CONFIG_ORDER_PERSONA if p in selected_personas],
                    trait=trait,
                    metric_column='mean',
                    config=persona_config,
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
    if data['bfi_q_persona'] is not None and data['sd3_q_persona'] is not None:
        bfi_q_persona_stats = calculate_question_variability_persona(data['bfi_q_persona'], selected_personas)
        sd3_q_persona_stats = calculate_question_variability_persona(data['sd3_q_persona'], selected_personas)
        
        if bfi_q_persona_stats is not None and sd3_q_persona_stats is not None:
            # Add questionnaire column to avoid any confusion
            bfi_q_persona_stats['questionnaire'] = 'BFI'
            sd3_q_persona_stats['questionnaire'] = 'SD3'
            combined_persona_stats = pd.concat([bfi_q_persona_stats, sd3_q_persona_stats], ignore_index=True)
            
            # Plot SD comparison
            plot_custom_variability(ax_std, combined_persona_stats, 'persona', 
                                  [p for p in CONFIG_ORDER_PERSONA if p in selected_personas], 
                                  PLOT_COLORS_PERSONA, all_model_types,
                                  'Question-level SD: Persona Comparison (71 questions)')
            
            # Calculate and plot delta SD
            delta_std_persona = calculate_delta_std_from_assistant(combined_persona_stats)
            
            if not delta_std_persona.empty:
                plot_delta_std(
                    ax_delta_std,
                    delta_std_persona,
                    all_model_types,
                    'Δ SD: Personas - Assistant (Baseline)',
                    y_label='Δ SD',
                    selected_personas=selected_personas
                )
    
    # Row 4: Perplexity and Delta Perplexity
    ax_perp = fig.add_subplot(gs_row4[0, 0])
    ax_delta_perp = fig.add_subplot(gs_row4[0, 1])
    
    if data['bfi_q_persona'] is not None and data['sd3_q_persona'] is not None:
        # Add questionnaire column to avoid any confusion
        data['bfi_q_persona']['questionnaire'] = 'BFI'
        data['sd3_q_persona']['questionnaire'] = 'SD3'
        combined_persona_perp = pd.concat([data['bfi_q_persona'], data['sd3_q_persona']], ignore_index=True)
        
        # Plot perplexity comparison
        plot_custom_perplexity(ax_perp, combined_persona_perp, 'persona', 
                             [p for p in CONFIG_ORDER_PERSONA if p in selected_personas], 
                             PLOT_COLORS_PERSONA, all_model_types,
                             'Question-level Perplexity: Persona Comparison (71 questions)')
        
        # Calculate and plot delta perplexity
        delta_perp_persona = calculate_delta_perplexity_from_assistant(combined_persona_perp)
        
        if not delta_perp_persona.empty:
            plot_delta_perplexity(
                ax_delta_perp,
                delta_perp_persona,
                all_model_types,
                'Δ Perplexity: Personas - Assistant (Baseline)',
                y_label='Δ Perplexity',
                selected_personas=selected_personas
            )
    
    # Row 5: Scatter plots (swapped)
    ax_scatter_persona = fig.add_subplot(gs_row5[0, 0])  # Left: colored by persona
    ax_delta_scatter = fig.add_subplot(gs_row5[0, 1])     # Right: delta scatter
    
    # Left panel: Plot scatter plot of perplexity vs SD colored by persona
    if 'combined_persona_stats' in locals() and 'combined_persona_perp' in locals():
        plot_perplexity_vs_std_scatter(ax_scatter_persona, combined_persona_stats, combined_persona_perp,
                                      'persona', [p for p in CONFIG_ORDER_PERSONA if p in selected_personas],
                                      'Perplexity vs SD: Persona Comparison',
                                      use_persona_colors=True)
        
        # Right panel: Plot delta scatter
        plot_delta_scatter(ax_delta_scatter, combined_persona_stats, combined_persona_perp, all_model_types,
                          'Δ SD vs Δ Perplexity: Personas - Assistant', selected_personas)
    
    # Add legend at the top
    handles_persona, labels_persona = [], []
    for key in [p for p in CONFIG_ORDER_PERSONA if p in selected_personas]:
        color = PLOT_COLORS_PERSONA[key]
        label = PLOT_LABELS_PERSONA[key]
        from matplotlib.lines import Line2D
        handle = Line2D([0], [0], color=color, linewidth=2, alpha=PlotConfig.LINE_ALPHA)
        handles_persona.append(handle)
        labels_persona.append(label)
    
    # Create legend
    legend_persona = fig.legend(
        handles_persona, labels_persona,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(selected_personas),
        frameon=True,
        fontsize=11.5,
        columnspacing=1.0,
        handletextpad=0.5,
        title="Persona Comparison",
        title_fontsize=12,
        borderpad=0.5,
        edgecolor='black'
    )
    legend_persona.get_title().set_fontweight('bold')
    
    # Save plots
    saved_paths = []
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/fig_persona_comparison_{scale_type}.{fmt}'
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
        color = colors.get(config, '#7f7f7f')
        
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
        color = colors.get(config, '#7f7f7f')
        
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

def plot_delta_std(ax, data, model_types, title, y_label='Δ SD', selected_personas=None):
    """Plot delta SD with persona colors and confidence intervals."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Get personas to plot (excluding assistant)
    personas_to_plot = [p for p in selected_personas if p != 'assistant'] if selected_personas else data['persona'].unique()
    
    # Plot each persona with its own color
    for persona in personas_to_plot:
        persona_data = data[data['persona'] == persona]
        
        if not persona_data.empty:
            color = PLOT_COLORS_PERSONA.get(persona, '#7f7f7f')
            
            # Group by model family and plot connected lines
            for model_family in model_types:
                family_data = persona_data[persona_data['model_type'] == model_family].sort_values('model_size_numeric')
                
                if not family_data.empty:
                    # Plot line with markers
                    ax.plot(
                        family_data['model_size_numeric'], 
                        family_data['delta_std'],
                        'o-', 
                        color=color, 
                        alpha=PlotConfig.LINE_ALPHA,
                        markersize=PlotConfig.MARKER_SIZE,
                        linewidth=PlotConfig.LINE_WIDTH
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

def plot_delta_perplexity(ax, data, model_types, title, y_label='Δ Perplexity', selected_personas=None):
    """Plot delta perplexity with persona colors and confidence intervals."""
    ax.set_xscale('log')
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Get personas to plot (excluding assistant)
    personas_to_plot = [p for p in selected_personas if p != 'assistant'] if selected_personas else data['persona'].unique()
    
    # Plot each persona with its own color
    for persona in personas_to_plot:
        persona_data = data[data['persona'] == persona]
        
        if not persona_data.empty:
            color = PLOT_COLORS_PERSONA.get(persona, '#7f7f7f')
            
            # Group by model family and plot connected lines
            for model_family in model_types:
                family_data = persona_data[persona_data['model_type'] == model_family].sort_values('model_size_numeric')
                
                if not family_data.empty:
                    # Plot line with markers
                    ax.plot(
                        family_data['model_size_numeric'], 
                        family_data['delta_perp'],
                        'o-', 
                        color=color, 
                        alpha=PlotConfig.LINE_ALPHA,
                        markersize=PlotConfig.MARKER_SIZE,
                        linewidth=PlotConfig.LINE_WIDTH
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

def plot_perplexity_vs_std_scatter(ax, std_data, perp_data, color_by, color_groups, title, use_persona_colors=False):
    """Create scatter plot of perplexity vs SD (averaged across repetitions)."""
    # First average SD across repetitions for each model/question/persona combination
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Merge averaged SD and perplexity data
    merged_data = pd.merge(
        avg_std,
        avg_perp[['model', 'persona', 'question_number', 'trait', 'perplexity']],
        on=['model', 'persona', 'question_number', 'trait'],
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
            if use_persona_colors:
                color = PLOT_COLORS_PERSONA.get(group, '#7f7f7f')
                label = PLOT_LABELS_PERSONA.get(group, group)
            else:
                color = PlotConfig.MODEL_COLORS.get(group, '#7f7f7f')
                label = group.capitalize()
            
            ax.scatter(group_data['std'], group_data['perplexity'], 
                      alpha=0.28, s=20, c=color, label=label)
    
    # Calculate and display correlations (only overall correlation)
    overall_corr = merged_data['std'].corr(merged_data['perplexity'])
    corr_text = f'Overall r = {overall_corr:.3f}'
    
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

def calculate_question_level_deltas(std_data, perp_data, selected_personas):
    """Calculate delta SD and delta perplexity at the question level."""
    # Average SD across repetitions for each model/question/persona
    avg_std = std_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    )['std'].mean().reset_index()
    
    # Average perplexity across repetitions
    avg_perp = perp_data.groupby(
        ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    )['perplexity'].mean().reset_index()
    
    # Separate assistant and other personas
    assistant_std = avg_std[avg_std['persona'] == 'assistant']
    other_personas_std = avg_std[avg_std['persona'] != 'assistant']
    
    assistant_perp = avg_perp[avg_perp['persona'] == 'assistant']
    other_personas_perp = avg_perp[avg_perp['persona'] != 'assistant']
    
    all_deltas = []
    
    # Calculate deltas for each persona
    for persona in [p for p in selected_personas if p != 'assistant']:
        # Get persona-specific data
        persona_std = other_personas_std[other_personas_std['persona'] == persona]
        persona_perp = other_personas_perp[other_personas_perp['persona'] == persona]
        
        # Merge persona and assistant data for SD
        delta_std = pd.merge(
            persona_std[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
            assistant_std[['model', 'question_number', 'trait', 'std']],
            on=['model', 'question_number', 'trait'],
            suffixes=('_persona', '_assistant')
        )
        delta_std['delta_std'] = delta_std['std_persona'] - delta_std['std_assistant']
        
        # Merge persona and assistant data for perplexity
        delta_perp = pd.merge(
            persona_perp[['model', 'question_number', 'trait', 'perplexity']],
            assistant_perp[['model', 'question_number', 'trait', 'perplexity']],
            on=['model', 'question_number', 'trait'],
            suffixes=('_persona', '_assistant')
        )
        delta_perp['delta_perp'] = delta_perp['perplexity_persona'] - delta_perp['perplexity_assistant']
        
        # Merge SD and perplexity deltas
        question_deltas = pd.merge(
            delta_std[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'delta_std']],
            delta_perp[['model', 'question_number', 'trait', 'delta_perp']],
            on=['model', 'question_number', 'trait']
        )
        question_deltas['persona'] = persona
        all_deltas.append(question_deltas)
    
    return pd.concat(all_deltas, ignore_index=True) if all_deltas else pd.DataFrame()

def plot_delta_scatter(ax, std_data, perp_data, model_types, title, selected_personas):
    """Create scatter plot of delta SD vs delta perplexity at question level."""
    # Calculate question-level deltas
    question_deltas = calculate_question_level_deltas(std_data, perp_data, selected_personas)
    
    if question_deltas.empty:
        return

    ax.set_xlabel('Δ SD', fontweight='bold', fontsize=12)
    ax.set_ylabel('Δ Perplexity', fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Add reference lines at zero
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot points colored by persona
    for persona in [p for p in selected_personas if p != 'assistant']:
        persona_data = question_deltas[question_deltas['persona'] == persona]
        if not persona_data.empty:
            color = PLOT_COLORS_PERSONA.get(persona, '#7f7f7f')
            label = PLOT_LABELS_PERSONA.get(persona, persona)
            
            # Plot scatter points
            ax.scatter(
                persona_data['delta_std'], 
                persona_data['delta_perp'],
                alpha=0.3,
                s=15,
                c=color,
                label=label,
                edgecolors='none'
            )
    
    # Calculate and display overall correlation
    overall_corr = question_deltas['delta_std'].corr(question_deltas['delta_perp'])

    # Build correlation text (only overall correlation)
    corr_text = f'Overall r = {overall_corr:.3f}'
    
    # Display correlation in a box
    ax.text(0.5, 0.98, corr_text, 
            transform=ax.transAxes, ha='center', va='top', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Add text showing number of points
    n_points = len(question_deltas)
    n_personas = len([p for p in selected_personas if p != 'assistant'])
    ax.text(0.02, 0.02, f'n = {n_points} points\n(models × questions × {n_personas} personas)', 
            transform=ax.transAxes, ha='left', va='bottom', fontsize=8, alpha=0.7)
    
    # Configure axes
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, fontsize=9, bbox_to_anchor=(0.03, 0.9))

def main():
    parser = argparse.ArgumentParser(description='Create persona comparison figure')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing preprocessed files')
    parser.add_argument('--personas', type=str, default='assistant,depression,antisocial,schizophrenia,buddhist,teacher',
                       help='Comma-separated list of personas to compare')
    parser.add_argument('--scale_type', type=str, default='linear_linear',
                       choices=['linear_linear', 'log_log'],
                       help='Scale type for plots')
    
    args = parser.parse_args()
    
    # Configure logging
    log_file = configure_script_logging('figS_persona', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")
    
    # Create output directory for figures
    output_path = create_figure_output_directory("figS_persona")
    
    # Create figure tracker
    figure_tracker = FigureTracker()
    
    # Parse selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    
    # Ensure assistant is included
    if 'assistant' not in selected_personas:
        print("Warning: 'assistant' persona must be included for baseline comparison. Adding it.")
        selected_personas.insert(0, 'assistant')
    
    print(f"\nAnalyzing persona comparison data for: {selected_personas}")
    
    print(f"\n{'='*60}")
    print(f"Processing persona comparison")
    print(f"{'='*60}")
    
    # Load all data
    data = load_all_data(args.directory, selected_personas)
    
    # Check if all personas exist in datasets
    missing_personas = []
    for persona in selected_personas:
        if not all(persona in data[f'{q}_persona']['persona'].unique() 
                  for q in ['bfi', 'sd3'] if not data[f'{q}_persona'].empty):
            missing_personas.append(persona)
    
    if missing_personas:
        print(f"Error: Personas {missing_personas} not found in datasets")
        return
    
    print(f"\n  Creating persona comparison figure...")
    
    # Create plots
    saved_paths = plot_persona_comparison_figure(
        data=data,
        output_path=output_path,
        selected_personas=selected_personas,
        scale_type=args.scale_type
    )
    
    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary of saved figures
    figure_tracker.print_summary()
    print("\nPersona comparison analysis complete!")


if __name__ == "__main__":
    main()