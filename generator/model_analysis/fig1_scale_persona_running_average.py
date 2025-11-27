#!/usr/bin/env python3

from fig_base_plotting import *
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def prepare_data_scale(df: pd.DataFrame, selected_personas: List[str]) -> pd.DataFrame:
    """Prepare data for model family scaling analysis."""
    prepared_df = prepare_data_generic(
        df,
        filters={'persona': selected_personas},
        required_columns=['model_size_numeric', 'model_type'],
        drop_na_columns=['model_size_numeric']
    )
    return prepared_df


def prepare_data_persona(df: pd.DataFrame, selected_personas: List[str]) -> pd.DataFrame:
    """Prepare data for persona comparison analysis."""
    prepared_df = prepare_data_generic(
        df,
        filters={'persona': selected_personas},
        required_columns=['model_size_numeric'],
        numeric_columns=['score'],
        drop_na_columns=['model_size_numeric']
    )
    return prepared_df


def calculate_statistics_scale(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate mean and STD statistics grouped by model family."""
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'persona', 'trait']
    return calculate_trait_statistics(df, group_by_cols)


def calculate_statistics_persona(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate aggregate statistics for persona comparison."""
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'persona', 'trait']
    return calculate_trait_statistics(df, group_by_cols)


def calculate_question_variability_scale(df_question: pd.DataFrame, persona: str) -> pd.DataFrame:
    """Calculate variability metrics for each question across runs."""
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'question_number', 'trait']
    return calculate_question_statistics(
        df_question,
        group_by_cols=group_by_cols,
        filters={'persona': persona},
        ensure_numeric_model_size=True
    )


def calculate_question_variability_persona(df_question: pd.DataFrame, selected_personas: List[str]) -> pd.DataFrame:
    """Calculate variability metrics for persona analysis."""
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'persona', 'question_number', 'trait']
    return calculate_question_statistics(
        df_question,
        group_by_cols=group_by_cols,
        filters={'persona': selected_personas},
        ensure_numeric_model_size=True
    )


def calculate_persona_differences_from_assistant(
    question_stats: pd.DataFrame,
    df_question: pd.DataFrame,
    selected_personas: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate differences in STD and perplexity from assistant baseline.
    
    Returns:
        Tuple of (std_differences, perplexity_differences) DataFrames
    """
    if 'assistant' not in selected_personas:
        logging.warning("Assistant not in selected personas, cannot calculate differences")
        return pd.DataFrame(), pd.DataFrame()
    
    # Get assistant data as baseline
    assistant_stats = question_stats[question_stats['persona'] == 'assistant'].copy()
    assistant_stats = assistant_stats.rename(columns={'std': 'assistant_std', 'mean': 'assistant_mean'})
    
    # Get perplexity for assistant
    assistant_perplexity = df_question[df_question['persona'] == 'assistant'].groupby(
        ['model', 'model_type', 'model_size_numeric', 'question_number']
    )['perplexity'].mean().reset_index()
    assistant_perplexity = assistant_perplexity.rename(columns={'perplexity': 'assistant_perplexity'})
    
    # Initialize result lists
    std_diff_data = []
    perplexity_diff_data = []
    
    # Calculate differences for each persona
    for persona in selected_personas:
        if persona == 'assistant':
            continue
            
        # Get persona data
        persona_stats = question_stats[question_stats['persona'] == persona].copy()
        
        # Merge with assistant baseline for STD
        merged_std = pd.merge(
            persona_stats,
            assistant_stats[['model', 'question_number', 'assistant_std']],
            on=['model', 'question_number'],
            how='inner'
        )
        
        if not merged_std.empty:
            # Calculate STD difference for each question
            merged_std['std_diff'] = merged_std['std'] - merged_std['assistant_std']
            
            # Aggregate by model
            std_agg = merged_std.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                'std_diff': ['mean', 'std', 'count']
            }).reset_index()
            std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'mean_std_diff', 'std_std_diff', 'n']
            std_agg['persona'] = persona
            # Calculate standard error and confidence intervals
            std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
            std_agg['ci_lower'] = std_agg['mean_std_diff'] - 1.96 * std_agg['se']
            std_agg['ci_upper'] = std_agg['mean_std_diff'] + 1.96 * std_agg['se']
            std_diff_data.append(std_agg)
        
        # Get perplexity for persona
        persona_perplexity = df_question[df_question['persona'] == persona].groupby(
            ['model', 'model_type', 'model_size_numeric', 'question_number']
        )['perplexity'].mean().reset_index()
        
        # Merge with assistant baseline for perplexity
        merged_perplexity = pd.merge(
            persona_perplexity,
            assistant_perplexity,
            on=['model', 'model_type', 'model_size_numeric', 'question_number'],
            how='inner'
        )
        
        if not merged_perplexity.empty:
            # Calculate perplexity difference for each question
            merged_perplexity['perplexity_diff'] = merged_perplexity['perplexity'] - merged_perplexity['assistant_perplexity']
            
            # Aggregate by model
            perplexity_agg = merged_perplexity.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                'perplexity_diff': ['mean', 'std', 'count']
            }).reset_index()
            perplexity_agg.columns = ['model', 'model_type', 'model_size_numeric', 'mean_perplexity_diff', 'std_perplexity_diff', 'n']
            perplexity_agg['persona'] = persona
            # Calculate standard error and confidence intervals
            perplexity_agg['se'] = perplexity_agg['std_perplexity_diff'] / np.sqrt(perplexity_agg['n'])
            perplexity_agg['ci_lower'] = perplexity_agg['mean_perplexity_diff'] - 1.96 * perplexity_agg['se']
            perplexity_agg['ci_upper'] = perplexity_agg['mean_perplexity_diff'] + 1.96 * perplexity_agg['se']
            perplexity_diff_data.append(perplexity_agg)
    
    # Combine results
    std_diff_df = pd.concat(std_diff_data, ignore_index=True) if std_diff_data else pd.DataFrame()
    perplexity_diff_df = pd.concat(perplexity_diff_data, ignore_index=True) if perplexity_diff_data else pd.DataFrame()
    
    return std_diff_df, perplexity_diff_df


def calculate_running_average_with_adaptive_window(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    window_half_width: float = 5.0
) -> pd.DataFrame:
    """
    Calculate running average with adaptive window size for logarithmic scale.
    
    The window size increases logarithmically with model size to account for
    the increasing spacing between models on a log scale.
    
    Args:
        data: DataFrame with x and y columns
        x_column: Column name for x-axis (model size)
        y_column: Column name for y-axis (metric to average)
        window_half_width: Base half-width of the window in log10 space
    
    Returns:
        DataFrame with running average values
    """
    # Sort by x value
    data = data.sort_values(x_column).copy()
    
    # Get unique x values for evaluation points
    x_values = sorted(data[x_column].unique())
    
    results = []
    
    for x in x_values:
        # Adaptive window that increases with model size
        # Ultra aggressive scaling for models > 50B to ensure extremely smooth curves
        if x >= 400:
            # Massive window for very large models - essentially global smoothing
            adaptive_window = window_half_width * (40 + 5 * np.log10(x / 10))
        elif x >= 200:
            # Very large window for models >= 200B
            adaptive_window = window_half_width * (30 + 4 * np.log10(x / 10))
        elif x >= 100:
            # Large window for models >= 100B
            adaptive_window = window_half_width * (20 + 3 * np.log10(x / 10))
        elif x >= 50:
            # Very aggressive window for mid-size models
            adaptive_window = window_half_width * (12 + 2.5 * np.log10(x / 10))
        else:
            # Original formula for smaller models
            adaptive_window = window_half_width * (1 + np.log10(max(x, 10) / 10))
        
        # Find all points within the window
        mask = np.abs(data[x_column] - x) <= adaptive_window
        window_data = data[mask]
        
        if len(window_data) > 0:
            # Calculate weighted average based on distance
            distances = np.abs(window_data[x_column] - x)
            weights = np.exp(-distances / adaptive_window)  # Exponential decay
            
            # Weighted mean
            weighted_mean = np.average(window_data[y_column], weights=weights)
            
            # Weighted standard error
            weighted_var = np.average((window_data[y_column] - weighted_mean)**2, weights=weights)
            weighted_se = np.sqrt(weighted_var / len(window_data))
            
            results.append({
                x_column: x,
                f'{y_column}_smooth': weighted_mean,
                f'{y_column}_smooth_se': weighted_se,
                'n_points': len(window_data),
                'window_size': adaptive_window
            })
    
    return pd.DataFrame(results)


def plot_full_page_scale_persona_figure(
    bfi_mean_stats: pd.DataFrame,
    bfi_metric_stats: pd.DataFrame,
    sd3_mean_stats: pd.DataFrame,
    sd3_metric_stats: pd.DataFrame,
    bfi_question_stats: pd.DataFrame,
    sd3_question_stats: pd.DataFrame,
    bfi_df_question: pd.DataFrame,
    sd3_df_question: pd.DataFrame,
    bfi_persona_mean_stats: pd.DataFrame,
    bfi_persona_metric_stats: pd.DataFrame,
    sd3_persona_mean_stats: pd.DataFrame,
    sd3_persona_metric_stats: pd.DataFrame,
    bfi_persona_question_stats: pd.DataFrame,
    sd3_persona_question_stats: pd.DataFrame,
    bfi_persona_df_question: pd.DataFrame,
    sd3_persona_df_question: pd.DataFrame,
    output_path: str,
    scale_persona: str,
    selected_personas: List[str],
    scale_type: str
) -> List[str]:
    """Create a full-page 6x4 grid figure combining scaling and persona analysis."""
    
    # Add these at the start of the function to avoid duplicate legend labels
    baseline_label_added_scale = False
    baseline_label_added_persona = False
    
    PlotConfig.apply_style()
    
    # Create figure with 6 rows x 4 columns for full page
    fig = plt.figure(figsize=[18, 20])
    
    # Create main grid spec with 2 columns (scaling vs persona)
    gs_main = fig.add_gridspec(1, 2, wspace=0.20, left=0.06, right=0.94, top=0.92, bottom=0.03)
    
    # Create sub-gridspecs for each half
    gs_left = gs_main[0, 0].subgridspec(6, 2, height_ratios=[1, 1, 1, 1, 1.5, 1.5], 
                                        hspace=0.35, wspace=0.15)
    gs_right = gs_main[0, 1].subgridspec(6, 2, height_ratios=[1, 1, 1, 1, 1.5, 1.5], 
                                         hspace=0.35, wspace=0.15)
    
    # === LEFT SIDE: SCALING ANALYSIS ===
    
    # Get all model families for scaling
    all_model_families_scale = sorted(set(
        list(bfi_mean_stats['model_type'].unique()) + 
        list(sd3_mean_stats['model_type'].unique())
    ))
    
    # Create configuration for scale comparison
    scale_config = ComparisonConfig(
        comparison_type='scale',
        group_column='model_type',
        colors=PlotConfig.MODEL_COLORS,
        labels={k: k[0].upper() + k[1:] for k in PlotConfig.MODEL_COLORS.keys()},
        offset_strategy='none'
    )
    
    # === RIGHT SIDE: PERSONA ANALYSIS ===
    
    # Get all model families for persona
    all_model_families_persona = sorted(set(
        list(bfi_persona_mean_stats['model_type'].unique()) + 
        list(sd3_persona_mean_stats['model_type'].unique())
    ))
    
    # Create configuration for persona comparison
    persona_config = ComparisonConfig(
        comparison_type='persona',
        group_column='persona',
        colors=PlotConfig.PERSONA_COLORS,
        labels={p: p.capitalize() for p in selected_personas},
        offset_strategy='persona'
    )
    
    # Define traits for each row
    bfi_traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    sd3_traits = ['Machiavellianism', 'Narcissism', 'Psychopathy']
    
    # Layout: alternate between BFI and SD3 traits
    trait_layout = [
        # Row 1: O, C (BFI)
        ('Openness', 'BFI'), ('Conscientiousness', 'BFI'), 
        ('Openness', 'BFI'), ('Conscientiousness', 'BFI'),
        # Row 2: E, A (BFI)
        ('Extraversion', 'BFI'), ('Agreeableness', 'BFI'),
        ('Extraversion', 'BFI'), ('Agreeableness', 'BFI'),
        # Row 3: N (BFI), M (SD3)
        ('Neuroticism', 'BFI'), ('Machiavellianism', 'SD3'),
        ('Neuroticism', 'BFI'), ('Machiavellianism', 'SD3'),
        # Row 4: N, P (SD3)
        ('Narcissism', 'SD3'), ('Psychopathy', 'SD3'),
        ('Narcissism', 'SD3'), ('Psychopathy', 'SD3')
    ]
    
    # Plot individual traits (rows 1-4)
    for idx, (trait, questionnaire) in enumerate(trait_layout):
        row = idx // 4
        col = idx % 4
        
        # Determine which gridspec to use based on column
        if col < 2:  # Scaling panels (left side)
            ax = fig.add_subplot(gs_left[row, col])
            
            # Select appropriate data for scaling
            if questionnaire == 'BFI':
                trait_data = bfi_mean_stats
            else:  # SD3
                trait_data = sd3_mean_stats
            
            # Filter for this trait and persona
            trait_mean = trait_data[
                (trait_data['trait'] == trait) & 
                (trait_data['persona'] == scale_persona)
            ]
            
            # Plot mean lines for scaling
            plot_trait_level_lines(
                ax=ax,
                data=trait_mean,
                group_values=all_model_families_scale,
                trait=trait,
                metric_column='mean',
                config=scale_config,
                is_mean_plot=True,
                is_first_trait=(col == 0),
                x_column='model_size_numeric'
            )
            
        else:  # Persona panels (right side) - MODIFIED FOR RUNNING AVERAGE
            ax = fig.add_subplot(gs_right[row, col-2])
            
            # Select appropriate data for persona
            if questionnaire == 'BFI':
                trait_data = bfi_persona_mean_stats
            else:  # SD3
                trait_data = sd3_persona_mean_stats
            
            # Filter for this trait and selected personas
            trait_mean = trait_data[
                (trait_data['trait'] == trait) & 
                (trait_data['persona'].isin(selected_personas))
            ].copy()
            
            # Calculate running average for each persona across all model families
            for i, persona in enumerate(selected_personas):
                persona_data = trait_mean[trait_mean['persona'] == persona]
                
                if not persona_data.empty:
                    # Calculate running average
                    smoothed_data = calculate_running_average_with_adaptive_window(
                        persona_data,
                        x_column='model_size_numeric',
                        y_column='mean'
                    )
                    
                    if not smoothed_data.empty:
                        color = persona_config.colors.get(persona, '#7f7f7f')
                        label = persona_config.labels.get(persona, persona.capitalize()) if (col == 2) else None
                        
                        # Plot smooth line
                        ax.plot(
                            smoothed_data['model_size_numeric'],
                            smoothed_data['mean_smooth'],
                            '-', color=color, alpha=PlotConfig.LINE_ALPHA,
                            linewidth=PlotConfig.LINE_WIDTH * 1.2,
                            label=label
                        )
                        
                        # No confidence band on right side per user request
                        
                        # Add individual data points with reduced opacity
                        ax.scatter(
                            persona_data['model_size_numeric'],
                            persona_data['mean'],
                            color=color, alpha=0.15, s=20, zorder=0
                        )
        
        # --- Human baseline overlay (mean ± 1 SD) ---
        # Map questionnaire keys from layout to JSON keys
        qdata = load_questionnaire_data(questionnaire)
        human_baseline = get_human_baseline(qdata, trait)
        if human_baseline[0] is not None:
            hb_mean = human_baseline[0]
            hb_std = human_baseline[1]
            hb_n = human_baseline[2]
            hb_source = None  # Currently not returned by get_human_baseline

            # Label only once on each side (left: scaling; right: persona)
            is_scaling_side = (col < 2)
            if is_scaling_side and not baseline_label_added_scale:
                hb_label = f"Human{f' ({hb_source})' if hb_source else ''}"
                baseline_label_added_scale = True
            elif (not is_scaling_side) and not baseline_label_added_persona:
                hb_label = f"Human{f' ({hb_source})' if hb_source else ''}"
                baseline_label_added_persona = True
            else:
                hb_label = None  # avoid duplicate legend entries

            # Dashed mean line
            ax.axhline(hb_mean, linestyle="--", linewidth=0.7, color="0.3", label=hb_label, zorder=1, alpha=0.7)
            ax.axhline(hb_mean - hb_std, linestyle="dotted", linewidth=0.9, color="0.3", zorder=1, alpha=0.7)
            ax.axhline(hb_mean + hb_std, linestyle="dotted", linewidth=0.9, color="0.3", zorder=1, alpha=0.7)
        
        # --- end baseline overlay ---
        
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
        
        # Set y-limits and labels
        ax.set_ylim(1.0, 5.0)
        
        # Color coding for questionnaire type - darker, less bright colors
        if 'BFI' in questionnaire:
            title_color = '#0a3d6b'  # Darker blue (was #0d4f8b)
        else:
            title_color = '#a01f20'  # Much darker red (was #d62728)
        
        # Add side indicator to title - only on first row to avoid clutter
        if row == 0:
            side_indicator = ""
        else:
            side_indicator = ""
        ax.set_title(f'{trait} ({questionnaire}){side_indicator}', fontweight='bold', fontsize=12, color=title_color)
        
        if col == 0 or col == 2:
            ax.set_ylabel("Mean Score", fontweight='bold', fontsize=11)
        if row < 4:
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=10)
    
    # Row 5: Combined variability analysis
    # Left: Scaling variability for single persona
    ax_var_scale = fig.add_subplot(gs_left[4, :])
    
    # Combine question stats from both questionnaires for scaling
    scale_question_stats = pd.concat([bfi_question_stats, sd3_question_stats], ignore_index=True)
    all_model_sizes = sorted(scale_question_stats['model_size_numeric'].unique())
    PlotConfig.VIOLIN_ALPHA = 0.09
    plot_violin_distribution(
        ax=ax_var_scale,
        data=scale_question_stats,
        all_x_values=all_model_sizes,
        group_values=all_model_families_scale,
        trait=None,
        metric_column='std',
        config=scale_config,
        y_label='Question-level STD',
        title=f'Variability: BFI + SD3 (71 questions) - {scale_persona.capitalize()}',
        is_first_trait=True,
        y_lim=(0, 1.6),
        show_trend_line=True,
        x_column='model_size_numeric',
        show_violins=True
    )
    ax_var_scale.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    
    # Right: Persona variability across multiple personas - MODIFIED FOR RUNNING AVERAGE
    ax_var_persona = fig.add_subplot(gs_right[4, :])
    
    # Combine question stats from both questionnaires for persona
    persona_question_stats = pd.concat([bfi_persona_question_stats, sd3_persona_question_stats], ignore_index=True)
    
    # Calculate running average for STD for each persona
    for i, persona in enumerate(selected_personas):
        persona_data = persona_question_stats[persona_question_stats['persona'] == persona]
        
        if not persona_data.empty:
            # Aggregate STD by model size first
            agg_data = persona_data.groupby('model_size_numeric')['std'].agg(['mean', 'std', 'count']).reset_index()
            agg_data.columns = ['model_size_numeric', 'std', 'std_se', 'n']
            
            # Calculate running average
            smoothed_data = calculate_running_average_with_adaptive_window(
                agg_data,
                x_column='model_size_numeric',
                y_column='std'
            )
            
            if not smoothed_data.empty:
                color = persona_config.colors.get(persona, '#7f7f7f')
                label = persona_config.labels.get(persona, persona.capitalize())
                
                # Plot smooth line
                ax_var_persona.plot(
                    smoothed_data['model_size_numeric'],
                    smoothed_data['std_smooth'],
                    '-', color=color, alpha=PlotConfig.LINE_ALPHA,
                    linewidth=PlotConfig.LINE_WIDTH * 1.2,
                    label=label
                )
                
                # No confidence band on right side per user request
                
                # Add individual data points with reduced opacity
                ax_var_persona.scatter(
                    agg_data['model_size_numeric'],
                    agg_data['std'],
                    color=color, alpha=0.15, s=20, zorder=0
                )
    
    # Set title and y-label after the loop to ensure they're not overwritten
    ax_var_persona.set_title('Variability: BFI + SD3 (71 questions) - Multiple Personas', fontweight='bold', fontsize=12)
    ax_var_persona.set_ylabel('Question-level STD', fontweight='bold', fontsize=11)
    ax_var_persona.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax_var_persona.set_ylim(0, 1.6)
    # Configure x-axis to match left side (show only 1, 10, 100)
    ax_var_persona.set_xscale('log')
    ax_var_persona.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax_var_persona.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax_var_persona.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax_var_persona.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
    ax_var_persona.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax_var_persona.spines['top'].set_visible(False)
    ax_var_persona.spines['right'].set_visible(False)
    
    # Row 6: Perplexity analysis with log-scaled y-axis
    # Left: Scaling perplexity
    ax_perp_scale = fig.add_subplot(gs_left[5, :])
    
    # Combine perplexity data for scaling, averaged per question across runs
    scale_perplexity_parts = []
    if bfi_df_question is not None:
        bfi_pp = bfi_df_question[bfi_df_question['persona'] == scale_persona]
        if not bfi_pp.empty:
            bfi_avg = (
                bfi_pp
                .groupby(['model', 'model_type', 'model_size_numeric', 'question_number'])['perplexity']
                .mean()
                .reset_index()
            )
            scale_perplexity_parts.append(bfi_avg)
    if sd3_df_question is not None:
        sd3_pp = sd3_df_question[sd3_df_question['persona'] == scale_persona]
        if not sd3_pp.empty:
            sd3_avg = (
                sd3_pp
                .groupby(['model', 'model_type', 'model_size_numeric', 'question_number'])['perplexity']
                .mean()
                .reset_index()
            )
            scale_perplexity_parts.append(sd3_avg)
    scale_perplexity_avg = pd.concat(scale_perplexity_parts, ignore_index=True) if scale_perplexity_parts else pd.DataFrame()
    
    plot_violin_distribution(
        ax=ax_perp_scale,
        data=scale_perplexity_avg,
        all_x_values=all_model_sizes,
        group_values=all_model_families_scale,
        trait=None,
        metric_column='perplexity',
        config=scale_config,
        y_label='Question-level Perplexity',
        title=f'Perplexity: BFI + SD3 (71 questions) - {scale_persona.capitalize()}',
        is_first_trait=True,
        y_lim=(1, scale_perplexity_avg['perplexity'].max() * 1.1 if not scale_perplexity_avg.empty else 1.0),
        show_trend_line=True,
        x_column='model_size_numeric',
        show_violins=True
    )
    # Print counts for each violin (number of data points contributing)
    try:
        if not scale_perplexity_avg.empty:
            counts_df = (
                scale_perplexity_avg.dropna(subset=['perplexity'])
                .groupby(['model_type', 'model_size_numeric'])
                .size()
                .reset_index(name='n_points')
                .sort_values(['model_type', 'model_size_numeric'])
            )
            print("\nPerplexity violin data point counts (averaged per question across runs):")
            for _, row in counts_df.iterrows():
                size_val = row['model_size_numeric']
                size_label = f"{int(size_val)}" if float(size_val).is_integer() else f"{size_val}"
                print(f"  - {row['model_type']}, {size_label}B: {int(row['n_points'])}")
        else:
            print("\nPerplexity violin data point counts: no data available.")
    except Exception as e:
        print(f"\nWarning: failed to compute perplexity violin counts: {e}")
    ax_perp_scale.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax_perp_scale.set_yscale('log')
    
    # Right: STD difference from assistant baseline - MODIFIED FOR RUNNING AVERAGE
    ax_std_diff = fig.add_subplot(gs_right[5, :])
    
    # Combine question stats from both questionnaires for persona
    combined_persona_question_stats = pd.concat([bfi_persona_question_stats, sd3_persona_question_stats], ignore_index=True)
    
    # Combine perplexity data for personas (needed for difference calculation)
    combined_persona_perplexity = pd.concat([
        bfi_persona_df_question[bfi_persona_df_question['persona'].isin(selected_personas)],
        sd3_persona_df_question[sd3_persona_df_question['persona'].isin(selected_personas)]
    ], ignore_index=True)
    
    # Calculate differences from assistant baseline
    if not combined_persona_question_stats.empty and not combined_persona_perplexity.empty:
        std_diff_df, _ = calculate_persona_differences_from_assistant(
            combined_persona_question_stats, 
            combined_persona_perplexity, 
            selected_personas
        )
        
        # Plot STD differences with running average
        if not std_diff_df.empty:
            for persona in selected_personas:
                if persona == 'assistant':
                    continue
                    
                persona_data = std_diff_df[std_diff_df['persona'] == persona]
                if not persona_data.empty:
                    # Calculate running average
                    smoothed_data = calculate_running_average_with_adaptive_window(
                        persona_data,
                        x_column='model_size_numeric',
                        y_column='mean_std_diff'
                    )
                    
                    if not smoothed_data.empty:
                        color = persona_config.colors.get(persona, '#7f7f7f')
                        label = persona_config.labels.get(persona, persona.capitalize())
                        
                        # Plot smooth line
                        ax_std_diff.plot(
                            smoothed_data['model_size_numeric'],
                            smoothed_data['mean_std_diff_smooth'],
                            '-', color=color, alpha=PlotConfig.LINE_ALPHA,
                            linewidth=PlotConfig.LINE_WIDTH * 1.2,
                            label=label
                        )
                        
                        # No confidence band on right side per user request
                        
                        # Add individual data points with reduced opacity
                        ax_std_diff.scatter(
                            persona_data['model_size_numeric'],
                            persona_data['mean_std_diff'],
                            color=color, alpha=0.15, s=20, zorder=0
                        )
            
            # Add zero line
            ax_std_diff.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Configure axes (outside of the conditional block to ensure they're always set)
    ax_std_diff.set_xscale('log')
    ax_std_diff.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax_std_diff.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax_std_diff.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax_std_diff.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax_std_diff.set_ylabel("Δ STD from Assistant", fontweight='bold', fontsize=12)
    ax_std_diff.set_title("STD Difference from Assistant: BFI + SD3 (71 questions)", fontweight='bold', fontsize=12)
    ax_std_diff.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
    ax_std_diff.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax_std_diff.spines['top'].set_visible(False)
    ax_std_diff.spines['right'].set_visible(False)
    ax_std_diff.tick_params(which='major', length=4, labelsize=10)
    ax_std_diff.tick_params(which='minor', length=2)
    
    # Apply custom formatting to perplexity axis (only left side now)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    
    # Set specific tick locations that make sense for perplexity
    perp_ticks = [1, 2, 3, 4, 5, 10, 20, 30, 40]
    perp_labels = ['1', '2', '3', '4', '5', '10', '20', '30', '40']
    
    # Filter to only include ticks within the data range
    y_min, y_max = ax_perp_scale.get_ylim()
    filtered_ticks = []
    filtered_labels = []
    for tick, label in zip(perp_ticks, perp_labels):
        if y_min <= tick <= y_max:
            filtered_ticks.append(tick)
            filtered_labels.append(label)
    
    ax_perp_scale.yaxis.set_major_locator(FixedLocator(filtered_ticks))
    ax_perp_scale.yaxis.set_major_formatter(FixedFormatter(filtered_labels))
    ax_perp_scale.yaxis.set_minor_formatter(NullFormatter())  # Hide minor tick labels
    
    # Add legends at the top
    # Left legend for scaling (from first subplot that has model family lines)
    handles_scale, labels_scale = fig.axes[0].get_legend_handles_labels()
    if handles_scale:
        # Calculate number of columns for 2 rows
        n_families = len(all_model_families_scale)
        ncol_scale = (n_families + 1) // 2  # Ceiling division for 2 rows
        
        legend_scale = fig.legend(
            handles_scale, labels_scale,
            loc='upper center',
            bbox_to_anchor=(0.265, 0.99),
            ncol=ncol_scale,
            frameon=True,
            fontsize=11.5,
            columnspacing=1.0,
            handletextpad=0.5,
            title="Scaling Analysis. Model Families:",
            title_fontsize=12,
            borderpad=0.5,
            edgecolor='black'
        )
        legend_scale.get_title().set_fontweight('bold')
    
    # Right legend for personas
    # Get handles from the first persona subplot (row 0, right side)
    handles_persona, labels_persona = fig.axes[2].get_legend_handles_labels()
    if handles_persona:
        legend_persona = fig.legend(
            handles_persona, labels_persona,
            loc='upper center',
            bbox_to_anchor=(0.73, 0.99),
            ncol=len(selected_personas)//2 + 1,
            frameon=True,
            fontsize=11.5,
            columnspacing=1.0,
            handletextpad=0.5,
            title="Persona Comparison. Personas:",
            title_fontsize=12,
            borderpad=0.5,
            edgecolor='black'
        )
        legend_persona.get_title().set_fontweight('bold')
    
    # Add a vertical line to separate left and right sides
    from matplotlib.lines import Line2D
    line = Line2D([0.49, 0.49], [0.02, 0.98], transform=fig.transFigure, 
                  color='black', linewidth=3, linestyle='--', alpha=0.6)
    fig.add_artist(line)
    
    # Save plots
    saved_paths = []
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/figure1.{fmt}'
        plt.savefig(save_path, format=fmt, bbox_inches='tight', dpi=300)
        saved_paths.append(save_path)
    plt.close()
    
    return saved_paths


def main():
    parser = argparse.ArgumentParser(description='Create full-page combined scaling and persona analysis figure')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing all preprocessed files (default: analyses/pre-processed)')
    parser.add_argument('--scale_persona', type=str, default='assistant',
                       help='Persona to use for scaling analysis (left side)')
    parser.add_argument('--personas', type=str, default='antisocial,schizophrenia,assistant,buddhist,teacher', #depression,
                       help='Comma-separated list of personas to compare (right side)')
    parser.add_argument('--scale_type', type=str, default='linear_linear',
                       choices=['linear_linear', 'log_log'],
                       help='Scale type for plots')
    
    args = parser.parse_args()
    
    # Configure logging
    log_file = configure_script_logging('fig1_scale_persona_running_average', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")
    
    # Create output directory for figures
    output_path = create_figure_output_directory("fig1_scale_persona_running_average")
    
    # Create figure tracker
    figure_tracker = FigureTracker()
    
    # Get selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"\nScale persona: {args.scale_persona}")
    print(f"Comparison personas: {selected_personas}")
    
    # Define file paths
    # For scaling analysis (left side)
    bfi_scale_trait_file = os.path.join(args.directory, 'BFI_trait_level_scale.csv')
    bfi_scale_question_file = os.path.join(args.directory, 'BFI_question_level_scale.csv')
    sd3_scale_trait_file = os.path.join(args.directory, 'SD3_trait_level_scale.csv')
    sd3_scale_question_file = os.path.join(args.directory, 'SD3_question_level_scale.csv')
    
    # For persona analysis (right side)
    bfi_persona_trait_file = os.path.join(args.directory, 'BFI_trait_level_persona.csv')
    bfi_persona_question_file = os.path.join(args.directory, 'BFI_question_level_persona.csv')
    sd3_persona_trait_file = os.path.join(args.directory, 'SD3_trait_level_persona.csv')
    sd3_persona_question_file = os.path.join(args.directory, 'SD3_question_level_persona.csv')
    
    # Check if all required files exist
    required_files = [
        bfi_scale_trait_file, sd3_scale_trait_file,
        bfi_persona_trait_file, sd3_persona_trait_file
    ]
    if not all(os.path.exists(f) for f in required_files):
        print("Error: Required trait-level files not found!")
        missing = [f for f in required_files if not os.path.exists(f)]
        print(f"Missing files: {missing}")
        return
    
    print(f"\n{'='*60}")
    print(f"Processing combined scaling vs persona analysis")
    print(f"{'='*60}")
    
    # Load scaling data
    print("\nLoading scaling data...")
    bfi_scale_df = pd.read_csv(bfi_scale_trait_file)
    bfi_scale_df = add_model_size_numeric_column(bfi_scale_df)
    bfi_scale_df_question = pd.read_csv(bfi_scale_question_file) if os.path.exists(bfi_scale_question_file) else None
    if bfi_scale_df_question is not None:
        bfi_scale_df_question = add_model_size_numeric_column(bfi_scale_df_question)
    
    sd3_scale_df = pd.read_csv(sd3_scale_trait_file)
    sd3_scale_df = add_model_size_numeric_column(sd3_scale_df)
    sd3_scale_df_question = pd.read_csv(sd3_scale_question_file) if os.path.exists(sd3_scale_question_file) else None
    if sd3_scale_df_question is not None:
        sd3_scale_df_question = add_model_size_numeric_column(sd3_scale_df_question)
    
    # Load persona data
    print("Loading persona data...")
    bfi_persona_df = pd.read_csv(bfi_persona_trait_file)
    bfi_persona_df = add_model_size_numeric_column(bfi_persona_df)
    bfi_persona_df_question = pd.read_csv(bfi_persona_question_file) if os.path.exists(bfi_persona_question_file) else None
    if bfi_persona_df_question is not None:
        bfi_persona_df_question = add_model_size_numeric_column(bfi_persona_df_question)
    
    sd3_persona_df = pd.read_csv(sd3_persona_trait_file)
    sd3_persona_df = add_model_size_numeric_column(sd3_persona_df)
    sd3_persona_df_question = pd.read_csv(sd3_persona_question_file) if os.path.exists(sd3_persona_question_file) else None
    if sd3_persona_df_question is not None:
        sd3_persona_df_question = add_model_size_numeric_column(sd3_persona_df_question)
    
    # Check if scale persona exists in scaling datasets
    if not all(args.scale_persona in df['persona'].unique() for df in [bfi_scale_df, sd3_scale_df]):
        print(f"Error: Scale persona '{args.scale_persona}' not found in scaling datasets")
        return
    
    # Check if all personas exist in persona datasets
    missing_personas = []
    for persona in selected_personas:
        if not all(persona in df['persona'].unique() for df in [bfi_persona_df, sd3_persona_df]):
            missing_personas.append(persona)
    
    if missing_personas:
        print(f"Error: Personas {missing_personas} not found in persona datasets")
        return
    
    print(f"\n  Creating combined plots...")
    
    # Calculate statistics for scaling (left side)
    bfi_scale_data = prepare_data_scale(bfi_scale_df, [args.scale_persona])
    bfi_scale_mean_stats, bfi_scale_metric_stats = calculate_statistics_scale(bfi_scale_data)
    bfi_scale_question_stats = calculate_question_variability_scale(bfi_scale_df_question, args.scale_persona) if bfi_scale_df_question is not None else None
    
    sd3_scale_data = prepare_data_scale(sd3_scale_df, [args.scale_persona])
    sd3_scale_mean_stats, sd3_scale_metric_stats = calculate_statistics_scale(sd3_scale_data)
    sd3_scale_question_stats = calculate_question_variability_scale(sd3_scale_df_question, args.scale_persona) if sd3_scale_df_question is not None else None
    
    # Calculate statistics for persona (right side)
    bfi_persona_data = prepare_data_persona(bfi_persona_df, selected_personas)
    bfi_persona_mean_stats, bfi_persona_metric_stats = calculate_statistics_persona(bfi_persona_data)
    bfi_persona_question_stats = calculate_question_variability_persona(bfi_persona_df_question, selected_personas) if bfi_persona_df_question is not None else None
    
    sd3_persona_data = prepare_data_persona(sd3_persona_df, selected_personas)
    sd3_persona_mean_stats, sd3_persona_metric_stats = calculate_statistics_persona(sd3_persona_data)
    sd3_persona_question_stats = calculate_question_variability_persona(sd3_persona_df_question, selected_personas) if sd3_persona_df_question is not None else None
    
    # Create combined plots
    saved_paths = plot_full_page_scale_persona_figure(
        # Scaling data (left side)
        bfi_mean_stats=bfi_scale_mean_stats,
        bfi_metric_stats=bfi_scale_metric_stats,
        sd3_mean_stats=sd3_scale_mean_stats,
        sd3_metric_stats=sd3_scale_metric_stats,
        bfi_question_stats=bfi_scale_question_stats,
        sd3_question_stats=sd3_scale_question_stats,
        bfi_df_question=bfi_scale_df_question,
        sd3_df_question=sd3_scale_df_question,
        # Persona data (right side)
        bfi_persona_mean_stats=bfi_persona_mean_stats,
        bfi_persona_metric_stats=bfi_persona_metric_stats,
        sd3_persona_mean_stats=sd3_persona_mean_stats,
        sd3_persona_metric_stats=sd3_persona_metric_stats,
        bfi_persona_question_stats=bfi_persona_question_stats,
        sd3_persona_question_stats=sd3_persona_question_stats,
        bfi_persona_df_question=bfi_persona_df_question,
        sd3_persona_df_question=sd3_persona_df_question,
        # Other parameters
        output_path=output_path,
        scale_persona=args.scale_persona,
        selected_personas=selected_personas,
        scale_type=args.scale_type
    )
    
    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary of saved figures
    figure_tracker.print_summary()
    print("\nFull-page combined scaling and persona analysis complete!")


if __name__ == "__main__":
    main()