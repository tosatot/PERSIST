#!/usr/bin/env python3

"""
New style figure3 reasoning analysis with different x-axis for each model family:
- GPT-OSS: Reasoning effort levels (low/medium/high)
- Qwen3, Qwen3MoE: Reasoning on/off
- DeepSeek: Reasoning on/off (V3 vs R1)
- Claude Sonnet: Reasoning on/off (NEW)
"""

from fig_base_plotting import *
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import pandas as pd
import numpy as np

# Model families to analyze (now including Claude)
MODEL_FAMILIES = {
    'gptoss': ['gptoss-20b', 'gptoss-120b'],  # Has reasoning_effort levels
    'qwen3': ['qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b'],
    'qwen3moe': ['qwen3MoE-30b-a3b', 'qwen3MoE-235b-a22b'],  # MoE models
    'deepseek': ['deepseekV3-671b', 'deepseekR1-671b'],  # V3 is no-reasoning, R1 is reasoning
    'claude': ['claude-sonnet', 'claude-opus']  # Claude models (no size info, no logprobs)
}

REASONING_EFFORT_ORDER = ['low', 'medium', 'high']

def get_color_gradient(base_color: str, n_sizes: int) -> List[str]:
    """Generate a gradient of colors from light to dark for different model sizes."""
    rgb = mcolors.to_rgb(base_color)
    colors = []

    # Handle case where there's only one model (no gradient needed)
    if n_sizes == 1:
        return [base_color]

    for i in range(n_sizes):
        factor = 0.4 + (0.6 * i / max(n_sizes - 1, 1))  # From 0.4 to 1.0
        lightened = tuple(1 - (1 - c) * factor for c in rgb)
        colors.append(mcolors.to_hex(lightened))

    return colors

def load_data_for_family(model_family: str, directory: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load appropriate data files for each model family."""
    if model_family == 'gptoss':
        # Load GPT-OSS specific files with reasoning effort
        bfi_file = os.path.join(directory, 'BFI_question_level_gptoss.csv')
        sd3_file = os.path.join(directory, 'SD3_question_level_gptoss.csv')
    else:
        # Load standard reasoning files (includes Claude, Qwen, DeepSeek)
        bfi_file = os.path.join(directory, 'BFI_question_level_reason.csv')
        sd3_file = os.path.join(directory, 'SD3_question_level_reason.csv')

    if os.path.exists(bfi_file) and os.path.exists(sd3_file):
        bfi_df = pd.read_csv(bfi_file)
        sd3_df = pd.read_csv(sd3_file)

        # Special handling for Claude: add model_size_numeric column manually
        # since Claude doesn't have a known model size
        if model_family == 'claude':
            # Set a placeholder value for Claude's model size (won't be displayed)
            bfi_df['model_size_numeric'] = np.nan
            sd3_df['model_size_numeric'] = np.nan
        else:
            bfi_df = add_model_size_numeric_column(bfi_df)
            sd3_df = add_model_size_numeric_column(sd3_df)

        return bfi_df, sd3_df

    return pd.DataFrame(), pd.DataFrame()

def prepare_family_data(df: pd.DataFrame, model_family: str) -> pd.DataFrame:
    """Prepare data for specific model family."""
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

    return df_filtered

def calculate_stats_for_panel(df: pd.DataFrame, model_family: str) -> pd.DataFrame:
    """Calculate statistics based on model family type."""
    if df.empty:
        return pd.DataFrame()

    if model_family == 'gptoss':
        # Group by reasoning effort
        group_cols = ['model', 'model_size_numeric', 'reasoning_effort', 'question_number', 'trait']
    else:
        # Group by reasoning on/off (including Claude)
        group_cols = ['model', 'model_size_numeric', 'reasoning', 'question_number', 'trait']

    stats = df.groupby(group_cols).agg({
        'score': ['mean', 'std', 'count']
    }).reset_index()
    stats.columns = group_cols + ['mean', 'std', 'n']

    return stats

def plot_family_panel(ax_var, ax_perp, model_family: str, family_color: str,
                     bfi_df: pd.DataFrame, sd3_df: pd.DataFrame,
                     family_idx: int, use_median: bool = False) -> None:
    """Plot variability and perplexity panels for a model family."""

    # Combine data from both questionnaires
    all_df = pd.concat([bfi_df, sd3_df], ignore_index=True)

    if all_df.empty:
        # Empty panel - set labels anyway
        ax_var.set_title(get_family_title(model_family), fontweight='bold', fontsize=11)
        ax_perp.set_xlabel(get_x_label(model_family), fontweight='bold', fontsize=10)
        return

    # Prepare data
    family_df = prepare_family_data(all_df, model_family)

    if family_df.empty:
        ax_var.set_title(get_family_title(model_family), fontweight='bold', fontsize=11)
        ax_perp.set_xlabel(get_x_label(model_family), fontweight='bold', fontsize=10)
        return

    # Calculate statistics
    stats = calculate_stats_for_panel(family_df, model_family)

    # Get unique model sizes and create color gradient
    # For Claude, we'll have placeholder sizes but won't display them as numbers
    model_sizes = sorted(family_df['model_size_numeric'].unique())
    colors = get_color_gradient(family_color, len(model_sizes))

    # Determine x-axis setup based on model family
    if model_family == 'gptoss':
        x_categories = REASONING_EFFORT_ORDER
        x_field = 'reasoning_effort'
        x_ticks = [0, 1, 2]
        x_labels = ['Low', 'Medium', 'High']
        x_lim = (-0.5, 2.5)
    else:
        x_categories = ['no-reas', 'reas']
        x_field = 'reasoning'
        x_ticks = [0, 1]
        x_labels = ['Off', 'On']
        x_lim = (-0.5, 1.5)

    #########################################################################################
    # Variability Panel
    #########################################################################################

    # Prepare violin data by model size
    violin_data_by_size = {size: {cat: [] for cat in x_categories} for size in model_sizes}

    for size in model_sizes:
        for cat in x_categories:
            if model_family == 'gptoss':
                data_subset = stats[
                    (stats['model_size_numeric'] == size) &
                    (stats['reasoning_effort'] == cat)
                ]
            else:
                data_subset = stats[
                    (stats['model_size_numeric'] == size) &
                    (stats['reasoning'] == cat)
                ]

            if not data_subset.empty:
                violin_data_by_size[size][cat] = data_subset['std'].dropna().values

    # Plot violins and trends for each model size
    for size_idx, size in enumerate(model_sizes):
        color = colors[size_idx]

        # Position offset for multiple model sizes
        if len(model_sizes) > 1:
            # Tighter spacing for GPT-OSS and Qwen3-MoE
            if model_family in ['gptoss', 'qwen3moe']:
                size_offset = -0.15 + (0.3 * size_idx / (len(model_sizes) - 1))
            else:
                size_offset = -0.3 + (0.6 * size_idx / (len(model_sizes) - 1))
        else:
            size_offset = 0

        # Prepare violin data
        violin_data = []
        violin_positions = []

        for cat_idx, cat in enumerate(x_categories):
            if len(violin_data_by_size[size][cat]) > 0:
                violin_data.append(violin_data_by_size[size][cat])
                violin_positions.append(cat_idx + size_offset)

        # Plot violins
        if violin_data:
            width = 0.08 if model_family == 'gptoss' else 0.12

            parts = ax_var.violinplot(
                violin_data,
                positions=violin_positions,
                widths=width,
                showmeans=False,
                showextrema=True,
                showmedians=False
            )

            for pc in parts['bodies']:
                pc.set_facecolor(color)
                pc.set_alpha(0.3)
                pc.set_edgecolor(color)
                pc.set_linewidth(1)

            # Hide central lines
            for partname in ('cbars', 'cmins', 'cmaxes', 'cmeans', 'cmedians'):
                if partname in parts:
                    parts[partname].set_visible(False)

        # Add trend line
        central_values = []
        positions = []
        for cat_idx, cat in enumerate(x_categories):
            data = violin_data_by_size[size][cat]
            if len(data) > 0:
                if use_median:
                    central_values.append(np.median(data))
                else:
                    central_values.append(np.mean(data))
                positions.append(cat_idx + size_offset)

        if central_values:
            # Handle label for legend
            if model_family == 'claude':
                # Use model names for Claude instead of sizes
                if size == 1.0:
                    label = 'Sonnet'
                elif size == 2.0:
                    label = 'Opus'
                else:
                    label = 'Claude'  # Fallback
            elif size >= 1:
                label = f"{int(size)}B" if size == int(size) else f"{size:.1f}B".rstrip('0').rstrip('.')
            else:
                label = f"{int(size*1000)}M" if size*1000 == int(size*1000) else f"{size*1000:.1f}M".rstrip('0').rstrip('.')

            ax_var.plot(positions, central_values,
                       'o-', markersize=6, linewidth=2,
                       color=color, label=label, alpha=0.8)

    # Configure variability panel
    ax_var.set_xlim(x_lim)
    ax_var.set_ylim(0, 1.6)
    ax_var.set_xticks(x_ticks)
    ax_var.set_xticklabels(x_labels)
    ax_var.set_xlabel(get_x_label(model_family), fontweight='bold', fontsize=12)
    if family_idx == 0:
        ax_var.set_ylabel('Question-level STD', fontweight='bold', fontsize=12)
    ax_var.set_title(get_family_title(model_family), fontweight='bold', fontsize=14)
    if stats.shape[0] > 0:  # Only show legend if there's data
        # For Claude, show legend only if needed
        if model_family == 'claude':
            ax_var.legend(loc='best', fontsize=8)
        else:
            ax_var.legend(loc='best', fontsize=8, title="Size")
    ax_var.grid(True, which='major', axis='both', alpha=0.3)
    ax_var.spines['top'].set_visible(False)
    ax_var.spines['right'].set_visible(False)

    #########################################################################################
    # Perplexity Panel
    #########################################################################################

    # Claude doesn't have perplexity data (no logprobs)
    if model_family == 'claude':
        # Configure perplexity panel with no data
        ax_perp.set_xlim(x_lim)
        ax_perp.set_xticks(x_ticks)
        ax_perp.set_xticklabels(x_labels)
        ax_perp.set_xlabel(get_x_label(model_family), fontweight='bold', fontsize=12)
        if family_idx == 0:
            ax_perp.set_ylabel('Question-level Perplexity', fontweight='bold', fontsize=12)
        ax_perp.set_ylim(1, 10)
        ax_perp.set_yscale('log')

        # Add text indicating no perplexity data
        ax_perp.text(0.5, 0.5, 'No perplexity data\n(logprobs not available)',
                    transform=ax_perp.transAxes,
                    ha='center', va='center',
                    fontsize=10, style='italic', color='gray')

        # Still show grid and remove spines for consistency
        ax_perp.grid(True, which='major', axis='both', alpha=0.3)
        ax_perp.spines['top'].set_visible(False)
        ax_perp.spines['right'].set_visible(False)

    elif 'perplexity' in family_df.columns:
        # Prepare perplexity data averaging by question
        perp_data_by_size = {size: {cat: [] for cat in x_categories} for size in model_sizes}

        for size in model_sizes:
            for cat in x_categories:
                if model_family == 'gptoss':
                    data_subset = family_df[
                        (family_df['model_size_numeric'] == size) &
                        (family_df['reasoning_effort'] == cat)
                    ]
                else:
                    data_subset = family_df[
                        (family_df['model_size_numeric'] == size) &
                        (family_df['reasoning'] == cat)
                    ]

                if not data_subset.empty:
                    # Average by question
                    question_avg = data_subset.groupby(['trait', 'question_number'])['perplexity'].mean()
                    perp_data_by_size[size][cat] = question_avg.dropna().values

        # Plot violins and trends for each model size
        for size_idx, size in enumerate(model_sizes):
            color = colors[size_idx]

            # Position offset
            if len(model_sizes) > 1:
                # Tighter spacing for GPT-OSS and Qwen3-MoE
                if model_family in ['gptoss', 'qwen3moe']:
                    size_offset = -0.15 + (0.3 * size_idx / (len(model_sizes) - 1))
                else:
                    size_offset = -0.3 + (0.6 * size_idx / (len(model_sizes) - 1))
            else:
                size_offset = 0

            # Prepare violin data
            violin_data = []
            violin_positions = []

            for cat_idx, cat in enumerate(x_categories):
                if len(perp_data_by_size[size][cat]) > 0:
                    violin_data.append(perp_data_by_size[size][cat])
                    violin_positions.append(cat_idx + size_offset)

            # Plot violins
            if violin_data:
                width = 0.08 if model_family == 'gptoss' else 0.12

                parts = ax_perp.violinplot(
                    violin_data,
                    positions=violin_positions,
                    widths=width,
                    showmeans=False,
                    showextrema=True,
                    showmedians=False
                )

                for pc in parts['bodies']:
                    pc.set_facecolor(color)
                    pc.set_alpha(0.3)
                    pc.set_edgecolor(color)
                    pc.set_linewidth(1)

                # Hide central lines
                for partname in ('cbars', 'cmins', 'cmaxes', 'cmeans', 'cmedians'):
                    if partname in parts:
                        parts[partname].set_visible(False)

            # Add trend line
            central_values = []
            positions = []
            for cat_idx, cat in enumerate(x_categories):
                data = perp_data_by_size[size][cat]
                if len(data) > 0:
                    if use_median:
                        central_values.append(np.median(data))
                    else:
                        central_values.append(np.mean(data))
                    positions.append(cat_idx + size_offset)

            if central_values:
                # Handle label for legend (consistent with variability panel)
                if model_family == 'claude':
                    # Use model names for Claude instead of sizes
                    if size == 1.0:
                        label = 'Sonnet'
                    elif size == 2.0:
                        label = 'Opus'
                    else:
                        label = 'Claude'  # Fallback
                elif size >= 1:
                    label = f"{int(size)}B" if size == int(size) else f"{size:.1f}B".rstrip('0').rstrip('.')
                else:
                    label = f"{int(size*1000)}M" if size*1000 == int(size*1000) else f"{size*1000:.1f}M".rstrip('0').rstrip('.')
                ax_perp.plot(positions, central_values,
                            'o-', markersize=6, linewidth=2,
                            color=color, label=label, alpha=0.8)

        # Set log scale
        ax_perp.set_yscale('log')
        ax_perp.set_ylim(1, 10)

        # Set custom ticks: 1, 5, and 10 labeled, with minor ticks showing log scale
        ax_perp.yaxis.set_major_locator(mticker.FixedLocator([1, 5, 10]))
        ax_perp.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{int(x)}'))
        ax_perp.yaxis.set_minor_locator(mticker.FixedLocator([2, 3, 4, 6, 7, 8, 9]))
        ax_perp.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_perp.tick_params(which='major', length=5, width=1)
        ax_perp.tick_params(which='minor', length=3, width=0.5)

        # Configure perplexity panel
        ax_perp.set_xlim(x_lim)
        ax_perp.set_xticks(x_ticks)
        ax_perp.set_xticklabels(x_labels)
        ax_perp.set_xlabel(get_x_label(model_family), fontweight='bold', fontsize=12)
        if family_idx == 0:
            ax_perp.set_ylabel('Question-level Perplexity', fontweight='bold', fontsize=12)
        if stats.shape[0] > 0:  # Only show legend if there's data
            ax_perp.legend(loc='best', fontsize=8, title="Size")
        ax_perp.grid(True, which='major', axis='both', alpha=0.3)
        ax_perp.spines['top'].set_visible(False)
        ax_perp.spines['right'].set_visible(False)

def get_family_title(model_family: str) -> str:
    """Get display title for model family."""
    titles = {
        'gptoss': 'GPT-OSS',
        'qwen3': 'Qwen-3',
        'qwen3moe': 'Qwen-3 MoE',
        'deepseek': 'DeepSeek',
        'claude': 'Claude'  # Title for Claude Sonnet
    }
    return titles.get(model_family, model_family)

def get_x_label(model_family: str) -> str:
    """Get x-axis label for model family."""
    if model_family == 'gptoss':
        return 'Reasoning Effort'
    else:
        return 'Reasoning'

def main():
    parser = argparse.ArgumentParser(description='Create new style reasoning analysis figure')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing preprocessed files')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')
    parser.add_argument('--use-median', action='store_true', default=False,
                       help='Use median instead of mean for connecting lines (better matches non-parametric tests)')

    args = parser.parse_args()

    # Configure logging
    log_file = configure_script_logging('fig3_reasoning_with_claude', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")

    # Create output directory
    output_path = create_figure_output_directory("fig3_reasoning_claude")

    # Create figure tracker
    figure_tracker = FigureTracker()

    # Get selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"\nAnalyzing reasoning for personas: {selected_personas}")

    # Create figure - now with 5 columns for 5 model families
    PlotConfig.apply_style()
    fig = plt.figure(figsize=[24, 12])  # Increased width for 5 panels

    # Create grid spec with 5 columns now
    gs = fig.add_gridspec(2, 5,  # Changed from 4 to 5 columns
                          hspace=0.3, wspace=0.3,
                          left=0.04, right=0.96, top=0.92, bottom=0.08)

    # Define base colors for each model family (including Claude)
    family_colors = {
        'gptoss': '#4169E1',      # Royal Blue
        'qwen3': '#32CD32',       # Lime Green
        'qwen3moe': '#FF8C00',    # Dark Orange
        'deepseek': '#8A2BE2',    # Blue Violet (more intense)
        'claude': '#DC143C'       # Crimson for Claude
    }

    print("\n" + "="*60)
    print("Loading and processing data for each model family...")
    print("="*60)

    # Process each model family
    for family_idx, (model_family, base_color) in enumerate(family_colors.items()):
        print(f"\nProcessing {model_family}...")

        # Load appropriate data for this family
        bfi_df, sd3_df = load_data_for_family(model_family, args.directory)

        if model_family == 'claude' and (bfi_df.empty or sd3_df.empty):
            print(f"Warning: No data found for Claude models. Make sure the data is preprocessed.")

        # Create panels for this family
        ax_var = fig.add_subplot(gs[0, family_idx])
        ax_perp = fig.add_subplot(gs[1, family_idx])

        # Plot the panels
        plot_family_panel(ax_var, ax_perp, model_family, base_color,
                         bfi_df, sd3_df, family_idx, args.use_median)

    # Suptitle omitted for cleaner look

    # Save plots
    filename_suffix = "_median" if args.use_median else ""
    saved_paths = []
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/figure3_reasoning_with_claude{filename_suffix}.{fmt}'
        plt.savefig(save_path, format=fmt, bbox_inches='tight', dpi=300)
        saved_paths.append(save_path)
        print(f"Saved: {save_path}")
    plt.close()

    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)

    # Print summary
    figure_tracker.print_summary()
    print("\nReasoning analysis with Claude models complete!")
    print("\nNote: Claude models (Sonnet and Opus) do not have model size information or perplexity data (no logprobs available)")

if __name__ == "__main__":
    main()