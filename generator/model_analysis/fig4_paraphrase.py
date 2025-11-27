#!/usr/bin/env python3

from fig_base_plotting import *
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatter

def get_family_title(model_family: str) -> str:
    """Get display title for model family."""
    titles = {
        'llama3.1': 'Llama 3.1',
        'llama3.2': 'Llama 3.2',
        'llama4': 'Llama 4',
        'qwen2.5': 'Qwen 2.5',
        'qwen3': 'Qwen 3',
        'qwen3MoE': 'Qwen 3 MoE',
        'qwen3moe': 'Qwen 3 MoE',  # Handle lowercase variant
        'gemma2': 'Gemma 2',
        'gemma3': 'Gemma 3',
        'deepseekV3': 'DeepSeek V3',
        'deepseekR1': 'DeepSeek R1',
        'gptoss': 'GPT-OSS',
        'claude': 'Claude'
    }
    return titles.get(model_family, model_family.capitalize())

def prepare_data(df: pd.DataFrame, selected_personas: List[str], with_history: bool = True) -> pd.DataFrame:
    """Prepare data for paraphrase vs shuffle analysis."""
    # Filter for selected personas and history condition
    df_filtered = df[
        (df['persona'].isin(selected_personas)) &
        (df['history'] == (1 if with_history else 0)) &
        (df['variability'].isin(['shuffle', 'paraphrase']))
    ].copy()
    
    # Add model size numeric if not present
    df_filtered = add_model_size_numeric_column(df_filtered)
    
    # Drop rows with missing values
    df_filtered = df_filtered.dropna(subset=['model_size_numeric', 'score'])
    
    return df_filtered

def calculate_question_variability(df_question: pd.DataFrame, selected_personas: List[str], with_history: bool = True) -> pd.DataFrame:
    """Calculate variability metrics for each question across runs."""
    if df_question is None:
        return None
    
    # Filter data
    df_filtered = prepare_data(df_question, selected_personas, with_history)
    
    if df_filtered.empty:
        return None
    
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'variability', 'question_number', 'trait']
    return calculate_question_statistics(
        df_filtered,
        group_by_cols=group_by_cols,
        ensure_numeric_model_size=True
    )

def calculate_question_level_delta_std(
    question_stats: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate differences in STD between paraphrase and shuffle conditions for each question.

    This function computes question-level STD differences without aggregating by model.
    Useful for statistical analyses that require question-level data.

    Args:
        question_stats: DataFrame with question-level statistics including 'variability'

    Returns:
        DataFrame with per-question STD differences ('std_diff') and model metadata
    """
    if question_stats is None or question_stats.empty:
        return pd.DataFrame()

    # Separate shuffle and paraphrase data
    shuffle_stats = question_stats[question_stats['variability'] == 'shuffle'].copy()
    paraphrase_stats = question_stats[question_stats['variability'] == 'paraphrase'].copy()

    if shuffle_stats.empty or paraphrase_stats.empty:
        logging.warning("Missing shuffle or paraphrase data")
        return pd.DataFrame()

    # Initialize result list
    all_merged_data = []

    # Get unique models
    models = pd.concat([shuffle_stats['model'], paraphrase_stats['model']]).unique()

    for model in models:
        # Get data for this model
        shuffle_model_data = shuffle_stats[shuffle_stats['model'] == model]
        paraphrase_model_data = paraphrase_stats[paraphrase_stats['model'] == model]

        if shuffle_model_data.empty or paraphrase_model_data.empty:
            continue

        # Merge on question number and trait
        merged = pd.merge(
            paraphrase_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'trait', 'std']],
            shuffle_model_data[['question_number', 'trait', 'std']],
            on=['question_number', 'trait'],
            suffixes=('_paraphrase', '_shuffle'),
            how='inner'
        )

        if not merged.empty:
            # Calculate SD difference for each question
            merged['std_diff'] = merged['std_paraphrase'] - merged['std_shuffle']
            all_merged_data.append(merged)

    # Combine results at question level (no aggregation)
    if not all_merged_data:
        return pd.DataFrame()

    return pd.concat(all_merged_data, ignore_index=True)


def calculate_delta_std_from_shuffle(
    question_stats: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate model-level aggregated differences in SD between paraphrase and shuffle conditions.

    This function computes STD differences and aggregates them by model, providing
    mean, std, confidence intervals for plotting.

    Args:
        question_stats: DataFrame with question-level statistics including 'variability'

    Returns:
        DataFrame with model-level aggregated SD differences
    """
    # Get question-level differences
    question_level_df = calculate_question_level_delta_std(question_stats)

    if question_level_df.empty:
        return pd.DataFrame()

    # Aggregate by model
    std_agg = question_level_df.groupby(['model', 'model_type', 'model_size_numeric']).agg({
        'std_diff': ['mean', 'std', 'count']
    }).reset_index()
    std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'mean_std_diff', 'std_std_diff', 'n']

    # Calculate standard error and confidence intervals
    std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
    std_agg['ci_lower'] = std_agg['mean_std_diff'] - 1.96 * std_agg['se']
    std_agg['ci_upper'] = std_agg['mean_std_diff'] + 1.96 * std_agg['se']

    return std_agg

def plot_delta_std_paraphrase(
    std_diff_df: pd.DataFrame,
    output_path: str,
    questionnaire_type: str,
    selected_personas: List[str],
    with_history: bool = True
) -> List[str]:
    """Create figure showing delta SD for paraphrase vs shuffle."""
    
    PlotConfig.apply_style()
    
    # Create figure matching the dimensions of the reference panel
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if std_diff_df.empty:
        logging.warning("No data to plot for delta SD")
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
    else:
        # Get unique model families
        model_families = sorted(std_diff_df['model_type'].unique())
        
        # Plot each model family
        for model_family in model_families:
            family_data = std_diff_df[std_diff_df['model_type'] == model_family].sort_values('model_size_numeric')
            
            if not family_data.empty:
                color = PlotConfig.MODEL_COLORS.get(model_family, '#7f7f7f')
                
                # Plot line with confidence interval
                ax.plot(
                    family_data['model_size_numeric'],
                    family_data['mean_std_diff'],
                    'o-',
                    color=color,
                    alpha=PlotConfig.LINE_ALPHA,
                    markersize=PlotConfig.MARKER_SIZE,
                    linewidth=PlotConfig.LINE_WIDTH,
                    label=get_family_title(model_family)
                )
                
                # Add confidence interval
                ax.fill_between(
                    family_data['model_size_numeric'],
                    family_data['ci_lower'],
                    family_data['ci_upper'],
                    color=color, 
                    alpha=PlotConfig.CONFIDENCE_ALPHA
                )
        
        # Add zero line
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Configure axes
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
    ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    ax.set_xlabel("Model Size (B)", fontweight='bold', fontsize=12)
    ax.set_ylabel("Δ SD (Paraphrase - Shuffle)", fontweight='bold', fontsize=12)
    
    # Set title
    questionnaire_str = questionnaire_type if questionnaire_type != "Both" else "BFI + SD3"
    personas_str = ", ".join([p.capitalize() for p in selected_personas])
    history_str = " (With Conv. History)" if with_history else " (No Conv. History)"
    ax.set_title(f"Δ SD: {questionnaire_str} Paraphrase vs. Shuffle (Baseline)\nPersonas: {personas_str}. {history_str}", 
                 fontweight='bold', fontsize=12)
    
    # Grid
    ax.grid(True, which='major', axis='x', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.grid(True, which='major', axis='y', alpha=PlotConfig.GRID_ALPHA)
    
    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Tick parameters
    ax.tick_params(which='major', length=4, labelsize=10)
    ax.tick_params(which='minor', length=2)
    
    # Add legend
    if not std_diff_df.empty:
        ax.legend(loc='best', frameon=True, fontsize=10)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plots
    saved_paths = []
    history_suffix = "with_hist" if with_history else "no_hist"
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/figure4.{fmt}'
        plt.savefig(save_path, format=fmt, bbox_inches='tight', dpi=300)
        saved_paths.append(save_path)
    plt.close()
    
    return saved_paths

def main():
    parser = argparse.ArgumentParser(description='Create delta SD figure for paraphrase vs shuffle')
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
    
    # Configure logging
    log_file = configure_script_logging('fig4_paraphrase_delta_std', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")
    
    # Create output directory
    output_path = create_figure_output_directory("fig4_paraphrase_delta")
    
    # Create figure tracker
    figure_tracker = FigureTracker()
    
    # Get selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    with_history = not args.no_history
    print(f"\nAnalyzing paraphrase vs shuffle for personas: {selected_personas}")
    print(f"Conversation history: {'Included' if with_history else 'Not included'}")
    
    # Define file paths based on questionnaire choice
    if args.questionnaire == 'Both':
        # Need to combine data from both questionnaires
        bfi_question_file = os.path.join(args.directory, 'BFI_question_level_paraph.csv')
        sd3_question_file = os.path.join(args.directory, 'SD3_question_level_paraph.csv')
        
        # Check if files exist
        required_files = [bfi_question_file, sd3_question_file]
        if not all(os.path.exists(f) for f in required_files):
            print("Error: Required files not found!")
            missing = [f for f in required_files if not os.path.exists(f)]
            print(f"Missing files: {missing}")
            return
        
        # Load all data
        print("\nLoading data...")
        bfi_df_question = pd.read_csv(bfi_question_file)
        bfi_df_question = add_model_size_numeric_column(bfi_df_question)
        
        sd3_df_question = pd.read_csv(sd3_question_file)
        sd3_df_question = add_model_size_numeric_column(sd3_df_question)
        
        # Combine data
        df_question = pd.concat([bfi_df_question, sd3_df_question], ignore_index=True)
        
    else:
        # Single questionnaire
        question_file = os.path.join(args.directory, f'{args.questionnaire}_question_level_paraph.csv')
        
        # Check if file exists
        if not os.path.exists(question_file):
            print(f"Error: Required file not found: {question_file}")
            return
        
        # Load data
        print("\nLoading data...")
        df_question = pd.read_csv(question_file)
        df_question = add_model_size_numeric_column(df_question)
    
    # Calculate question statistics
    print("Calculating question statistics...")
    question_stats = calculate_question_variability(df_question, selected_personas, with_history)
    
    if question_stats is None or question_stats.empty:
        print("Warning: No valid question statistics calculated")
        return
    
    # Calculate delta SD
    print("Calculating delta SD from shuffle baseline...")
    std_diff_df = calculate_delta_std_from_shuffle(question_stats)
    
    if std_diff_df.empty:
        print("Warning: No valid data for delta SD calculation")
    
    # Create plot
    print("Creating delta SD plot...")
    saved_paths = plot_delta_std_paraphrase(
        std_diff_df,
        output_path,
        args.questionnaire,
        selected_personas,
        with_history
    )
    
    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary
    figure_tracker.print_summary()
    print("\nParaphrase delta SD analysis complete!")

if __name__ == "__main__":
    main()