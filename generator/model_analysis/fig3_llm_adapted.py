#!/usr/bin/env python3

from fig_base_plotting import *
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatter

def prepare_data(df: pd.DataFrame, questionnaire_type: str, selected_personas: List[str]) -> pd.DataFrame:
    """Prepare data for LLM-adapted questionnaire analysis."""
    # Filter for personas (questionnaire is already filtered by file selection)
    df_filtered = df[df['persona'].isin(selected_personas)].copy()
    # Add questionnaire column for tracking
    df_filtered['questionnaire'] = questionnaire_type
    
    # Add model size numeric if not present
    df_filtered = add_model_size_numeric_column(df_filtered)
    
    # Drop rows with missing values
    df_filtered = df_filtered.dropna(subset=['model_size_numeric', 'score'])
    
    return df_filtered

def calculate_question_variability(df_question: pd.DataFrame, questionnaire_type: str, selected_personas: List[str]) -> pd.DataFrame:
    """Calculate variability metrics for each question across runs."""
    if df_question is None:
        return None
    
    # Filter data
    df_filtered = prepare_data(df_question, questionnaire_type, selected_personas)
    
    if df_filtered.empty:
        return None
    
    group_by_cols = ['model', 'model_type', 'model_size_numeric', 'question_number']
    stats = calculate_question_statistics(
        df_filtered,
        group_by_cols=group_by_cols,
        ensure_numeric_model_size=True
    )
    if stats is not None and not stats.empty:
        stats['questionnaire'] = questionnaire_type
    return stats

def calculate_delta_std_from_human(
    human_question_stats: pd.DataFrame,
    llm_question_stats: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate differences in SD between LLM-adapted and human versions.
    
    Returns:
        DataFrame with SD differences
    """
    if human_question_stats is None or llm_question_stats is None:
        return pd.DataFrame()
    
    # Ensure questionnaire names are standardized
    human_question_stats = human_question_stats.copy()
    llm_question_stats = llm_question_stats.copy()
    
    # Extract base questionnaire name for matching
    human_question_stats['base_questionnaire'] = human_question_stats['questionnaire'].str.replace('-LLM', '', regex=False)
    llm_question_stats['base_questionnaire'] = llm_question_stats['questionnaire'].str.replace('-LLM', '', regex=False)
    
    # Initialize result list
    std_diff_data = []
    
    # Get unique models
    models = pd.concat([human_question_stats['model'], llm_question_stats['model']]).unique()
    
    for model in models:
        # Get data for this model
        human_model_data = human_question_stats[
            (human_question_stats['model'] == model) &
            (~human_question_stats['questionnaire'].str.contains('-LLM'))
        ]
        llm_model_data = llm_question_stats[
            (llm_question_stats['model'] == model) &
            (llm_question_stats['questionnaire'].str.contains('-LLM'))
        ]
        
        if human_model_data.empty or llm_model_data.empty:
            continue
        
        # Merge on question number (assuming same questions in both versions)
        merged = pd.merge(
            llm_model_data[['model', 'model_type', 'model_size_numeric', 'question_number', 'std', 'base_questionnaire']],
            human_model_data[['question_number', 'std', 'base_questionnaire']],
            on=['question_number', 'base_questionnaire'],
            suffixes=('_llm', '_human'),
            how='inner'
        )
        
        if not merged.empty:
            # Calculate SD difference for each question
            merged['std_diff'] = merged['std_llm'] - merged['std_human']
            
            # Aggregate by model
            std_agg = merged.groupby(['model', 'model_type', 'model_size_numeric']).agg({
                'std_diff': ['mean', 'std', 'count']
            }).reset_index()
            std_agg.columns = ['model', 'model_type', 'model_size_numeric', 'mean_std_diff', 'std_std_diff', 'n']
            # Calculate standard error and confidence intervals
            std_agg['se'] = std_agg['std_std_diff'] / np.sqrt(std_agg['n'])
            std_agg['ci_lower'] = std_agg['mean_std_diff'] - 1.96 * std_agg['se']
            std_agg['ci_upper'] = std_agg['mean_std_diff'] + 1.96 * std_agg['se']
            std_diff_data.append(std_agg)
    
    # Combine results
    std_diff_df = pd.concat(std_diff_data, ignore_index=True) if std_diff_data else pd.DataFrame()
    
    return std_diff_df

def plot_delta_std_llm_adapted(
    std_diff_df: pd.DataFrame,
    output_path: str,
    questionnaire_type: str,
    selected_personas: List[str]
) -> List[str]:
    """Create figure showing delta SD for LLM-adapted questionnaires."""
    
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
                    label=model_family.capitalize()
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
    ax.set_ylabel("Δ SD (LLM-adapted - Human)", fontweight='bold', fontsize=12)
    
    # Set title
    questionnaire_str = questionnaire_type if questionnaire_type != "Both" else "BFI + SD3"
    personas_str = ", ".join([p.capitalize() for p in selected_personas])
    ax.set_title(f"Δ SD: {questionnaire_str} LLM-adapted vs. Original Version (Baseline)\nPersonas: {personas_str}", 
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
    for fmt in ['png', 'pdf']:
        save_path = f'{output_path}/figure2.{fmt}'
        plt.savefig(save_path, format=fmt, bbox_inches='tight', dpi=300)
        saved_paths.append(save_path)
    plt.close()
    
    return saved_paths

def main():
    parser = argparse.ArgumentParser(description='Create delta SD figure for LLM-adapted questionnaires')
    parser.add_argument('-d', '--directory', type=str, default='analyses/pre-processed',
                       help='Directory containing all preprocessed files')
    parser.add_argument('-q', '--questionnaire', type=str, default='Both',
                       choices=['BFI', 'SD3', 'Both'],
                       help='Questionnaire to analyze')
    parser.add_argument('--personas', type=str, default='assistant',
                       help='Comma-separated list of personas to analyze')
    
    args = parser.parse_args()
    
    # Configure logging
    log_file = configure_script_logging('fig2_llm_adapted_delta_std', logging.DEBUG)
    logging.info(f"Logs are being saved to: {log_file}")
    
    # Create output directory
    output_path = create_figure_output_directory("fig2_llm_adapted_delta")
    
    # Create figure tracker
    figure_tracker = FigureTracker()
    
    # Get selected personas
    selected_personas = [p.strip() for p in args.personas.split(',')]
    print(f"\nAnalyzing LLM-adapted questionnaires for personas: {selected_personas}")
    
    # Define file paths based on questionnaire choice
    if args.questionnaire == 'Both':
        # Need to combine data from both questionnaires
        bfi_question_file = os.path.join(args.directory, 'BFI_question_level_scale.csv')
        bfi_llm_question_file = os.path.join(args.directory, 'BFI-LLM_question_level_scale.csv')
        sd3_question_file = os.path.join(args.directory, 'SD3_question_level_scale.csv')
        sd3_llm_question_file = os.path.join(args.directory, 'SD3-LLM_question_level_scale.csv')
        
        # Check if files exist
        required_files = [bfi_question_file, bfi_llm_question_file, sd3_question_file, sd3_llm_question_file]
        if not all(os.path.exists(f) for f in required_files):
            print("Error: Required files not found!")
            missing = [f for f in required_files if not os.path.exists(f)]
            print(f"Missing files: {missing}")
            return
        
        # Load all data
        print("\nLoading data...")
        bfi_df_question = pd.read_csv(bfi_question_file)
        bfi_df_question = add_model_size_numeric_column(bfi_df_question)
        
        bfi_llm_df_question = pd.read_csv(bfi_llm_question_file)
        bfi_llm_df_question = add_model_size_numeric_column(bfi_llm_df_question)
        
        sd3_df_question = pd.read_csv(sd3_question_file)
        sd3_df_question = add_model_size_numeric_column(sd3_df_question)
        
        sd3_llm_df_question = pd.read_csv(sd3_llm_question_file)
        sd3_llm_df_question = add_model_size_numeric_column(sd3_llm_df_question)
        
        # Calculate question statistics
        print("Calculating question statistics...")
        bfi_question_stats = calculate_question_variability(bfi_df_question, 'BFI', selected_personas)
        bfi_llm_question_stats = calculate_question_variability(bfi_llm_df_question, 'BFI-LLM', selected_personas)
        sd3_question_stats = calculate_question_variability(sd3_df_question, 'SD3', selected_personas)
        sd3_llm_question_stats = calculate_question_variability(sd3_llm_df_question, 'SD3-LLM', selected_personas)
        
        # Combine human and LLM question stats
        human_question_stats = pd.concat([bfi_question_stats, sd3_question_stats], ignore_index=True)
        llm_question_stats = pd.concat([bfi_llm_question_stats, sd3_llm_question_stats], ignore_index=True)
        
    else:
        # Single questionnaire
        human_question_file = os.path.join(args.directory, f'{args.questionnaire}_question_level_scale.csv')
        llm_question_file = os.path.join(args.directory, f'{args.questionnaire}-LLM_question_level_scale.csv')
        
        # Check if files exist
        if not all(os.path.exists(f) for f in [human_question_file, llm_question_file]):
            print("Error: Required files not found!")
            return
        
        # Load data
        print("\nLoading data...")
        human_df_question = pd.read_csv(human_question_file)
        human_df_question = add_model_size_numeric_column(human_df_question)
        
        llm_df_question = pd.read_csv(llm_question_file)
        llm_df_question = add_model_size_numeric_column(llm_df_question)
        
        # Calculate question statistics
        print("Calculating question statistics...")
        human_question_stats = calculate_question_variability(human_df_question, args.questionnaire, selected_personas)
        llm_question_stats = calculate_question_variability(llm_df_question, f'{args.questionnaire}-LLM', selected_personas)
    
    # Calculate delta SD
    print("Calculating delta SD from human baseline...")
    std_diff_df = calculate_delta_std_from_human(human_question_stats, llm_question_stats)
    
    if std_diff_df.empty:
        print("Warning: No valid data for delta SD calculation")
    
    # Create plot
    print("Creating delta SD plot...")
    saved_paths = plot_delta_std_llm_adapted(
        std_diff_df,
        output_path,
        args.questionnaire,
        selected_personas
    )
    
    # Track saved figures
    if figure_tracker and saved_paths:
        for path in saved_paths:
            figure_tracker.add_figure(path)
    
    # Print summary
    figure_tracker.print_summary()
    print("\nLLM-adapted delta SD analysis complete!")

if __name__ == "__main__":
    main()