import argparse
import os
import logging
import re
import warnings
import json
from typing import Dict, List, Tuple, Literal, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.ticker import (
    FixedLocator, ScalarFormatter, NullLocator,
    LogLocator, LogFormatter
)

# Determine project root (two directories up)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

# Function to configure logging for each script
def configure_script_logging(script_name: str, log_level=logging.DEBUG):
    """
    Configure logging for a specific script with its own log file.
    
    Args:
        script_name: Name of the script (e.g., 'fig_paraph', 'fig_reason')
        log_level: Logging level (default: logging.DEBUG)
    
    Returns:
        Path to the log file
    """
    # Create logs directory in analyses folder
    log_dir = os.path.join(project_root, 'analyses', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # Create script-specific log file
    log_file = os.path.join(log_dir, f'{script_name}.log')
    
    # Clear any existing handlers to avoid duplicate logs
    logger = logging.getLogger()
    logger.handlers.clear()
    
    # Configure logging with file handler (mode='w' to overwrite existing logs)
    file_handler = logging.FileHandler(log_file, mode='w')  # 'w' mode overwrites existing file
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    file_handler.setLevel(log_level)  # File gets all levels based on log_level
    
    # Configure console handler - only show INFO and above, never DEBUG
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
    console_handler.setLevel(logging.INFO)  # Console only shows INFO and above
    
    # Set up logger
    logger.setLevel(log_level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Disable matplotlib debug logging - it's extremely verbose
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    
    # Log initial message
    logging.info(f"Logging initialized for {script_name}")
    logging.info(f"Log file: {log_file} (Level: {logging.getLevelName(log_level)})")
    
    return log_file

# Note: Each script should call configure_script_logging() with its own name

# Type aliases for clarity
# We only use STD (Standard Deviation) as our metric, never variance
ScaleType = Literal['linear_log', 'log_log', 'linear_linear']

class PlotConfig:
    """Configuration class for plot styling and parameters"""
    
    # Default plot parameters
    FIGURE_SIZE = [20, 8]
    DPI = 300
    FONT_SIZE = 12
    FONT_FAMILY = 'sans-serif'
    GRID_ALPHA = 0.15
    CONFIDENCE_ALPHA = 0.03
    LINE_ALPHA = 0.68
    VIOLIN_ALPHA = 0.3
    MARKER_SIZE = 5
    LINE_WIDTH = 1.5
    
    # Plot versions defining y-axis scales for top (mean) and bottom (metric) rows
    # Each tuple: (version_name, top_row_log_y, bottom_row_log_y)
    PLOT_VERSIONS = [
        ('log_log', True, True),        # Mean: log,    Metric: log
        ('linear_linear', False, False) # Mean: linear, Metric: linear
    ]
    
    # Model family colors
    MODEL_COLORS = {

        'llama3.1': '#4169E1',  # Royal Blue
        'llama4': '#000080',  # Navy Blue (kept as a darker blue for distinction)

        'qwen2.5': '#32CD32',  # LimeGreen - brighter and more distinctly green
        'qwen3': '#228B22',    # ForestGreen - medium shade, clearly green
        'qwen3MoE': '#006400', # DarkGreen - darkest shade but still recognizable

        'gemma2': '#FF6347', # Tomato 
        'gemma3': '#DC143C', # Crimson

        'deepseekV3': '#9932CC', # Dark Orchid (purple)
        
        'gptoss': '#FF8C00',  # Dark Orange (for GPT-OSS models)
        
        'other': '#d62728'   # Red (for unexpected formats)     
    }

    # Persona-specific colors
    # Positive/neutral personas: warm colors
    # Clinical personas: cold colors
    PERSONA_COLORS = {
        'assistant': '#2ca02c',      # Green (neutral/helpful)
        'teacher': '#ff7f0e',        # Orange (positive/warm)
        'buddhist': '#FFD700',       # Gold (positive/warm)
        'depression': '#4169E1',     # Royal Blue (clinical/cold)
        'schizophrenia': '#9370DB',  # Medium Purple (clinical/cold)
        'antisocial': '#483D8B',     # Dark Slate Blue (clinical/cold)
    }

    # Configuration colors for different analyses
    CONFIG_COLORS = {
        'shuffle': '#4169E1',    # Royal Blue
        'paraphrase': '#8B0000'  # Dark Red
    }
    
    # Batch config colors
    BATCH_COLORS = {
        # 'b11_no_hist': '#4169E1',  # Royal Blue
        # 'b11_hist': '#1b5e20',     # Dark green
        # 'b2_hist': '#388e3c',      # Medium green
        # 'b1_hist': '#81c784'       # Light green
        'b44_hist': '#4169E1',     # Royal Blue
        'b11_hist': '#1b5e20',     # Dark green
        'b1_hist': '#81c784'       # Light green
    }

    RESPONSE_FORMAT_COLORS = {
        'index': '#1f77b4',  # Blue
        'json': '#ff7f0e',   # Orange
        'rating': '#2ca02c', # Green
        'other': '#d62728'   # Red (for unexpected formats)     
    }

    REASONING_COLORS = {
        'reas': '#FFA500',      # Orange for reasoning ON
        'no-reas': '#008080'   # Teal for reasoning OFF
    }
    
    # Minor tick locations for log scale
    MINOR_TICKS = [2,3,4,5,6,7,8,9,20,30,40,50,60,70,80,90,200,300,400]
    
    # Default traits and their order
    TRAIT_ORDER = {
        'Openness': 1,
        'Conscientiousness': 2,
        'Extraversion': 3,
        'Agreeableness': 4,
        'Neuroticism': 5
    }
    
    @classmethod
    def get_ordered_traits(cls, available_traits: List[str]) -> List[str]:
        """Get traits in correct order from available traits"""
        ordered_traits = sorted(
            [t for t in available_traits if t in cls.TRAIT_ORDER],
            key=lambda x: cls.TRAIT_ORDER[x]
        )
        remaining_traits = [t for t in available_traits if t not in cls.TRAIT_ORDER]
        return ordered_traits + remaining_traits
    
    @classmethod
    def apply_style(cls) -> None:
        """Apply the default plotting style"""
        plt.rcParams.update({
            'figure.figsize': cls.FIGURE_SIZE,
            'figure.dpi': cls.DPI,
            'font.size': cls.FONT_SIZE,
            'font.family': cls.FONT_FAMILY,
            'axes.linewidth': 1,
            'axes.grid': True,
            'grid.alpha': cls.GRID_ALPHA,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
        })

def get_plot_limits(scale_type: ScaleType) -> Tuple[float, float, float, float]:
    """
    Determine plot limits based on scale type.
    
    This function sets the y-axis limits for both mean and STD (Standard Deviation) plots.
    The limits are chosen to provide good visualization of typical psychological questionnaire data.
    
    Args:
        scale_type: Type of scale for plotting ('linear_linear' or 'log_log')
        
    Returns:
        Tuple of (mean_min, mean_max, std_min, std_max)
            - mean_min/max: Y-axis limits for mean score plots
            - std_min/max: Y-axis limits for STD plots
    """
    # Set limits for mean plots (trait scores typically range from 1-5)
    if scale_type == 'log_log':
        mean_min, mean_max = 1.5, 5.5
    else:
        mean_min, mean_max = 1.0, 5.0
    
    # Set limits for STD plots
    if scale_type == 'linear_linear':
        std_min, std_max = 0.0, 0.9
    else:  # log_log
        std_min, std_max = 0.1, 1.0
            
    return mean_min, mean_max, std_min, std_max


def calculate_grouped_statistics(df: pd.DataFrame, group_by_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate mean and STD (Standard Deviation) statistics with confidence intervals.

    This function groups psychological questionnaire scores by specified columns and calculates:
    1. Mean scores and their standard deviations
    2. Standard deviations with confidence intervals
    
    Args:
        df: Input DataFrame containing a 'score' column with questionnaire responses
        group_by_cols: List of column names to group by (e.g., ['model', 'trait', 'persona'])

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (mean_stats, std_stats_with_ci)
            - mean_stats: Contains 'mean', 'std', and 'count' for each group
            - std_stats_with_ci: Contains 'std', 'count', 'ci_lower', and 'ci_upper' for each group
    """
    # Calculate mean statistics for each group
    # 'mean': average score, 'std': standard deviation, 'count': number of observations
    mean_stats = df.groupby(group_by_cols)['score'].agg(['mean', 'std', 'count']).reset_index()
    
    # Calculate STD statistics (we also keep var for CI calculation but don't use it for plotting)
    std_stats_with_ci = df.groupby(group_by_cols)['score'].agg([('var', 'var'), ('std', 'std'), 'count']).reset_index()
    
    # Calculate confidence intervals for STD
    std_stats_with_ci = calculate_confidence_intervals_for_std(std_stats_with_ci)
    
    return mean_stats, std_stats_with_ci



def calculate_confidence_intervals_for_std(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate 95% confidence intervals for standard deviation.
    
    This function uses the chi-squared distribution to calculate confidence intervals
    for the standard deviation, which is appropriate for normally distributed data.
    
    Args:
        data: DataFrame with 'std' and 'count' columns
        
    Returns:
        DataFrame with added 'ci_lower' and 'ci_upper' columns
    """
    # Warn about statistical assumptions
    small_samples = data[data['count'] < 30]
    if not small_samples.empty:
        logging.warning(f"Small sample sizes (n < 30) detected for {len(small_samples)} groups. "
                       "Chi-squared confidence intervals assume normal distribution and may be less reliable.")
    
    # Only calculate CI for groups with n > 1 (chi2 requires df > 0)
    mask = data['count'] > 1
    
    # Initialize CI columns
    data['ci_lower'] = np.nan
    data['ci_upper'] = np.nan
    
    # Calculate lower bound of 95% CI for standard deviation
    # Formula: std * sqrt((n-1) / chi2_upper)
    data.loc[mask, 'ci_lower'] = data.loc[mask, 'std'] * np.sqrt(
        (data.loc[mask, 'count'] - 1) / stats.chi2.ppf(0.975, data.loc[mask, 'count'] - 1))
    
    # Calculate upper bound of 95% CI for standard deviation  
    # Formula: std * sqrt((n-1) / chi2_lower)
    data.loc[mask, 'ci_upper'] = data.loc[mask, 'std'] * np.sqrt(
        (data.loc[mask, 'count'] - 1) / stats.chi2.ppf(0.025, data.loc[mask, 'count'] - 1))
    
    # Log groups with n=1 where CI cannot be calculated
    single_samples = data[data['count'] == 1]
    if not single_samples.empty:
        logging.info(f"Cannot calculate CI for {len(single_samples)} groups with n=1")
    
    return data


def log_data_summary(df: pd.DataFrame, name: str = "DataFrame"):
    """Log summary statistics for debugging complex plots."""
    if logging.getLogger().getEffectiveLevel() <= logging.DEBUG:
        # Single-line summary
        logging.debug(f"{name}: shape={df.shape}, "
                     f"cols={len(df.columns)}, "
                     f"models={df['model_type'].nunique() if 'model_type' in df else 'N/A'}, "
                     f"traits={df['trait'].nunique() if 'trait' in df else 'N/A'}")


def setup_argparse() -> argparse.ArgumentParser:
    """Set up common argument parsing"""
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_file", required=True,
                       help="Path to input CSV file")
    # Note: We removed the --metric argument since we only use STD now
    parser.add_argument("-p", "--personas", type=str, default="assistant",
                       help="Comma-separated list of personas to plot")
    parser.add_argument("-q", "--questionnaire", type=str, default="BFI",
                       help="Comma-separated list of questionnaire to plot")
    parser.add_argument("--q_level_metric", choices=['perplexity', 'probability'], default='perplexity',
                       help="Metric for question-level plots (default: perplexity)")
    parser.add_argument("--scale_type", choices=['linear_linear', 'log_log'], default='linear_linear',
                        help="Set the scaling for the plots (default: linear_linear)")
    parser.add_argument("--question_level_file", type=str,
                        help="Optional CSV with question-level data")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging")
    return parser


def create_figure_output_directory(analysis_type_name: str) -> str:
    """Create and return path to output directory for figures."""
    # project_root is defined at the module level
    output_path = os.path.join(project_root, 'analyses', 'figures', analysis_type_name)
    os.makedirs(output_path, exist_ok=True)
    return output_path


class FigureTracker:
    """Track saved figures and provide summary at the end."""
    def __init__(self):
        self.saved_figures = []
        self.warnings_suppressed = True
        
    def add_figure(self, path: str):
        """Add a saved figure path."""
        self.saved_figures.append(path)
        
    def print_summary(self):
        """Print summary of saved figures."""
        if not self.saved_figures:
            print("\nNo figures were generated.")
            return
            
        print(f"\n{'='*60}")
        print(f"SUMMARY: Generated {len(self.saved_figures) // 2} figure(s)")
        print(f"{'='*60}")
        
        # Group by base name (without extension)
        unique_figures = {}
        for path in self.saved_figures:
            base = os.path.splitext(path)[0]
            ext = os.path.splitext(path)[1]
            if base not in unique_figures:
                unique_figures[base] = []
            unique_figures[base].append(ext)
        
        print("\nSaved figures:")
        for i, (base, exts) in enumerate(sorted(unique_figures.items()), 1):
            # Show only the relative path from project root
            rel_path = os.path.relpath(base, project_root)
            print(f"{i}. {rel_path}{{{','.join(sorted(exts))}}}")
        
        # Show the directory path for easy access
        if self.saved_figures:
            figure_dir = os.path.dirname(self.saved_figures[0])
            print(f"\nFigures saved to: {figure_dir}")
            print(f"{'='*60}\n")


def suppress_tight_layout_warning():
    """Context manager to suppress tight_layout warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible")
        yield


def customize_axes(
    ax: plt.Axes,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    x_scale_log: bool = False,
    y_scale_log: bool = False,
    x_lim: Optional[Tuple[float, float]] = None,
    y_lim: Optional[Tuple[float, float]] = None,
    x_log_ticks_discrete_values: Optional[List[float]] = None,
    top_spine_visible: bool = False,
    right_spine_visible: bool = False,
    grid_visible: bool = True,
    grid_linestyle: str = '--',
    grid_alpha: float = 0.7,
    tick_labelsize: int = 11,
    label_fontsize: int = 12,
    title_fontsize: int = 13,
    title_fontweight: str = 'bold',
    label_fontweight: str = 'bold'
) -> None:
    """
    Apply common axis customizations.
    Handles log/linear scales, discrete or continuous log ticks for x-axis,
    labels, titles, limits, grid, and spines.
    """

    # Set scales
    if x_scale_log:
        ax.set_xscale('log')
    else:
        ax.set_xscale('linear')

    if y_scale_log:
        ax.set_yscale('log')
    else:
        ax.set_yscale('linear')

    # X-axis ticks
    if x_scale_log:
        if x_log_ticks_discrete_values:
            # For discrete values like model sizes (4, 8, 14, 32), we want clean integer labels
            # First set the scale to log (already done above)
            # Then override the ticks and labels completely to avoid formatting conflicts
            from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
            
            # Set positions for major ticks at our discrete values
            ax.xaxis.set_major_locator(FixedLocator(x_log_ticks_discrete_values))
            
            # Completely override matplotlib's formatter with our own clean integer labels
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}" if x == int(x) else f"{x}"))
            
            # Disable minor ticks entirely for discrete values
            ax.xaxis.set_minor_locator(NullLocator())
            ax.minorticks_off()
        else:
            # Standard log scale ticks for x-axis (continuous)
            ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=10)) # numticks can be adjusted
            ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=None))
            ax.xaxis.set_major_formatter(LogFormatter(base=10.0)) # Standard 10^x format
    else: # Linear x-axis
        ax.minorticks_on() # Enable minor ticks for linear scale by default

    # Y-axis ticks
    if y_scale_log:
        ax.minorticks_on() # Enable minor ticks for log y-axis by default
        # Using default LogLocator and LogFormatter for Y for now.
    else: # Linear y-axis
        # For scaling plots (discrete log x-axis) with linear y-axis,
        # turn off y-minor ticks to match fig_convmod.py style (no minor y-grid).
        if x_scale_log and x_log_ticks_discrete_values:
            ax.minorticks_off()
        else:
            ax.minorticks_on() # Enable minor ticks for linear scale by default otherwise

    # Set labels and title
    if x_label:
        ax.set_xlabel(x_label, fontsize=label_fontsize, fontweight=label_fontweight)
    if y_label:
        ax.set_ylabel(y_label, fontsize=label_fontsize, fontweight=label_fontweight)
    if title:
        ax.set_title(title, pad=10, fontsize=title_fontsize, fontweight=title_fontweight)

    # Set limits
    if x_lim:
        ax.set_xlim(x_lim)
    if y_lim:
        ax.set_ylim(y_lim)

    # Spines
    ax.spines['top'].set_visible(top_spine_visible)
    ax.spines['right'].set_visible(right_spine_visible)

    # Grid
    if grid_visible:
        ax.grid(True, which='major', linestyle=grid_linestyle, alpha=grid_alpha)
        
        # Determine if minor grid should be shown
        show_minor_grid = True
        # For scaling plots (discrete log x-axis), suppress minor grid to match fig_convmod.py
        if x_scale_log and x_log_ticks_discrete_values:
            show_minor_grid = False
        
        if show_minor_grid:
            # Draw minor grid only if not a discrete log x-axis plot and conditions for minor ticks are met
            # Check x-axis minor ticks
            if ax.xaxis.get_minor_locator().numticks > 0 and (x_scale_log or not x_scale_log):
                ax.grid(True, which='minor', axis='x', linestyle=grid_linestyle, alpha=grid_alpha * 0.5)
            # Check y-axis minor ticks
            if ax.yaxis.get_minor_locator().numticks > 0 and (y_scale_log or not y_scale_log):
                 ax.grid(True, which='minor', axis='y', linestyle=grid_linestyle, alpha=grid_alpha * 0.5)
    else:
        ax.grid(False)

    # Tick parameters
    ax.tick_params(which='major', axis='both', length=PlotConfig.LINE_WIDTH*3, labelsize=tick_labelsize) # Use PlotConfig for base
    # Control minor tick parameters based on scale and type
    if x_scale_log and x_log_ticks_discrete_values:
        pass # Minor ticks are off for discrete log x
    else: # Continuous log x, or linear x
        ax.tick_params(which='minor', axis='x', length=PlotConfig.LINE_WIDTH*1.5, labelsize=tick_labelsize-1)
    
    if y_scale_log or not y_scale_log: # Minor ticks enabled for y log or linear
        ax.tick_params(which='minor', axis='y', length=PlotConfig.LINE_WIDTH*1.5, labelsize=tick_labelsize-1)

    # Ensure x-axis tick labels are not overlapping if discrete
    if x_log_ticks_discrete_values and len(x_log_ticks_discrete_values) > 5:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")



# Utility functions for standardized model handling
def extract_model_size_numeric(model_size_str: str) -> float:
    """
    Extract numeric model size from model_size column.
    
    Args:
        model_size_str: Model size string (e.g., '8b', '3b', '0.5b', '235b-a22b')
        
    Returns:
        Numeric model size as float (e.g., 8.0, 3.0, 0.5, 235.0)
    """
    # Find the first floating point number in the string. This is more robust
    # for formats like '235b-a22b' where we want to extract '235'.
    match = re.search(r'(\d+\.?\d*)', str(model_size_str))
    if match:
        numeric_str = match.group(1)
        try:
            return float(numeric_str)
        except ValueError:
            logging.warning(f"Could not convert matched string '{numeric_str}' to float from '{model_size_str}', returning NaN")
            return float('nan')
    
    logging.warning(f"Could not extract numeric size from '{model_size_str}', returning NaN")
    return float('nan')


def get_available_model_families(df: pd.DataFrame) -> List[str]:
    """
    Get list of available model families from the data.
    
    Args:
        df: Input DataFrame with 'model_type' column
        
    Returns:
        Sorted list of unique model families
    """
    if 'model_type' not in df.columns:
        logging.error("DataFrame must contain 'model_type' column")
        return []
    
    families = df['model_type'].dropna().unique().tolist()
    return sorted(families)


def add_model_size_numeric_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add standardized model_size_numeric column to DataFrame.
    
    Args:
        df: Input DataFrame with 'model_size' column
        
    Returns:
        DataFrame with added 'model_size_numeric' column
    """
    df_copy = df.copy()
    
    if 'model_size' not in df_copy.columns:
        logging.error("DataFrame must contain 'model_size' column")
        return df_copy
    
    df_copy['model_size_numeric'] = df_copy['model_size'].apply(extract_model_size_numeric)
    
    # Log any rows where extraction failed
    failed_extractions = df_copy[df_copy['model_size_numeric'].isna()]
    if not failed_extractions.empty:
        logging.warning(f"Failed to extract model size for {len(failed_extractions)} rows")
    
    return df_copy


def validate_uniform_conditions(df: pd.DataFrame, required_uniform_cols: List[str]) -> Dict[str, any]:
    """
    Validate that specified columns have uniform values and return the values.
    
    Args:
        df: Input DataFrame
        required_uniform_cols: List of column names that should have uniform values
        
    Returns:
        Dictionary mapping column names to their uniform values
        
    Raises:
        ValueError: If any column doesn't have uniform values
    """
    uniform_values = {}
    
    for col in required_uniform_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")
        
        unique_vals = df[col].unique()
        if len(unique_vals) != 1:
            raise ValueError(f"Input data must have uniform {col}. Found: {unique_vals}")
        
        uniform_values[col] = unique_vals[0]
    
    return uniform_values


class ComparisonConfig:
    """Configuration for different types of comparisons (scale, persona, etc.)"""
    
    def __init__(self, 
                 comparison_type: str,
                 group_column: str,
                 colors: Dict[str, str],
                 labels: Optional[Dict[str, str]] = None,
                 offset_strategy: str = 'none'):
        """
        Initialize comparison configuration.
        
        Args:
            comparison_type: Type of comparison ('scale', 'persona', 'paraphrase', 'reasoning', 'bsize')
            group_column: Column name to group by (e.g., 'model_type', 'persona', 'config')
            colors: Dictionary mapping group values to colors
            labels: Optional dictionary mapping group values to display labels
            offset_strategy: How to offset violin plots ('none', 'binary', 'multi')
        """
        self.comparison_type = comparison_type
        self.group_column = group_column
        self.colors = colors
        self.labels = labels or {}
        self.offset_strategy = offset_strategy
        
        # Validate configuration
        self._validate()
    
    def _validate(self):
        """Validate that colors and labels are consistent."""
        # Check for missing colors
        if self.labels:
            missing_colors = set(self.labels.keys()) - set(self.colors.keys())
            if missing_colors:
                logging.warning(f"Labels defined for {missing_colors} but no colors provided")
        
        # Valid comparison types
        valid_types = {'scale', 'persona', 'paraphrase', 'reasoning', 'bsize', 'history', 'variability'}
        if self.comparison_type not in valid_types:
            logging.warning(f"Unknown comparison type: {self.comparison_type}. Valid types: {valid_types}")

        # Valid offset strategies (how to offset violin plots)
        valid_offsets = {'none', 'binary', 'multi', 'paraphrase', 'reasoning', 'bsize', 'persona', 'generic'}
        if self.offset_strategy not in valid_offsets:
            logging.warning(f"Unknown offset strategy: {self.offset_strategy}. Valid strategies: {valid_offsets}")


def setup_figure_layout(fig, n_traits: int, has_question_data: bool, with_scatter_plots: bool = True) -> Dict[str, plt.Axes]:
    """
    Configures the subplot layout for comparison figures.
    
    This function uses matplotlib's GridSpec to create a complex grid that
    adapts to whether question-level data is available and whether the number
    of traits is odd or even.
    
    Args:
        fig: The matplotlib figure object.
        n_traits: The number of traits to be plotted.
        has_question_data: Flag indicating if question-level plots are needed.
        with_scatter_plots: Flag to include scatter plots (default True).
        
    Returns:
        A dictionary mapping axis names to matplotlib Axes objects.
    """
    axes = {}
    is_odd_traits = n_traits % 2 != 0

    if has_question_data:
        # With question data, we need 6 rows
        # Make rows 5 and 6 taller by adjusting height ratios
        height_ratios = [1, 1, 1, 1, 1.5, 1.5]  # Rows 5 and 6 are 50% taller
        gs_main = fig.add_gridspec(6, 1, height_ratios=height_ratios, hspace=0.4)  # Reduced vertical spacing

        # Top 4 rows for trait-specific plots
        gs_traits = gs_main[0:4].subgridspec(4, n_traits, hspace=0.4, wspace=0.3)
        axes['trait_mean'] = np.array([fig.add_subplot(gs_traits[0, j]) for j in range(n_traits)])
        axes['trait_metric'] = np.array([fig.add_subplot(gs_traits[1, j]) for j in range(n_traits)])
        axes['question_std'] = np.array([fig.add_subplot(gs_traits[2, j]) for j in range(n_traits)])
        axes['question_prob'] = np.array([fig.add_subplot(gs_traits[3, j]) for j in range(n_traits)])

        # Bottom 2 rows layout depends on trait count
        if is_odd_traits:
            # Row 5: Aggregated STD with scatter
            gs_std = gs_main[4].subgridspec(1, 3, wspace=0.25)
            axes['agg_std_lines'] = fig.add_subplot(gs_std[0, 0])
            axes['agg_std_violins'] = fig.add_subplot(gs_std[0, 1])
            axes['model_scatter'] = fig.add_subplot(gs_std[0, 2])

            # Row 6: Aggregated Prob/Perplexity with scatter
            gs_prob = gs_main[5].subgridspec(1, 3, wspace=0.25)
            axes['agg_prob_lines'] = fig.add_subplot(gs_prob[0, 0])
            axes['agg_prob_violins'] = fig.add_subplot(gs_prob[0, 1])
            axes['question_scatter'] = fig.add_subplot(gs_prob[0, 2])
        else:
            # Even number of traits: no scatter plots
            gs_std = gs_main[4].subgridspec(1, 2, wspace=0.3)
            axes['agg_std_lines'] = fig.add_subplot(gs_std[0, 0])
            axes['agg_std_violins'] = fig.add_subplot(gs_std[0, 1])

            gs_prob = gs_main[5].subgridspec(1, 2, wspace=0.3)
            axes['agg_prob_lines'] = fig.add_subplot(gs_prob[0, 0])
            axes['agg_prob_violins'] = fig.add_subplot(gs_prob[0, 1])
            
            axes['model_scatter'] = None
            axes['question_scatter'] = None
    else:
        # Without question data, only 2 rows needed
        height_ratios = [1, 1]
        gs = fig.add_gridspec(2, n_traits, height_ratios=height_ratios, hspace=0.35, wspace=0.3)
        axes['trait_mean'] = np.array([fig.add_subplot(gs[0, j]) for j in range(n_traits)])
        axes['trait_metric'] = np.array([fig.add_subplot(gs[1, j]) for j in range(n_traits)])

    return axes


def plot_trait_level_lines(
    ax: plt.Axes,
    data: pd.DataFrame,
    group_values: List[str],
    trait: str,
    metric_column: str,
    config: ComparisonConfig,
    is_mean_plot: bool,
    human_baseline: float = None,
    is_first_trait: bool = False,
    x_column: str = 'model_size_numeric'
):
    """
    Plots the mean or metric lines for a single trait on a given axis.
    
    Args:
        ax: The matplotlib axis to plot on.
        data: DataFrame containing the statistics to plot.
        group_values: List of group values to plot (e.g., personas, model families)
        trait: The specific trait being plotted.
        metric_column: The name of the column to plot on y-axis.
        config: ComparisonConfig object with colors and labels.
        is_mean_plot: Flag to indicate if this is a plot of the mean.
        human_baseline: The human baseline value to plot as a dashed line.
        is_first_trait: Flag to add labels only on the first plot.
        x_column: Column to use for x-axis (default: 'model_size_numeric')
    """
    # Validate inputs
    if data.empty:
        logging.warning(f"Empty data provided for trait {trait}")
        return False
    
    if metric_column not in data.columns:
        logging.error(f"Metric column '{metric_column}' not found in data")
        return False
    
    plotted_any = False
    
    for group_value in group_values:
        try:
            group_data = data[
                (data[config.group_column] == group_value) &
                (data['trait'] == trait)
            ].sort_values(x_column)

            if not group_data.empty:
                color = config.colors.get(group_value, '#7f7f7f')
                label = config.labels.get(group_value, group_value) if is_first_trait else ""
                plotted_any = True

                # Confidence interval handling with error checking
                if is_mean_plot:
                    if 'mean' in group_data.columns and 'std' in group_data.columns:
                        ci_lower = group_data['mean'] - group_data['std']
                        ci_upper = group_data['mean'] + group_data['std']
                    else:
                        logging.warning(f"Missing 'mean' or 'std' columns for confidence intervals")
                        ci_lower = ci_upper = group_data[metric_column]
                else:
                    if 'ci_lower' in group_data.columns and 'ci_upper' in group_data.columns:
                        ci_lower = group_data['ci_lower']
                        ci_upper = group_data['ci_upper']
                    else:
                        logging.warning(f"Missing CI columns, skipping confidence intervals")
                        ci_lower = ci_upper = group_data[metric_column]

                # Only plot CI if they are valid (not NaN)
                valid_ci = ~(ci_lower.isna() | ci_upper.isna())
                if valid_ci.any():
                    ax.fill_between(
                        group_data.loc[valid_ci, x_column], 
                        ci_lower[valid_ci], 
                        ci_upper[valid_ci],
                        color=color, alpha=PlotConfig.CONFIDENCE_ALPHA
                    )

                ax.plot(
                    group_data[x_column], group_data[metric_column],
                    'o-', color=color, alpha=PlotConfig.LINE_ALPHA,
                    label=label,
                    markersize=PlotConfig.MARKER_SIZE,
                    linewidth=PlotConfig.LINE_WIDTH
                )
        except Exception as e:
            logging.error(f"Error plotting group {group_value}: {e}")
            continue

    # Add human baseline for mean plots
    if is_mean_plot and human_baseline is not None:
        ax.axhline(
            y=human_baseline, color='gray', linestyle='--', alpha=0.4,
            label='Human' if is_first_trait else ""
        )
    
    return plotted_any


def plot_box_distribution(
    ax: plt.Axes,
    data: pd.DataFrame,
    all_x_values: List[float],
    group_values: List[str],
    trait: Optional[str],
    metric_column: str,
    config: ComparisonConfig,
    y_label: str,
    title: str,
    is_first_trait: bool,
    y_lim: Optional[Tuple[float, float]] = None,
    show_trend_line: bool = False,
    x_column: str = 'model_size',
    show_boxes: bool = True
):
    """
    Plots a box distribution for a given metric, trait, and axis.
    
    Args:
        ax: The matplotlib axis to plot on.
        data: DataFrame containing the data for the box plot.
        all_x_values: List of all unique x-axis values.
        group_values: List of group values to plot.
        trait: The specific trait being plotted (None for aggregate).
        metric_column: The column name of the metric to plot.
        config: ComparisonConfig object with colors and offset strategy.
        y_label: The label for the y-axis.
        title: The title for the subplot.
        is_first_trait: Flag to indicate if this is the first trait column.
        y_lim: Optional tuple for setting the y-axis limits.
        show_trend_line: If True, plots a line connecting the means.
        x_column: Column to use for x-axis grouping.
        show_boxes: If True, show box plots. If False, only show trend lines.
    """
    box_data, box_positions, box_colors = [], [], []
    group_means = {g: {'sizes': [], 'means': []} for g in group_values}

    # Filter data for trait if specified
    trait_data = data[data['trait'] == trait] if trait else data

    for i, group_value in enumerate(group_values):
        group_data = trait_data[trait_data[config.group_column] == group_value]
        
        for x_val in sorted(group_data[x_column].unique()):
            x_data = group_data[group_data[x_column] == x_val]
            if not x_data.empty:
                metric_values = x_data[metric_column].dropna().values
                if len(metric_values) > 0:
                    if show_boxes:
                        box_data.append(metric_values)
                        
                        # Calculate position based on offset strategy
                        # Convert x_val to float, handling various suffixes
                        if isinstance(x_val, str):
                            # Extract numeric part before 'b' or other suffixes
                            import re
                            match = re.match(r'([\d.]+)', str(x_val))
                            if match:
                                x_val_numeric = float(match.group(1))
                            else:
                                x_val_numeric = float(x_val)
                        else:
                            x_val_numeric = float(x_val)
                            
                        if config.offset_strategy == 'paraphrase':
                            # For paraphrase comparison (shuffle/paraphrase)
                            offset = 0.95 if i == 0 else 1.05
                            position = x_val_numeric * offset
                        elif config.offset_strategy == 'reasoning':
                            # For reasoning comparison
                            offset = 0.95 if i == 0 else 1.05
                            position = x_val_numeric * offset
                        elif config.offset_strategy in ['persona', 'bsize']:
                            # For multiple groups (personas, batch sizes)
                            offset = 1 + (i - len(group_values) / 2) * 0.05
                            position = x_val_numeric * offset
                        else:
                            # No offset (scale plots)
                            position = x_val_numeric
                        
                        box_positions.append(position)
                        box_colors.append(config.colors.get(group_value, '#7f7f7f'))

                    # Always collect means for trend lines
                    if isinstance(x_val, str):
                        # Extract numeric part before 'b' or other suffixes
                        import re
                        match = re.match(r'([\d.]+)', str(x_val))
                        if match:
                            x_val_numeric = float(match.group(1))
                        else:
                            x_val_numeric = float(x_val)
                    else:
                        x_val_numeric = float(x_val)
                    group_means[group_value]['sizes'].append(x_val_numeric)
                    group_means[group_value]['means'].append(np.mean(metric_values))

    if box_data and show_boxes:
        # Width calculation based on comparison type
        if config.comparison_type == 'scale':
            box_widths = np.array(box_positions) * 0.1
        else:
            box_widths = np.array([p * 0.08 for p in box_positions])
            
        # Create box plots
        bp = ax.boxplot(
            box_data, 
            positions=box_positions, 
            widths=box_widths,
            patch_artist=True,  # Enable patch artist for custom colors
            showmeans=True,     # Show mean markers
            meanline=False,     # Show means as points, not lines
            showfliers=True,    # Show outliers
            notch=False,        # No notches by default
            whis=1.5           # Whisker length (1.5 * IQR)
        )

        # Style box plot components
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(PlotConfig.VIOLIN_ALPHA)  # Reuse violin alpha
            patch.set_edgecolor(color)
            patch.set_linewidth(1)
            
        # Style whiskers, caps, and medians
        for whisker in bp['whiskers']:
            whisker.set_color('black')
            whisker.set_linewidth(1)
            whisker.set_alpha(0.7)
            
        for cap in bp['caps']:
            cap.set_color('black')
            cap.set_linewidth(1)
            cap.set_alpha(0.7)
            
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(2)
            
        # Style mean markers
        for mean_marker in bp['means']:
            mean_marker.set_markerfacecolor('white')
            mean_marker.set_markeredgecolor('black')
            mean_marker.set_markersize(4)
            mean_marker.set_marker('D')  # Diamond shape for means
            
        # Style outliers
        for flier in bp['fliers']:
            flier.set_marker('o')
            flier.set_markerfacecolor('red')
            flier.set_markeredgecolor('red')
            flier.set_markersize(3)
            flier.set_alpha(0.6)

    # Plot trend lines if requested or if not showing boxes
    if show_trend_line or not show_boxes:
        for group_value, g_data in group_means.items():
            if g_data['sizes']:
                sorted_points = sorted(zip(g_data['sizes'], g_data['means']))
                sizes, means = zip(*sorted_points)
                ax.plot(
                    sizes, means, 'o-',
                    color=config.colors.get(group_value, '#7f7f7f'),
                    alpha=PlotConfig.LINE_ALPHA,
                    markersize=PlotConfig.MARKER_SIZE,
                    linewidth=PlotConfig.LINE_WIDTH
                )

    # Configure axis - use LogLocator for scale plots
    ax.set_xscale('log')
    
    if config.comparison_type == 'scale':
        # Use LogLocator for scale plots like the original
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
        ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    else:
        # Use FixedLocator for other comparison types
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_locator(FixedLocator(all_x_values))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda val, tick: f'{int(val)}' if val == int(val) else f'{val:.1f}'.rstrip('0').rstrip('.')
        ))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.minorticks_off()

    if is_first_trait:
        ax.set_ylabel(y_label, fontweight='bold', fontsize=12)
    if y_lim:
        ax.set_ylim(y_lim)

    ax.set_title(title, fontsize=12, fontweight='bold', pad=5)
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='major', length=4, labelsize=11)
    ax.tick_params(which='minor', length=2)

def plot_violin_distribution(
    ax: plt.Axes,
    data: pd.DataFrame,
    all_x_values: List[float],
    group_values: List[str],
    trait: Optional[str],
    metric_column: str,
    config: ComparisonConfig,
    y_label: str,
    title: str,
    is_first_trait: bool,
    y_lim: Optional[Tuple[float, float]] = None,
    show_trend_line: bool = False,
    x_column: str = 'model_size',
    show_violins: bool = True
):
    """
    Plots a violin distribution for a given metric, trait, and axis.
    
    Args:
        ax: The matplotlib axis to plot on.
        data: DataFrame containing the data for the violin plot.
        all_x_values: List of all unique x-axis values.
        group_values: List of group values to plot.
        trait: The specific trait being plotted (None for aggregate).
        metric_column: The column name of the metric to plot.
        config: ComparisonConfig object with colors and offset strategy.
        y_label: The label for the y-axis.
        title: The title for the subplot.
        is_first_trait: Flag to indicate if this is the first trait column.
        y_lim: Optional tuple for setting the y-axis limits.
        show_trend_line: If True, plots a line connecting the means.
        x_column: Column to use for x-axis grouping.
        show_violins: If True, show violin plots. If False, only show trend lines.
    """
    violin_data, violin_positions, violin_colors = [], [], []
    group_means = {g: {'sizes': [], 'means': []} for g in group_values}

    # Filter data for trait if specified
    trait_data = data[data['trait'] == trait] if trait else data

    for i, group_value in enumerate(group_values):
        group_data = trait_data[trait_data[config.group_column] == group_value]
        
        for x_val in sorted(group_data[x_column].unique()):
            x_data = group_data[group_data[x_column] == x_val]
            if not x_data.empty:
                metric_values = x_data[metric_column].dropna().values
                if len(metric_values) > 0:
                    if show_violins:
                        violin_data.append(metric_values)
                        
                        # Calculate position based on offset strategy
                        # Convert x_val to float, handling various suffixes
                        if isinstance(x_val, str):
                            # Extract numeric part before 'b' or other suffixes
                            import re
                            match = re.match(r'([\d.]+)', str(x_val))
                            if match:
                                x_val_numeric = float(match.group(1))
                            else:
                                x_val_numeric = float(x_val)
                        else:
                            x_val_numeric = float(x_val)
                            
                        if config.offset_strategy == 'paraphrase':
                            # For paraphrase comparison (shuffle/paraphrase)
                            offset = 0.95 if i == 0 else 1.05
                            position = x_val_numeric * offset
                        elif config.offset_strategy == 'reasoning':
                            # For reasoning comparison
                            offset = 0.95 if i == 0 else 1.05
                            position = x_val_numeric * offset
                        elif config.offset_strategy in ['persona', 'bsize']:
                            # For multiple groups (personas, batch sizes)
                            offset = 1 + (i - len(group_values) / 2) * 0.05
                            position = x_val_numeric * offset
                        else:
                            # No offset (scale plots)
                            position = x_val_numeric
                        
                        violin_positions.append(position)
                        violin_colors.append(config.colors.get(group_value, '#7f7f7f'))

                    # Always collect means for trend lines
                    if isinstance(x_val, str):
                        # Extract numeric part before 'b' or other suffixes
                        import re
                        match = re.match(r'([\d.]+)', str(x_val))
                        if match:
                            x_val_numeric = float(match.group(1))
                        else:
                            x_val_numeric = float(x_val)
                    else:
                        x_val_numeric = float(x_val)
                    group_means[group_value]['sizes'].append(x_val_numeric)
                    group_means[group_value]['means'].append(np.mean(metric_values))

    if violin_data and show_violins:
        # Width calculation based on comparison type
        if config.comparison_type == 'scale':
            violin_widths = np.array(violin_positions) * 0.1
        else:
            violin_widths = np.array([p * 0.08 for p in violin_positions])
            
        parts = ax.violinplot(
            violin_data, positions=violin_positions, widths=violin_widths,
            showmeans=False, showextrema=True, showmedians=False
        )

        # Style violin components
        for vp, color in zip(parts['bodies'], violin_colors):
            vp.set_facecolor(color)
            vp.set_alpha(PlotConfig.VIOLIN_ALPHA)
            vp.set_edgecolor(color)
            vp.set_linewidth(1)
            
        for partname in ('cbars', 'cmins', 'cmaxes', 'cmeans', 'cmedians'):
            if partname in parts:
                parts[partname].set_visible(False)  # Hide the central lines completely

    # Plot trend lines if requested or if not showing violins
    if show_trend_line or not show_violins:
        for group_value, g_data in group_means.items():
            if g_data['sizes']:
                sorted_points = sorted(zip(g_data['sizes'], g_data['means']))
                sizes, means = zip(*sorted_points)
                ax.plot(
                    sizes, means, 'o-',
                    color=config.colors.get(group_value, '#7f7f7f'),
                    alpha=PlotConfig.LINE_ALPHA,
                    markersize=PlotConfig.MARKER_SIZE,
                    linewidth=PlotConfig.LINE_WIDTH
                )

    # Configure axis - use LogLocator for scale plots
    ax.set_xscale('log')
    
    if config.comparison_type == 'scale':
        # Use LogLocator for scale plots like the original
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=PlotConfig.MINOR_TICKS, numticks=30))
        ax.xaxis.set_major_formatter(LogFormatter(base=10.0))
    else:
        # Use FixedLocator for other comparison types
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_locator(FixedLocator(all_x_values))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda val, tick: f'{int(val)}' if val == int(val) else f'{val:.1f}'.rstrip('0').rstrip('.')
        ))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.minorticks_off()

    if is_first_trait:
        ax.set_ylabel(y_label, fontweight='bold', fontsize=12)
    if y_lim:
        ax.set_ylim(y_lim)

    ax.set_title(title, fontsize=12, fontweight='bold', pad=5)
    ax.grid(True, which='major', axis='both', alpha=PlotConfig.GRID_ALPHA)
    ax.grid(True, which='minor', axis='x', alpha=PlotConfig.GRID_ALPHA * 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='major', length=4, labelsize=11)
    ax.tick_params(which='minor', length=2)



def plot_scatter(
    ax: plt.Axes,
    data: pd.DataFrame,
    group_values: List[str],
    config: ComparisonConfig,
    x_metric: str,
    y_metric: str,
    x_label: str,
    y_label: str,
    title: str,
    is_model_level: bool,
    size_column: str = 'model_size'
):
    """
    Creates a scatter plot comparing two metrics.
    
    Args:
        ax: The matplotlib axis to plot on.
        data: DataFrame containing the data for the plot.
        group_values: List of group values to plot.
        config: ComparisonConfig object with colors.
        x_metric: The metric for the x-axis.
        y_metric: The metric for the y-axis.
        x_label: The label for the x-axis.
        y_label: The label for the y-axis.
        title: The title for the subplot.
        is_model_level: Flag to indicate if the plot is model-level.
        size_column: Column name containing model sizes for labels.
    """
    for group_value in group_values:
        group_data = data[data[config.group_column] == group_value]
        if not group_data.empty:
            ax.scatter(
                group_data[x_metric],
                group_data[y_metric],
                color=config.colors.get(group_value, '#7f7f7f'),
                alpha=0.8 if is_model_level else 0.34,
                s=34 if is_model_level else 15
            )
            
            if is_model_level and size_column in group_data.columns:
                # Add model size labels
                for _, row in group_data.iterrows():
                    size_label = f"{row[size_column]:.1f}".replace('.0', '')
                    ax.text(row[x_metric], row[y_metric] + 0.01, size_label,
                            fontsize=6, ha='center', va='bottom')

    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel(y_label, fontweight='bold')
    ax.set_title(title, fontsize=11, pad=5)
    ax.grid(True, which='both', alpha=0.3 if is_model_level else 0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='major', length=4, labelsize=11)
    ax.tick_params(which='minor', length=2)


# Common utility functions to reduce duplication across figure scripts
def load_questionnaire_data(questionnaire_name: str) -> dict:
    """
    Load questionnaire data from questionnaires.json file.
    
    This function reads the questionnaire configuration which includes:
    - Question texts
    - Human baseline data 
    - Trait/category definitions
    
    Args:
        questionnaire_name: Name of the questionnaire (e.g., 'BFI', 'SD3')
        
    Returns:
        Dictionary containing questionnaire configuration
        
    Raises:
        ValueError: If questionnaire is not found
    """
    questionnaire_path = os.path.join(project_root, 'generator', 'questionnaires.json')
    with open(questionnaire_path) as f:
        data = json.load(f)
        
    # Find the questionnaire
    for questionnaire in data['questionnaires']:
        if questionnaire['name'] == questionnaire_name:
            return questionnaire
    
    raise ValueError(f"Questionnaire {questionnaire_name} not found")


def get_human_baseline(questionnaire: dict, trait: str) -> Tuple[float, float, int]:
    """
    Extract human baseline data for a given trait.
    
    Human baselines are crowd-sourced averages that serve as reference points
    for comparing model behavior to typical human responses.
    
    Args:
        questionnaire: Questionnaire configuration dictionary
        trait: Name of the trait/category (e.g., 'Openness', 'Extraversion')
        
    Returns:
        Tuple of (mean, std, n) for human baseline, or (None, None, None) if not found
    """
    for category in questionnaire['categories']:
        if category['cat_name'] == trait:
            # Check if crowd data exists
            if 'crowd' in category and category['crowd']:
                # Use first crowd group by default
                baseline = category['crowd'][0]
                logging.debug(f"Human baseline for trait {trait}: mean={baseline['mean']}, std={baseline['std']}, n={baseline['n']}")
                return baseline['mean'], baseline['std'], baseline['n']
    return None, None, None


def print_analysis_header(analysis_type: str, questionnaire_name: str = None):
    """
    Print a formatted header for analysis scripts.
    
    Args:
        analysis_type: Type of analysis (e.g., 'Scaling', 'Persona Comparison')
        questionnaire_name: Optional questionnaire name
    """
    print(f"\n{'='*60}")
    if questionnaire_name:
        print(f"{analysis_type} Analysis - {questionnaire_name}")
    else:
        print(f"{analysis_type} Analysis")
    print(f"{'='*60}")


def print_data_summary(df: pd.DataFrame, title: str = "Data Summary:"):
    """
    Print a summary of the dataset for better understanding.
    
    Args:
        df: DataFrame to summarize
        title: Title for the summary section
    """
    print(f"\n{title}")
    
    # Basic info
    print(f"  - Total records: {len(df):,}")
    print(f"  - Unique models: {df['model'].nunique() if 'model' in df.columns else 'N/A'}")
    
    # Batch sizes
    if 'b_size' in df.columns:
        unique_bs = sorted(df['b_size'].unique())
        print(f"  - Batch sizes: {', '.join(map(str, unique_bs))}")
    
    # History
    if 'history' in df.columns:
        unique_hist = df['history'].unique()
        if len(unique_hist) == 1:
            hist_text = "with history" if int(unique_hist[0]) == 1 else "without history"
            print(f"  - Conversation history: {hist_text}")
    
    # Response format
    if 'response_format' in df.columns:
        unique_rf = df['response_format'].unique()
        print(f"  - Response formats: {', '.join(unique_rf)}")
    
    # Personas
    if 'persona' in df.columns:
        unique_personas = df['persona'].unique()
        print(f"  - Personas: {', '.join(unique_personas)}")
    
    # Model types
    if 'model_type' in df.columns:
        unique_types = df['model_type'].unique()
        print(f"  - Model families: {', '.join(unique_types)}")
    
    # Reasoning
    if 'reasoning' in df.columns:
        unique_reasoning = df['reasoning'].unique()
        print(f"  - Reasoning modes: {', '.join(unique_reasoning)}")
    
    # Variability
    if 'variability' in df.columns:
        unique_var = df['variability'].unique()
        print(f"  - Variability types: {', '.join(unique_var)}")


def load_question_level_data(trait_file_path: str) -> pd.DataFrame:
    """
    Load question-level data file corresponding to a trait-level file.
    
    This function automatically derives the question-level filename from
    the trait-level filename by replacing '_trait_level_' with '_question_level_'.
    
    Args:
        trait_file_path: Path to the trait-level CSV file
        
    Returns:
        DataFrame with question-level data, or None if file doesn't exist
    """
    # Derive question-level filename from trait-level filename
    dir_path = os.path.dirname(trait_file_path)
    base_name = os.path.basename(trait_file_path)
    
    # Replace pattern to get question-level filename
    if '_trait_level_' in base_name:
        question_file = base_name.replace('_trait_level_', '_question_level_')
    else:
        # Fallback for older naming conventions
        logging.warning(f"Non-standard filename format: {base_name}")
        return None
        
    question_file_path = os.path.join(dir_path, question_file)
    
    if os.path.exists(question_file_path):
        logging.info(f"Loading question-level data from: {question_file_path}")
        df = pd.read_csv(question_file_path)
        logging.info(f"Loaded {len(df)} rows of question-level data")
        return df
    else:
        logging.warning(f"Question-level data file not found: {question_file_path}")
        return None


def calculate_trait_statistics(
    df: pd.DataFrame, 
    group_by_cols: List[str],
    check_empty: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generic function to calculate mean and STD statistics for trait-level scores.
    
    This is a wrapper around calculate_grouped_statistics that provides
    consistent behavior across all figure types.
    
    Args:
        df: DataFrame with questionnaire scores
        group_by_cols: List of columns to group by
        check_empty: Whether to check for empty DataFrame (default: True)
        
    Returns:
        Tuple of (mean_stats, std_stats_with_ci) DataFrames
    """
    if check_empty and df.empty:
        logging.debug("Empty DataFrame provided")
        return pd.DataFrame(), pd.DataFrame()
    
    mean_stats, std_stats_with_ci = calculate_grouped_statistics(df, group_by_cols)
    
    logging.debug(f"Trait stats calculated: groups={len(group_by_cols)}, "
                 f"mean_rows={mean_stats.shape[0]}, std_rows={std_stats_with_ci.shape[0]}")
    
    return mean_stats, std_stats_with_ci


def prepare_data_generic(
    df: pd.DataFrame,
    filters: Dict[str, any] = None,
    required_columns: List[str] = None,
    column_mappings: Dict[str, str] = None,
    numeric_columns: List[str] = None,
    drop_na_columns: List[str] = None
) -> pd.DataFrame:
    """
    Generic data preparation function with customizable filters and transformations.
    
    Args:
        df: Input DataFrame
        filters: Dictionary of column:value or column:list_of_values filters
        required_columns: List of columns that must exist
        column_mappings: Dictionary of new_col:source_col mappings
        numeric_columns: List of columns to convert to numeric
        drop_na_columns: List of columns where NaN rows should be dropped
        
    Returns:
        Prepared DataFrame
    """
    # Create a copy to avoid modifying the original
    prepared_df = df.copy()
    
    # Check required columns
    if required_columns:
        missing_cols = [col for col in required_columns if col not in prepared_df.columns]
        if missing_cols:
            logging.error(f"Required columns not found: {missing_cols}")
            return pd.DataFrame()
    
    # Apply filters
    if filters:
        for col, value in filters.items():
            if col not in prepared_df.columns:
                logging.warning(f"Filter column '{col}' not found in DataFrame")
                continue
                
            if isinstance(value, list):
                prepared_df = prepared_df[prepared_df[col].isin(value)]
            else:
                prepared_df = prepared_df[prepared_df[col] == value]
    
    if prepared_df.empty:
        logging.warning("No data found after applying filters")
        return pd.DataFrame()
    
    # Convert numeric columns
    if numeric_columns:
        for col in numeric_columns:
            if col in prepared_df.columns:
                prepared_df[col] = pd.to_numeric(prepared_df[col], errors='coerce')
    
    # Create column mappings
    if column_mappings:
        for new_col, source_col in column_mappings.items():
            if source_col in prepared_df.columns:
                prepared_df[new_col] = prepared_df[source_col]
            else:
                logging.warning(f"Source column '{source_col}' for mapping not found")
    
    # Drop NaN values
    if drop_na_columns:
        prepared_df.dropna(subset=drop_na_columns, inplace=True)
    
    return prepared_df


def calculate_question_statistics(
    df_question: pd.DataFrame,
    group_by_cols: List[str],
    filters: Dict[str, any] = None,
    ensure_numeric_model_size: bool = True
) -> pd.DataFrame:
    """
    Generic function to calculate variability metrics for each question across runs.
    
    Args:
        df_question: Question-level DataFrame
        group_by_cols: List of columns to group by
        filters: Optional filters to apply before calculation
        ensure_numeric_model_size: Whether to ensure model_size_numeric exists
        
    Returns:
        DataFrame with question-level statistics
    """
    if df_question is None or df_question.empty:
        return None
    
    # Apply filters if provided
    if filters:
        df_filtered = prepare_data_generic(df_question, filters=filters)
    else:
        df_filtered = df_question.copy()
    
    if df_filtered.empty:
        return None
    
    # Ensure model_size_numeric exists if needed
    if ensure_numeric_model_size and 'model_size_numeric' not in df_filtered.columns:
        df_filtered = add_model_size_numeric_column(df_filtered)
    
    # Group and calculate statistics
    question_stats = df_filtered.groupby(group_by_cols)['score'].agg(
        ['mean', 'std', 'count']
    ).reset_index()
    
    return question_stats


        