import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
import argparse
import sys
import os

# Set up the plotting style
plt.style.use('default')
sns.set_style("whitegrid")

def get_display_name(model_name):
    """Convert model filename to display name for legend."""
    if 'ORM' in model_name:
        return 'ORM'
    elif 'Step_Label' in model_name:
        return 'Step PRM'
    elif 'Implicit' in model_name:
        return 'Implicit-PRM'
    else: # TODO: make the handling here a little better
        return model_name

def generate_color_palette(model_names):
    """Generate a dynamic color palette based on the number of models."""
    # Highly distinguishable color palette designed for maximum visual separation
    base_colors = [
        '#E31A1C',  # Bright Red
        '#1F78B4',  # Bright Blue  
        '#33A02C',  # Bright Green
        '#FF7F00',  # Bright Orange
        '#6A3D9A',  # Bright Purple
        '#FFD700',  # Gold
        '#A6CEE3',  # Light Blue
        '#B2DF8A',  # Light Green
        '#FDBF6F',  # Light Orange
        '#CAB2D6',  # Light Purple
        '#FB9A99',  # Light Red
        '#B15928',  # Brown
        '#FF1493',  # Deep Pink
        '#00CED1',  # Dark Turquoise
        '#32CD32',  # Lime Green
        '#FF4500',  # Red Orange
        '#8A2BE2',  # Blue Violet
        '#DC143C',  # Crimson
        '#4169E1',  # Royal Blue
        '#228B22'   # Forest Green
    ]
    
    # If we have more models than base colors, generate additional colors
    if len(model_names) > len(base_colors):
        import matplotlib.cm as cm
        import numpy as np
        # Use Set3 colormap which is designed for categorical data with good distinction
        colormap = cm.get_cmap('Set3')
        num_additional = len(model_names) - len(base_colors)
        additional_colors = [colormap(i / max(num_additional, 1)) for i in range(num_additional)]
        # Convert to hex
        additional_colors = ['#%02x%02x%02x' % tuple(int(255*c) for c in color[:3]) for color in additional_colors]
        base_colors.extend(additional_colors)
    
    # Create mapping from model names to colors
    # Use the order of model_names directly instead of sorting
    color_mapping = {}
    for i, model_name in enumerate(model_names):
        color_mapping[model_name] = base_colors[i % len(base_colors)]
    
    return color_mapping

# Legacy custom colors for backward compatibility with hardcoded data
legacy_custom_colors = {
    'Traj Loss': '#FF6B6B',      # Red
    'Mixed Loss': '#4ECDC4',     # Teal
    'Active PRM': '#45B7D1',     # Sky Blue
    'Ours': '#45B7D1',           # Sky Blue (same as Active PRM)
    'Lightman': '#FFA500',       # Orange (more distinct from other colors)
    'Vanilla PRM': '#9B59B6',    # Purple (very distinct from orange)
    'Untrained': '#95A5A6',      # Gray
    'Pass@k': '#2ECC71',         # Green
    'Pass K': '#2ECC71',         # Green (same as Pass@k)
    'Vanilla 30k': '#E74C3C'     # Dark Red
}

# Data from different datasets

aimo_data = {
    
    # 'Traj Loss': {1: (0.507, 0.002), 2: (0.527, 0.002), 4: (0.535, 0.002), 8: (0.539, 0.002), 16: (0.545, 0.002), 32: (0.552, 0.002), 64: (0.561, 0.002), 128: (0.567, 0.002), 256: (0.567, 0.002), 512: (0.548, 0.001), 1024: (0.548, 0.001)},
    # 'Mixed Loss': {1: (0.507, 0.002), 2: (0.531, 0.002), 4: (0.542, 0.002), 8: (0.545, 0.002), 16: (0.551, 0.002), 32: (0.56, 0.002), 64: (0.575, 0.002), 128: (0.589, 0.002), 256: (0.595, 0.001), 512: (0.591, 0.001), 1024: (0.591, 0.001)},
    'Active PRM': {1: (0.507, 0.002), 2: (0.523, 0.002), 4: (0.525, 0.002), 8: (0.523, 0.002), 16: (0.525, 0.002), 32: (0.529, 0.002), 64: (0.534, 0.002), 128: (0.539, 0.002), 256: (0.54, 0.001), 512: (0.53, 0.001), 1024: (0.53, 0.001)},
    'Lightman': {1: (0.507, 0.002), 2: (0.525, 0.002), 4: (0.526, 0.002), 8: (0.525, 0.002), 16: (0.529, 0.002), 32: (0.538, 0.002), 64: (0.548, 0.002), 128: (0.553, 0.002), 256: (0.559, 0.002), 512: (0.547, 0.001), 1024: (0.547, 0.001)},
    # 'Vanilla PRM': {1: (0.507, 0.002), 2: (0.532, 0.002), 4: (0.538, 0.002), 8: (0.54, 0.002), 16: (0.545, 0.002), 32: (0.551, 0.002), 64: (0.564, 0.002), 128: (0.576, 0.002), 256: (0.587, 0.002), 512: (0.59, 0.001), 1024: (0.59, 0.001)},
    # 'Untrained': {1: (0.507, 0.002), 2: (0.512, 0.002), 4: (0.512, 0.002), 8: (0.506, 0.002), 16: (0.501, 0.002), 32: (0.494, 0.002), 64: (0.489, 0.002), 128: (0.483, 0.002), 256: (0.47, 0.002), 512: (0.462, 0.001), 1024: (0.462, 0.001)},
    'Vanilla 30k' : {1: (0.508, 0.002), 2: (0.523, 0.002), 4: (0.528, 0.002), 8: (0.532, 0.002), 16: (0.533, 0.002), 32: (0.543, 0.002), 64: (0.554, 0.002), 128: (0.569, 0.001), 256: (0.578, 0.0), 512: (0.578, 0.0), 1024: (0.578, 0.0)},
    # 'Pass@k': {1: (0.446,0), 2: (0.59, 0), 4: (0.669, 0), 8: (0.771, 0), 16: (0.807,0), 32: (0.843, 0), 64: (0.904, 0), 128: (0.94, 0), 256: (0.964, 0), 512: (0.988, 0), 1024: (0.988, 0)},
}



aime_2024_data = {
    # 'Traj Loss': {1: (0.121, 0.002), 2: (0.131, 0.002), 4: (0.133, 0.002), 8: (0.142, 0.002), 16: (0.146, 0.002), 32: (0.152, 0.002), 64: (0.158, 0.002), 128: (0.162, 0.002), 256: (0.167, 0.0), 512: (0.167, 0.0), 1024: (0.167, 0.0)},
    # 'Mixed Loss': {1: (0.121, 0.002), 2: (0.132, 0.002), 4: (0.135, 0.002), 8: (0.141, 0.003), 16: (0.142, 0.002), 32: (0.142, 0.002), 64: (0.153, 0.002), 128: (0.173, 0.002), 256: (0.2, 0.0), 512: (0.2, 0.0), 1024: (0.2, 0.0)},
    'Ours': {1: (0.121, 0.002), 2: (0.13, 0.002), 4: (0.132, 0.002), 8: (0.141, 0.002), 16: (0.143, 0.002), 32: (0.144, 0.002), 64: (0.147, 0.002), 128: (0.164, 0.002), 256: (0.2, 0.0), 512: (0.2, 0.0), 1024: (0.2, 0.0)},
    'Lightman': {1: (0.121, 0.002), 2: (0.133, 0.002), 4: (0.138, 0.002), 8: (0.147, 0.003), 16: (0.149, 0.002), 32: (0.15, 0.002), 64: (0.148, 0.002), 128: (0.133, 0.002), 256: (0.1, 0.0), 512: (0.1, 0.0), 1024: (0.1, 0.0)},
    # 'Vanilla PRM': {1: (0.121, 0.002), 2: (0.136, 0.003), 4: (0.141, 0.002), 8: (0.153, 0.003), 16: (0.156, 0.002), 32: (0.159, 0.002), 64: (0.168, 0.002), 128: (0.179, 0.002), 256: (0.2, 0.0), 512: (0.2, 0.0), 1024: (0.2, 0.0)},
    # 'Untrained': {1: (0.121, 0.002), 2: (0.126, 0.002), 4: (0.125, 0.002), 8: (0.131, 0.002), 16: (0.142, 0.002), 32: (0.144, 0.002), 64: (0.151, 0.002), 128: (0.155, 0.002), 256: (0.133, 0.0), 512: (0.133, 0.0), 1024: (0.133, 0.0)},
    'Vanilla 30k' : {1: (0.121, 0.002), 2: (0.135, 0.002), 4: (0.138, 0.002), 8: (0.148, 0.002), 16: (0.152, 0.002), 32: (0.156, 0.002), 64: (0.163, 0.002), 128: (0.172, 0.002), 256: (0.2, 0.0), 512: (0.2, 0.0), 1024: (0.2, 0.0)},
    # 'Pass@k': {1: (0.167, 0), 2: (0.233, 0), 4: (0.267, 0), 8: (0.333, 0), 16: (0.4, 0), 32: (0.467, 0), 64: (0.6, 0), 128: (0.633, 0), 256: (0.633, 0), 512: (0.767, 0), 1024: (0.767, 0)}
}

aime_2025_data = {
    # "Traj Loss": {1: (0.108, 0.003), 2: (0.11, 0.004), 4: (0.114, 0.003), 8: (0.114, 0.003), 16: (0.124, 0.003), 32: (0.134, 0.004), 64: (0.14, 0.003), 128: (0.151, 0.004), 256: (0.156, 0.004), 512: (0.168, 0.004), 1024: (0.164, 0.004)},
    # 'Mixed Loss': {1: (0.108, 0.003), 2: (0.114, 0.004), 4: (0.117, 0.003), 8: (0.118, 0.003), 16: (0.131, 0.004), 32: (0.146, 0.004), 64: (0.161, 0.004), 128: (0.183, 0.004), 256: (0.206, 0.004), 512: (0.221, 0.004), 1024: (0.206, 0.004)},
    'Ours': {1: (0.108, 0.003), 2: (0.112, 0.004), 4: (0.114, 0.003), 8: (0.117, 0.003), 16: (0.126, 0.004), 32: (0.137, 0.004), 64: (0.148, 0.004), 128: (0.165, 0.004), 256: (0.175, 0.003), 512: (0.185, 0.003), 1024: (0.185, 0.002)} ,
    'Lightman': {1: (0.108, 0.003), 2: (0.118, 0.003), 4: (0.125, 0.003), 8: (0.127, 0.003), 16: (0.134, 0.004), 32: (0.143, 0.004), 64: (0.161, 0.004), 128: (0.186, 0.004), 256: (0.21, 0.003), 512: (0.232, 0.003), 1024: (0.232, 0.002) } ,
    # 'Vanilla PRM': {1: (0.108, 0.003), 2: (0.12, 0.003), 4: (0.132, 0.003), 8: (0.136, 0.003), 16: (0.141, 0.003), 32: (0.153, 0.004), 64: (0.174, 0.004), 128: (0.192, 0.004), 256: (0.208, 0.004), 512: (0.221, 0.004), 1024: (0.215, 0.002)} ,
    # 'Untrained': {1: (0.108, 0.003), 2: (0.103, 0.003), 4: (0.098, 0.003), 8: (0.1, 0.003), 16: (0.108, 0.003), 32: (0.109, 0.004), 64: (0.104, 0.004), 128: (0.107, 0.003), 256: (0.102, 0.003), 512: (0.095, 0.002), 1024: (0.102, 0.001)} ,
    'Vanilla 30k' : {1: (0.105, 0.003), 2: (0.118, 0.003), 4: (0.13, 0.003), 8: (0.138, 0.003), 16: (0.145, 0.003), 32: (0.158, 0.002), 64: (0.168, 0.002), 128: (0.18, 0.002), 256: (0.167, 0.0), 512: (0.167, 0.0), 1024: (0.167, 0.0)},
    # 'Pass K' : {1: (0.1, 0), 2: (0.133, 0), 4: (0.233, 0), 8: (0.333, 0), 16: (0.4, 0), 32: (0.467, 0), 64: (0.567, 0), 128: (0.6, 0), 256: (0.633, 0), 512: (0.667, 0)}
}


math_500_data = {
    # 'Traj Loss': {1: (0.841, 0.001), 2: (0.849, 0.001), 4: (0.85, 0.001), 8: (0.85, 0.0), 16: (0.851, 0.0), 32: (0.851, 0.0), 64: (0.85, 0.0), 128: (0.85, 0.0), 256: (0.85, 0.0)},
    # 'Mixed Loss': {1: (0.841, 0.001), 2: (0.85, 0.001), 4: (0.852, 0.0), 8: (0.854, 0.0), 16: (0.854, 0.0), 32: (0.854, 0.0), 64: (0.856, 0.0), 128: (0.857, 0.0), 256: (0.857, 0.0)},
    'Ours': {1: (0.841, 0.001), 2: (0.849, 0.001), 4: (0.851, 0.0), 8: (0.851, 0.0), 16: (0.853, 0.0), 32: (0.853, 0.0), 64: (0.853, 0.0), 128: (0.854, 0.0), 256: (0.854, 0.0)},
    'Lightman': {1: (0.841, 0.001), 2: (0.85, 0.001), 4: (0.852, 0.001), 8: (0.852, 0.0), 16: (0.855, 0.0), 32: (0.856, 0.0), 64: (0.856, 0.0), 128: (0.856, 0.0), 256: (0.856, 0.0)},
    # 'Vanilla PRM': {1: (0.841, 0.001), 2: (0.852, 0.001), 4: (0.855, 0.0), 8: (0.856, 0.0), 16: (0.858, 0.0), 32: (0.858, 0.0), 64: (0.857, 0.0), 128: (0.857, 0.0), 256: (0.857, 0.0)},
    # 'Untrained': {1: (0.841, 0.001), 2: (0.844, 0.001), 4: (0.842, 0.001), 8: (0.839, 0.001), 16: (0.838, 0.001), 32: (0.837, 0.0), 64: (0.834, 0.0), 128: (0.835, 0.0), 256: (0.834, 0.0)},
    'Vanilla 30k' : {1: (0.841, 0.001), 2: (0.851, 0.001), 4: (0.853, 0.0), 8: (0.855, 0.0), 16: (0.857, 0.0), 32: (0.858, 0.0), 64: (0.858, 0.0), 128: (0.858, 0.0), 256: (0.859, 0.0), 512: (0.859, 0.0), 1024: (0.859, 0.0)},
    # 'Pass@k': {1: (0.84, 0), 2: (0.868, 0), 4: (0.902, 0), 8: (0.928, 0), 16: (0.936, 0), 32: (0.962, 0), 64: (0.968, 0), 128: (0.974, 0), 256: (0.98, 0)}
}

# Group all datasets with their names (hardcoded data)
hardcoded_datasets = [
    ('AIMO', aimo_data),
    ('AIME 2024', aime_2024_data),
    ('AIME 2025', aime_2025_data),
    ('MATH 500', math_500_data)
]

def load_model_json_files(json_file_paths):
    """Load data from multiple model JSON files and aggregate by benchmark.
    
    Preserves the order of json_file_paths for deterministic color mapping.
    """
    # Structure: {benchmark_name: {model_name: {n: (mean, variance)}}}
    aggregated_data = {}
    # Track the order of model names as they appear in json_file_paths
    model_order = []
    
    for json_file_path in json_file_paths:
        # Extract model name from filename
        filename = os.path.basename(json_file_path)
        if filename.endswith('.json'):
            model_name = filename[:-5]  # Remove .json extension
        else:
            model_name = filename
        
        # Track model order
        if model_name not in model_order:
            model_order.append(model_name)
        
        try:
            with open(json_file_path, 'r') as f:
                model_data = json.load(f)
        except FileNotFoundError:
            print(f"Warning: JSON file {json_file_path} not found", file=sys.stderr)
            continue
        except json.JSONDecodeError:
            print(f"Warning: Invalid JSON format in {json_file_path}", file=sys.stderr)
            continue
        
        # Process each benchmark in this model's data
        # Expected format: {"benchmark_name": {"n": [mean, variance]}}
        for benchmark_name, benchmark_data in model_data.items():
            if benchmark_name not in aggregated_data:
                aggregated_data[benchmark_name] = {}
            
            # Use display name instead of raw model name
            display_name = get_display_name(model_name)
            
            if display_name not in aggregated_data[benchmark_name]:
                aggregated_data[benchmark_name][display_name] = {}
            
            # Convert performance data to tuples format
            for n_str, performance_list in benchmark_data.items():
                n = int(n_str)
                if isinstance(performance_list, list) and len(performance_list) >= 2:
                    mean, variance = performance_list[0], performance_list[1]
                    aggregated_data[benchmark_name][display_name][n] = (mean, variance)
                else:
                    # Fallback for unexpected format
                    aggregated_data[benchmark_name][display_name][n] = (performance_list, 0.0)
    
    # Convert to list of (display_name, data) tuples
    datasets = []
    for benchmark_name, benchmark_data in aggregated_data.items():
        # Clean up benchmark name for display
        display_name = benchmark_name.replace('_', ' ').title()
        if 'aimo' in benchmark_name.lower():
            display_name = 'AIMO'
        elif 'aime' in benchmark_name.lower():
            if '2024' in benchmark_name:
                display_name = 'AIME 2024'
            elif '2025' in benchmark_name:
                display_name = 'AIME 2025'
        elif 'math_500' in benchmark_name.lower():
            display_name = 'MATH 500'
        elif 'numinamath' in benchmark_name.lower():
            display_name = 'NuminaMath CoT'
        
        datasets.append((display_name, benchmark_data))
    
    # Convert model_order to display names for color mapping
    display_model_order = [get_display_name(m) for m in model_order]
    # Remove duplicates while preserving order
    seen = set()
    unique_display_model_order = []
    for name in display_model_order:
        if name not in seen:
            seen.add(name)
            unique_display_model_order.append(name)
    
    # Return datasets and display_model_order for deterministic color mapping
    return datasets, unique_display_model_order

def process_data(raw_data):
    """Extract mean and std values from data tuples."""
    processed = {}
    for method, values in raw_data.items():
        processed[method] = {}
        for k, v in values.items():
            # Extract mean and std from tuple
            if isinstance(v, tuple) and len(v) == 2:
                processed[method][k] = {'mean': v[0], 'std': v[1]}
            else:
                # Handle legacy data format if any
                mean_val = v[0] if isinstance(v, list) else v
                processed[method][k] = {'mean': mean_val, 'std': 0.0}
    return processed

def create_subplot(ax, dataset_name, data, global_color_mapping=None):
    """Create a subplot for a single dataset with error bars."""
    
    # Convert data to long format for seaborn
    plot_data = []
    for method, values in data.items():
        for n_samples, performance_dict in values.items():
            plot_data.append({
                'Method': method,
                'Number of Samples': n_samples,
                'Performance Score': performance_dict['mean'],
                'Std Dev': performance_dict['std']
            })
    
    df = pd.DataFrame(plot_data)
    
    # Use global color mapping if provided, otherwise create local mapping
    methods_in_data = df['Method'].unique()
    
    if global_color_mapping:
        color_mapping = global_color_mapping
        # If global_color_mapping is provided and is not legacy colors, treat as JSON data
        is_json_data = (global_color_mapping is not legacy_custom_colors)
    else:
        # Check if this looks like JSON data (contains underscores) or hardcoded data
        is_json_data = any('_' in method for method in methods_in_data)
        
        if is_json_data:
            # Use dynamic color palette for JSON data
            color_mapping = generate_color_palette(methods_in_data)
        else:
            # Use legacy colors for hardcoded data
            color_mapping = legacy_custom_colors
    
    # Define different line styles and markers for additional distinction
    line_styles = ['-', '--', '-.', ':']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    # Plot each method separately with unique style
    for i, method in enumerate(sorted(methods_in_data)):
        method_data = df[df['Method'] == method].sort_values('Number of Samples')
        
        if is_json_data:
            color = color_mapping[method]
        else:
            color = legacy_custom_colors.get(method, '#000000')
        
        line_style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        
        ax.plot(method_data['Number of Samples'], 
                method_data['Performance Score'],
                color=color,
                linestyle=line_style,
                marker=marker,
                linewidth=2.5,
                markersize=8,
                label=method,
                markerfacecolor='white',
                markeredgecolor=color,
                markeredgewidth=2)
    
    # Add error bands manually for better control
    methods = df['Method'].unique()
    
    for method in methods:
        method_data = df[df['Method'] == method].sort_values('Number of Samples')
        x_vals = method_data['Number of Samples']
        y_vals = method_data['Performance Score']
        y_err = method_data['Std Dev']
        
        # Get the color for this method (dynamic or legacy)
        if is_json_data:
            line_color = color_mapping.get(method, '#000000')
        else:
            line_color = legacy_custom_colors.get(method, '#000000')
        
        # Add error bands (shadows) with matching color
        # ax.fill_between(x_vals, 
        #                y_vals - y_err, 
        #                y_vals + y_err, 
        #                alpha=0.2, 
        #                color=line_color)
    
    # Customize the subplot
    ax.set_xlabel('Number of Samples', fontsize=25, fontweight='bold')
    ax.set_ylabel('Performance Score', fontsize=25, fontweight='bold')
    ax.set_title(f'{dataset_name}', fontsize=25, fontweight='bold', pad=10)
    # Set tick label sizes explicitly
    # for label in ax.get_xticklabels():
    #     label.set_fontsize(14)
    # for label in ax.get_yticklabels():
    #     label.set_fontsize(14)
    
    # Set x-axis to log scale for better visualization
    ax.set_xscale('log')
    
    # Get all x values to set ticks properly
    all_x_values = sorted(set(df['Number of Samples']))
    ax.set_xticks(all_x_values)
    ax.set_xticklabels(all_x_values, rotation=45, ha='right')

    # Calculate appropriate y-axis limits considering error bars
    y_min = (df['Performance Score'] - df['Std Dev']).min() - 0.02
    y_max = (df['Performance Score'] + df['Std Dev']).max() + 0.02
    ax.set_ylim(y_min, y_max)

    # Customize tick parameters
    ax.tick_params(axis='both', which='major', labelsize=18)
    
    # Improve grid
    ax.grid(True, alpha=0.3)
    
    return df  # Return the dataframe for performance summary

def create_grid_plot(datasets, file_name, plot_name, model_order=None):
    """Create a grid of subplots for all datasets.
    
    Args:
        datasets: List of (dataset_name, data) tuples
        file_name: Output filename
        plot_name: Title for the overall plot
        model_order: Optional list specifying the order of models for color mapping
    """
    import math
    
    num_datasets = len(datasets)
    if num_datasets == 0:
        return None
    
    # Calculate grid dimensions
    if num_datasets == 1:
        rows, cols = 1, 1
    elif num_datasets == 2:
        rows, cols = 1, 2
    elif num_datasets == 3:
        rows, cols = 2, 2  # Use 2x2 for 3 plots to maintain aspect ratio
    elif num_datasets == 4:
        rows, cols = 2, 2
    else:
        cols = math.ceil(math.sqrt(num_datasets))
        rows = math.ceil(num_datasets / cols)
    
    # Create figure with subplots — extra width/height avoids label overlap
    fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 7*rows))
    
    # Handle single subplot case
    if num_datasets == 1:
        axes = [axes]
    elif rows == 1 or cols == 1:
        # Convert to list for consistent indexing
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    # Collect all methods across datasets for consistent color mapping
    all_methods = set()
    for dataset_name, raw_data in datasets:
        processed_data = process_data(raw_data)
        for method in processed_data.keys():
            all_methods.add(method)
    
    # Create global color mapping
    # Use model_order if provided (from JSON files), otherwise sort alphabetically
    if model_order is not None:
        # Filter model_order to only include methods that exist in all_methods
        all_methods_list = [m for m in model_order if m in all_methods]
        # Add any methods not in model_order (shouldn't happen, but just in case)
        for method in all_methods:
            if method not in all_methods_list:
                all_methods_list.append(method)
        # If model_order is provided, we're using JSON data
        is_json_data = True
    else:
        all_methods_list = sorted(list(all_methods))
        # Check if this looks like JSON data (contains underscores) or hardcoded data
        is_json_data = any('_' in method for method in all_methods_list)
    
    if is_json_data:
        global_color_mapping = generate_color_palette(all_methods_list)
    else:
        global_color_mapping = legacy_custom_colors
    
    # Store dataframes for performance summary
    all_dataframes = {}
    
    # Create subplots
    for i, (dataset_name, raw_data) in enumerate(datasets):
        processed_data = process_data(raw_data)
        df = create_subplot(axes[i], dataset_name, processed_data, global_color_mapping)
        all_dataframes[dataset_name] = df
    
    # Hide any unused subplots
    for i in range(num_datasets, len(axes)):
        axes[i].set_visible(False)
    
    # Create a single legend outside the subplots
    # Get handles and labels from the first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    
    # Ensure "Ours" is always first in the legend
    if "Ours" in labels:
        ours_idx = labels.index("Ours")
        # Move "Ours" to the front
        labels = ["Ours"] + [l for i, l in enumerate(labels) if i != ours_idx]
        handles = [handles[ours_idx]] + [h for i, h in enumerate(handles) if i != ours_idx]

    # Create filename with only model names
    model_names_sorted = sorted(all_methods)
    model_names_str = "_vs_".join([name.replace(" ", "_").replace("/", "_") for name in model_names_sorted])

    # Use plot_name if provided, otherwise use file_name
    title = plot_name if plot_name else file_name
    if title:
        fig.suptitle(title, fontsize=48, fontweight='bold')

    # Lay out subplots first so we know where space is
    fig.tight_layout(rect=[0, 0.08, 1, 0.95], h_pad=4.0, w_pad=4.0)

    # Place legend horizontally below all subplots so it never overlaps them
    fig.legend(handles, labels,
               bbox_to_anchor=(0.5, -0.10),
               loc='lower center',
               ncol=len(labels),
               fontsize=24,
               frameon=True,
               fancybox=True,
               shadow=True,
               title='Method',
               title_fontsize=24,
               labelspacing=0.8,
               borderpad=0.8,
               handlelength=2.0,
               handletextpad=0.6,
               columnspacing=1.5)
    
    # Save the plot
    if not file_name:
        output_path = f'/u/bjb3az/active_prm/{model_names_str}_grid_comparison.png'
    else:
        output_path = file_name
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
    
    print(f"Grid plot saved as '{output_path}'")
    
    # Performance summary for all datasets
    print(f"\nPerformance Summary Across All Datasets:")
    print("=" * 60)
    for dataset_name, df in all_dataframes.items():
        print(f"\n{dataset_name}:")
        for method in df['Method'].unique():
            method_data = df[df['Method'] == method]
            max_idx = method_data['Performance Score'].idxmax()
            max_perf = method_data.loc[max_idx, 'Performance Score']
            max_std = method_data.loc[max_idx, 'Std Dev']
            best_n = method_data.loc[max_idx, 'Number of Samples']
            print(f"  {method:12s}: Best = {max_perf:.3f} ± {max_std:.3f} at N={best_n}")
    
    return output_path

def main():
    """Main function with argument parsing and data processing."""
    parser = argparse.ArgumentParser(
        description="Generate performance comparison plots from model JSON files or hardcoded data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python graph.py                                    # Use hardcoded data
  python graph.py model1.json model2.json model3.json # Use model JSON files
  python graph.py *.json                             # Use all JSON files in directory
        """
    )
    
    parser.add_argument('--json_files', nargs='*', 
                       help='Model JSON files created by outputs.py (if not specified, uses hardcoded data)')
    parser.add_argument("--file_name", default="", help="file name")
    parser.add_argument("--plot_name", default="", help="title for the overall plot")
    args = parser.parse_args()
    
    # Determine data source
    model_order = None
    if args.json_files:
        print(f"Loading data from {len(args.json_files)} model JSON files:")
        for file in args.json_files:
            print(f"  - {file}")
        datasets, model_order = load_model_json_files(args.json_files)
        if not datasets:
            print("No valid data found in JSON files. Exiting.")
            sys.exit(1)
    else:
        print("No JSON files specified. Using hardcoded data...")
        datasets = hardcoded_datasets
    
    # Main execution: create grid plot with all datasets
    print("Creating performance comparison grid plot for all datasets...\n")
    
    output_file = create_grid_plot(datasets, args.file_name, args.plot_name, model_order)
    if output_file:
        print(f"\nGrid plot completed! Saved file: {output_file}")
    else:
        print("No data available to plot.")

if __name__ == "__main__":
    main()
