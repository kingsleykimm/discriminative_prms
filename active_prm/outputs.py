#!/usr/bin/env python3
"""
Script to parse formatted outputs and create JSON objects.

Expected input format: Lines containing file paths and results like:
Processing /path/to/model/benchmark_rollouts_*.pkl...
Score type: {score_type}, Temperature: ...
  Processing n=X...
    Result: (mean, variance)
Info {n1: (mean1, var1), n2: (mean2, var2), ...}

Output JSON structure (saved to {model_name}_{score_type}.json):
{
    "benchmark_name": {
        n: [mean, variance],
        ...
    },
    ...
}
"""

import re
import json
import sys
import argparse
import os
from typing import Dict, Any, Tuple, List
import ast


def extract_model_name(file_path: str) -> str:
    """Extract model name from file path (directory containing the pkl file)."""
    # Split path and get the directory containing the pkl file
    path_parts = file_path.strip().split('/')
    # Find the directory name just before the pkl file
    for i, part in enumerate(path_parts):
        if part.endswith('.pkl'):
            if i > 0:
                model_name = path_parts[i-1]
                # Check if the pkl file contains 'min' and add suffix if so
                if 'min' in part:
                    model_name += '_min'
                elif 'norm' in part:
                    model_name += '_norm'
                elif 'sum_norm' in part:
                    model_name += '_sum_norm'
                return model_name
    # Fallback: try to find bestofn subdirectory
    for i, part in enumerate(path_parts):
        if part == 'bestofn' and i + 1 < len(path_parts):
            model_name = path_parts[i+1]
            # Check if any pkl file in the path contains 'min' for this fallback case
            for j in range(i+2, len(path_parts)):
                if path_parts[j].endswith('.pkl') and 'min' in path_parts[j]:
                    model_name += '_min'
                    break
                elif path_parts[j].endswith('pkl') and 'norm' in path_parts[j]:
                    model_name += '_norm'
                    break
            return model_name
    return "unknown_model"


def extract_benchmark_name(file_path: str) -> str:
    """Extract benchmark name from pkl filename (everything before 'rollouts')."""
    # Get just the filename
    filename = file_path.strip().split('/')[-1]
    # Remove .pkl extension
    filename = filename.replace('.pkl', '')
    
    # Find everything before 'rollouts'
    if 'rollouts' in filename:
        benchmark = filename.split('rollouts')[0]
        # Remove trailing underscore if present
        benchmark = benchmark.rstrip('_')
        return benchmark
    
    # Fallback: return filename without extension
    return filename


def extract_score_type(line: str) -> str:
    """Extract score type from 'Score type: {type}, ...' line."""
    # Pattern to match "Score type: word"
    pattern = r'Score type:\s*(\w+)'
    match = re.search(pattern, line)
    if match:
        return match.group(1)
    return None


def parse_numpy_tuple(tuple_str: str) -> Tuple[float, float]:
    """Parse numpy tuple string like '(np.float64(0.123), np.float64(0.002))' to (float, float)."""
    # Extract float values from numpy.float64() calls
    float_pattern = r'np\.float64\(([\d.]+)\)'
    matches = re.findall(float_pattern, tuple_str)
    
    if len(matches) >= 2:
        return (float(matches[0]), float(matches[1]))
    
    # Fallback: try to find any decimal numbers
    number_pattern = r'\b\d+\.?\d*\b'
    numbers = re.findall(number_pattern, tuple_str)
    if len(numbers) >= 2:
        try:
            return (float(numbers[0]), float(numbers[1]))
        except ValueError:
            pass
    
    return (0.0, 0.0)


def parse_info_line(info_line: str) -> Dict[int, List[float]]:
    """Parse the Info line containing the complete results dictionary."""
    results = {}
    
    # Extract the dictionary part after "Info "
    dict_start = info_line.find('{')
    if dict_start == -1:
        return results
    
    dict_str = info_line[dict_start:]
    
    # Find all n: (mean, var) patterns - handle nested parentheses
    pattern = r'(\d+):\s*\((np\.float64\([^)]+\),\s*np\.float64\([^)]+\))\)'
    matches = re.findall(pattern, dict_str)
    
    for n_str, tuple_content in matches:
        n = int(n_str)
        # Parse the tuple content
        tuple_str = f'({tuple_content})'
        mean, var = parse_numpy_tuple(tuple_str)
        results[n] = [mean, var]
    
    return results


def parse_output_file(file_path: str) -> Dict[str, Any]:
    """Parse the entire output file and return structured JSON data organized by model."""
    results = {}
    current_model = None
    current_benchmark = None
    current_score_type = None
    
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File {file_path} not found", file=sys.stderr)
        return {}
    
    for line in lines:
        line = line.strip()
        
        # Check for file processing line
        if line.startswith('Processing ') and '.pkl' in line:
            file_path_in_line = line.replace('Processing ', '').replace('...', '')
            current_model = extract_model_name(file_path_in_line)
            current_benchmark = extract_benchmark_name(file_path_in_line)
            current_score_type = None  # Reset score type for new file
            
            # Initialize nested structure (model -> benchmark)
            if current_model not in results:
                results[current_model] = {}
            if current_benchmark not in results[current_model]:
                results[current_model][current_benchmark] = {}
        
        # Check for Score type line
        elif line.startswith('Score type:'):
            score_type = extract_score_type(line)
            if score_type:
                current_score_type = score_type
        
        # Check for Info line with complete results
        elif line.startswith('Info {') and current_model and current_benchmark:
            benchmark_results = parse_info_line(line)
            results[current_model][current_benchmark].update(benchmark_results)
            
            # Store score type in results if available
            if current_score_type and 'score_type' not in results[current_model]:
                results[current_model]['score_type'] = current_score_type
    
    return results


def main():
    """Main function to process input and generate separate JSON files for each model."""
    parser = argparse.ArgumentParser(
        description="Parse formatted outputs and create separate JSON files for each model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python outputs.py search_aime_2024.out
  python outputs.py search_aime_2024.out -o /path/to/output/directory
  python outputs.py search_aime_2024.out --output_dir ./results
        """
    )
    
    parser.add_argument('-i', '--input_file', 
                       help='Input file containing the formatted output')
    parser.add_argument('-o', '--output_dir', 
                       help='Output directory for JSON files (if not specified, uses current directory)')
    
    args = parser.parse_args()
    
    # Parse the output file
    results = parse_output_file(args.input_file)
    
    if not results:
        print("No data parsed from input file", file=sys.stderr)
        sys.exit(1)
    
    # Determine output directory
    output_dir = args.output_dir if args.output_dir else '.'
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}", file=sys.stderr)
        except OSError as e:
            print(f"Error creating output directory {output_dir}: {e}", file=sys.stderr)
            sys.exit(1)
    
    # Write separate JSON file for each model
    for model_name, model_data in results.items():
        # Extract score_type if present
        score_type = model_data.pop('score_type', None)
        
        # Build filename with score type appended
        if score_type:
            filename = f"{model_name}_{score_type}.json"
        else:
            filename = f"{model_name}.json"
        
        filepath = os.path.join(output_dir, filename)
        
        try:
            with open(filepath, 'w') as f:
                json.dump(model_data, f, indent=2)
            print(f"Model data written to {filepath}", file=sys.stderr)
        except IOError as e:
            print(f"Error writing to file {filepath}: {e}", file=sys.stderr)
            sys.exit(1)
    
    print(f"Successfully processed {len(results)} models", file=sys.stderr)


if __name__ == "__main__":
    main()
