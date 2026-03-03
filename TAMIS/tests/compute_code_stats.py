# Standard library imports
import os
import subprocess

def calculate_code_statistics():
    """
    Calculates and prints statistics about the Python source code versioned by Git.

    This script queries Git to find all tracked files and computes:
    1. The total number of Python files (.py), excluding __init__.py files.
    2. The total number of non-empty lines of code across all counted files.
    """
    try:
        # 1. Find the root of the Git repository to ensure paths are correct.
        project_root = subprocess.check_output(
            ['git', 'rev-parse', '--show-toplevel'],
            encoding='utf-8'
        ).strip()
        print(f"Starting code analysis in Git repository root: {project_root}\n")

        # 2. Get a list of all files tracked by Git.
        tracked_files = subprocess.check_output(
            ['git', 'ls-files'],
            cwd=project_root,
            encoding='utf-8'
        ).splitlines()

    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: This script must be run within a Git repository.")
        return

    total_py_files = 0
    total_lines_of_code = 0
    python_files_list = []

    # 3. Iterate through the list of Git-tracked files.
    for relative_path in tracked_files:
        # Check if the file is a Python file and not an __init__.py file.
        if relative_path.endswith('.py') and os.path.basename(relative_path) != '__init__.py':
            total_py_files += 1
            
            # Construct the full, absolute path to the file.
            full_path = os.path.join(project_root, relative_path)
            python_files_list.append(full_path)
            
            try:
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    # Count non-empty lines.
                    lines = [line for line in f if line.strip()]
                    total_lines_of_code += len(lines)
            except Exception as e:
                print(f"Could not read file {full_path}: {e}")

    # --- 4. Print the final results ---
    print("--- Git-Versioned Code Statistics ---")
    print(f"Total number of Python files (.py, excluding __init__.py): {total_py_files}")
    print(f"Total lines of code (non-empty):                          {total_lines_of_code:,}")
    print("-------------------------------------\n")

    # --- Print the list of counted Python files ---
    print("--- List of Scanned Git-Versioned Python Files ---")
    for py_file in sorted(python_files_list):
        print(py_file)
    print("--------------------------------------------------")

if __name__ == "__main__":
    calculate_code_statistics()
