#!/usr/bin/env python3
"""
Setup script for the privacy analysis project.
This script will help set up the environment and install required packages.
"""

import subprocess
import sys
import os
from typing import List, Union


def run_command(command: Union[str, List[str]], description: str) -> bool:
    """
    Run a command and handle errors.

    Args:
        command: Command to run as a list of arguments (preferred) or string
        description: Human-readable description of the command

    Returns:
        True if command succeeded, False otherwise
    """
    print(f"\n{description}...")
    try:
        # Use list format for security (avoids shell injection)
        # If a string is passed, convert it to a list
        if isinstance(command, str):
            # For backward compatibility, but prefer list format
            import shlex
            command_list = shlex.split(command)
        else:
            command_list = command

        result = subprocess.run(
            command_list,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Error during {description}:")
        print(f"  Command: {command}")
        print(f"  Error: {e.stderr}")
        return False
    except FileNotFoundError as e:
        print(f"  Error during {description}:")
        print(f"  Command not found: {command}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("[FAIL] Python 3.8 or higher is required")
        print(f"  Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"[OK] Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def main():
    print("Setting up environment for privacy analysis project...")

    # Check Python version
    if not check_python_version():
        return False

    # Use py command for Windows, sys.executable for other platforms
    python_cmd = "py" if os.name == 'nt' else sys.executable

    # Upgrade pip (using list format for security)
    if not run_command([python_cmd, "-m", "pip", "install", "--upgrade", "pip"], "Upgrading pip"):
        return False

    # Install required packages
    if not run_command([python_cmd, "-m", "pip", "install", "-r", "requirements.txt"], "Installing required packages"):
        return False

    # Install Jupyter kernel
    if not run_command([python_cmd, "-m", "ipykernel", "install", "--user", "--name=privacy_analysis"], "Installing Jupyter kernel"):
        return False

    print("\nEnvironment setup completed successfully!")
    print("\nTo run the notebooks:")
    print("1. Start Jupyter: jupyter notebook")
    print("2. Open the three .ipynb files in your browser")
    print("3. Make sure to select the 'privacy_analysis' kernel when running cells")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 