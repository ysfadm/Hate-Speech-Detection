"""
Main entry point for the Hate Speech Detection Application.

This script initializes and launches the professional GUI application
for detecting and analyzing hate speech in text.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.gui_v2 import main

if __name__ == "__main__":
    print("=" * 50)
    print("Hate Speech Detection System v1.0.0")
    print("=" * 50)
    print("Starting application...")
    print()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\nApplication closed by user.")
    except Exception as e:
        print(f"Error starting application: {str(e)}")
        sys.exit(1)
