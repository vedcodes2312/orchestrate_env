"""
Run UI: Launch the Gradio dashboard for Orchestrate-AI.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.observability.ui import OrchestrateUI

def main():
    print("Launching Orchestrate-AI Gradio Dashboard...")
    print("   URL: http://localhost:7860")
    
    ui = OrchestrateUI()
    ui.launch()

if __name__ == "__main__":
    main()
