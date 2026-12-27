"""One-command entrypoint for the complete 4-module Badminton Activity Heatmap pipeline.

Usage:
    python run_demo.py --video match.mp4 --max-seconds 115 --out-video demo_output.mp4 --out-csv track_output.csv
"""

from player_foot_tracking.render_split_demo import main

if __name__ == "__main__":
    main()
