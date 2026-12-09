"""Run the whole pipeline in order: python run_all.py"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
SCRIPTS = ["01_download.py", "02_load_clean.py", "03_country_labels.py", "04_eda_checks.py", "05_recent_tweets.py",
           "06_features.py", "07_splits.py", "08_cross_source.py", "09_bias_checks.py",
           "10_time_features_sample.py", "11_final_model.py",
           "13_profile_features.py", "14_profile_models.py"]

for s in SCRIPTS:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(SRC / s)], check=True)  # stops at the first failure
