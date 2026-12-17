"""Run the whole pipeline in order: python run_all.py

Scripts by author: src/01-14 al8544; src/15_randomforest_svm.py thaiminhnguyen06-eng; my_random_forest.py ia2513-lang
(runs unchanged from the repo root, writes to the git-ignored results_mine/); src/16_compare_models.py head-to-head; src/17_final_report.py final-report analyses of model (e)
comparison of all of them (credits in decisions.md D33).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ["01_download.py", "02_load_clean.py", "03_country_labels.py", "04_eda_checks.py", "05_recent_tweets.py",
           "06_features.py", "07_splits.py", "08_cross_source.py", "09_bias_checks.py",
           "10_time_features_sample.py", "11_final_model.py",
           "13_profile_features.py", "14_profile_models.py",
           "15_randomforest_svm.py", "16_compare_models.py", "17_final_report.py", "18_report_figures.py"]
SCRIPTS = [f"src/{s}" for s in SCRIPTS] + ["my_random_forest.py"]

for s in SCRIPTS:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / s)], check=True, cwd=ROOT)  # stops at the first failure
