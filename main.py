import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["data_prep.py","eda.py","train.py","evaluate.py","reports.py"]

for step in STEPS:
    print(f"\n---Running{step}---")
    subprocess.run([sys.executable, str(ROOT/ step)], check=True)

print("\nAll steps are complated.")