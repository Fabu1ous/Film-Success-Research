import subprocess
import sys

STEPS = [
    '01_fix_dataset.py',
    '02_features.py',
    '03_normalize_split.py',
    '04_hypotheses.py',
    '05_train_models.py',
    '06_predict.py',
]

for step in STEPS:
    print(f'\n[{step}]', flush=True)
    subprocess.run([sys.executable, step], check=True)
