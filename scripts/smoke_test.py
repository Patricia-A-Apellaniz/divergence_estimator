#!/usr/bin/env python
"""Small CPU-only checks; never read bundled datasets or model checkpoints."""
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(ROOT))
files = [p for p in ROOT.rglob('*.py') if not any(
    part.startswith('.') or part in ('venv', '__pycache__') for part in p.relative_to(ROOT).parts)]
for path in files:
    compile(path.read_bytes(), str(path), 'exec')
print(f'Syntax: {len(files)} Python scripts')
if '--syntax-only' in sys.argv:
    raise SystemExit(0)

import numpy as np
import torch

np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)

import main
from estimator.divergence import detection_validation
from data_utils import load_mvn
p = load_mvn(2).sample((32,))
q = p + 2.0
p_test = load_mvn(2).sample((32,))
q_test = p_test + 2.0
results = detection_validation(p, q, p_test, q_test)
assert set(results) == {'RF', 'Log_Reg'}
for result in results.values():
    assert 0 <= result['eval']['accuracy'] <= 1
    assert np.isfinite(result['eval']['loss'])
print('Synthetic classifier validation: PASS')
