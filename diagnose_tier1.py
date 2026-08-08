"""
Diagnostic script for the Tier 1 (IRT equating) failure observed on the
production run: 0% convergence on every replication computed on this
machine (versus 100% on the machine that ran the pilot). Since the grid
runner's error handling was swallowing exceptions without printing them,
this script calls the same code path directly, with no try/except hiding
anything, so we can see the actual error.

Usage:
    python3 diagnose_tier1.py
"""

import sys
import traceback

print('=== Package versions ===')
print('python:', sys.version)
try:
    import numpy
    print('numpy:', numpy.__version__)
except Exception as e:
    print('numpy import FAILED:', e)
try:
    import scipy
    print('scipy:', scipy.__version__)
except Exception as e:
    print('scipy import FAILED:', e)
try:
    import pandas
    print('pandas:', pandas.__version__)
except Exception as e:
    print('pandas import FAILED:', e)
try:
    import girth
    print('girth imported OK, __file__:', getattr(girth, '__file__', '?'))
    print('girth has grm_mml_eap:', hasattr(girth, 'grm_mml_eap'))
except Exception as e:
    print('girth import FAILED:', e)

print()
print('=== Direct call to girth.grm_mml_eap on a small synthetic item matrix ===')
try:
    import numpy as np
    from study1_data_generator import generate_condition
    d = generate_condition(100, 0.6, 0.6, 0.5, replication=0)
    print('Generated test data OK. items1 shape:', d['items1'].shape)
    print('items1 dtype:', d['items1'].dtype, 'min/max:', d['items1'].min(), d['items1'].max())
    result1 = girth.grm_mml_eap(d['items1'].T)
    print('girth.grm_mml_eap SUCCEEDED. Keys:', list(result1.keys()))
    print('Ability array shape:', result1['Ability'].shape)
    print('Ability sample values:', result1['Ability'][:5])
except Exception:
    print('girth.grm_mml_eap FAILED with this traceback:')
    traceback.print_exc()

print()
print('=== Direct call to tier1_irt_equating() (the actual wrapper used by the grid) ===')
try:
    from tier1_irt_equating import tier1_irt_equating
    composite = tier1_irt_equating(d['items1'], d['items2'])
    print('tier1_irt_equating SUCCEEDED.')
    print('composite dtype:', composite.dtype)
    print('any NaN:', np.any(np.isnan(composite)))
    print('any Inf:', np.any(np.isinf(composite)))
    print('composite sample:', composite[:5])
    corr = np.corrcoef(composite, d['g'])[0, 1]
    print('corr with true g:', corr)
except Exception:
    print('tier1_irt_equating FAILED with this traceback:')
    traceback.print_exc()

print()
print('=== DONE - please copy/paste this entire output back ===')
