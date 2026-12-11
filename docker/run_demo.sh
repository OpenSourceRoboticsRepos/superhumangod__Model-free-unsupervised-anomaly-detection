#!/bin/bash
# Evaluate the released stacked LSTM (L=4) with the notebook's own cells and compare with the
# outputs saved in the notebook (beta=0.9160, T=1.9941, yaw-rate detection times [7.25, 8.25, 25.25]).
set -o pipefail
OUT=/tmp/eval_released
python3 /workspace/repo/docker/nb_runner.py eval --out "$OUT" 2>&1 | grep -v -e '^\[nb\]' -e 'ETA:' -e 'ms/step' | tee /tmp/eval.log || { echo "[demo] RESULT: FAIL (runner error)"; exit 1; }
python3 - <<'PY'
import json, sys
e = json.load(open('/tmp/eval_released/eval.json'))
b, T = e['beta_T_ch3']
ok = abs(b - 0.916) < 1e-6 and abs(T - 1.9941) < 1e-3 and [round(x, 2) for x in e['det_times_state10']] == [7.25, 8.25, 25.25]
m = e['metrics']['0']
print('[demo] released model: beta=%.3f T=%.4f (notebook 0.916 / 1.9941); total-state residual: %d/%d fault flights detected, mean %.2f s'
      % (b, T, m['fault_detected'], m['fault_flights'], m['mean_det_s'] or -1))
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
PY
