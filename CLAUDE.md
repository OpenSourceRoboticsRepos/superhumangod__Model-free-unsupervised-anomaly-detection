# CLAUDE.md

## What this is

Code for "Model-Free Unsupervised Anomaly Detection of a General Robotic System Using a Stacked LSTM and
Its Application to a Fixed-Wing Unmanned Aerial Vehicle" (Park, Shanbhag, Chang, IROS 2022). A stacked
LSTM (5 LSTM layers 64-64-64-32-32 + 2 dense) is trained only on normal flight data of the ALFA dataset to
predict the next state (velocity, attitude quaternion, angular rate; 10 outputs) from the last L steps of
17 normalized inputs (state + commanded velocity/attitude, 4 Hz). The prediction-error norm is filtered
with an exponential moving average (beta) and compared with a threshold mean + 3.291 std computed on a
validation set of normal flights; beta is chosen so the threshold matches the max validation residual.

## Layout

- `Stacked LSTM/20220114_the_stacked_LSTM_v2.ipynb`: chapters 1 (data), 2 (training for L=3..16,
  100 epochs, Adam, step LR 0.01 halved every 22 epochs, best val_loss checkpoint), 3 (test with one
  beta, total residual), 4 (one beta/threshold per output: total + 10 states), 5 (detection times).
  Windows-only bits: `winsound`, backslash paths.
- `Stacked LSTM/data_LSTM/{normal,valid,engine,elevator,rudder}`: processed ALFA CSVs (24 columns:
  18 raw state/command columns in Euler degrees + 6 one-hot labels normal/engine/.../elevator).
- `Stacked LSTM/20220113_L=4_model.47-0.1205.h5`: released best model (L=4).
- `For_processing_ALFA data.m`, `20210810 ALFA data processing.zip`: MATLAB preprocessing (not needed).
- `ICRA paper/ICRAsim.m`: MATLAB ARX baseline (reference [11]), not containerized.

## Docker (replication files)

- `Dockerfile`: TF 2.13 GPU image (TF 2.3.1 has no Ampere kernels), copies the repo.
- `docker/nb_runner.py`: executes the notebook's own code cells with portability patches only
  (stub winsound, POSIX paths, sorted glob, `np.int`->`int`, model path variable, Agg backend), plus
  `train` mode (chapter 2, resumable per window, CSV history) and per-flight/per-sample metrics.
- `docker/run_demo.sh` (default CMD): evaluates the released model and checks beta/T/detection times
  against the outputs stored in the notebook; prints `[demo] RESULT: PASS|FAIL`.

See the Dockerfile header for build/run/train commands.
