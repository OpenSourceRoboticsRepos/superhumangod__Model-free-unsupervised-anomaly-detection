---
venue: IROS
year: 2022
repo: superhumangod__Model-free-unsupervised-anomaly-detection
url: https://github.com/superhumangod/Model-free-unsupervised-anomaly-detection
commit: 2e679f8
paper: "Model-Free Unsupervised Anomaly Detection of a General Robotic System Using a Stacked LSTM and Its Application to a Fixed-Wing Unmanned Aerial Vehicle"
languages: Jupyter Notebook (Python, TensorFlow/Keras), MATLAB
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/nb_runner.py, docker/run_demo.sh
base_image: tensorflow/tensorflow:2.13.0-gpu
gpu_required: optional
data: "bundled (processed ALFA flights in Stacked LSTM/data_LSTM, 5 MB) + released L=4 model .h5"
demo: "runs the notebook's own cells headless: evaluates the released stacked LSTM (L=4) on normal/valid/engine/elevator/rudder flights, tunes beta/threshold, reports detection times and flight/sample metrics, checks them against the outputs saved in the notebook"
run_command: "docker build -t osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo . && docker run --rm --gpus all osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo"
result: success
result_detail: "released model reproduces the notebook exactly (beta=0.916, T=1.9941, yaw-rate detection times 7.25/8.25/25.25 s; 12/13 faults detected, flight F1 0.92); full retraining (L=3..16 x 100 epochs, 9 min on RTX 3080 Laptop, 3 seeds) gives best val_loss 0.1188-0.1207 vs 0.1205 (best L=4 in 2/3 seeds), 11-12/13 faults detected, flight F1 0.82-0.86, mean detection 5.2-7.8 s"
fixes: "TF 2.3.1 -> TF 2.13 (Ampere); stub winsound; POSIX data paths; sorted glob; np.int -> int; Agg backend; model path as variable (all applied at exec time, notebook untouched)"
image_size: 6.8 GB
build_minutes: 4
work_minutes: 80
date: "2026-12-11"
---

## Summary

The earlier run (2026-12-07, classic round) skipped this repository as `skipped_nn` because the method is a
stacked-LSTM network trained in a TensorFlow notebook; it is now replicated on the training machine.

The paper detects UAV faults on the ALFA dataset with a stacked LSTM trained only on normal flights to predict
the next state; the EMA-filtered prediction error is compared with a threshold (mean + 3.291 std on validation
flights). A Docker image (TF 2.13 GPU) runs the notebook's own code cells, with portability patches applied at
exec time only. The released L=4 model reproduces every number stored in the notebook. Full retraining with the
notebook's schedule (windows L=3..16, 100 epochs each, Adam, step LR) took about 9 minutes per seed. It
reaches the released model's validation loss, and its detection performance is similar.

The paper's results table could not be compared: the paper is closed access (IEEE, no arXiv or open-access copy
found), and the notebook does not print accuracy/precision/recall. The comparison uses the outputs saved in the
notebook and metrics computed in the ALFA style (defined below).

## Repository

HEAD 2e679f8 (2023-04-07). `Stacked LSTM/20220114_the_stacked_LSTM_v2.ipynb` holds chapter 1 (data), chapter 2
(training for L=3..16), chapter 3 (test with one beta and the total-state residual), chapter 4 (one beta and
threshold per output: total + 10 states) and chapter 5 (detection times). The folder also has `data_LSTM/`
(25 normal training flights, 8 validation, 8 engine, 2 elevator and 3 rudder/aileron fault flights, already
preprocessed) and the released model `20220113_L=4_model.47-0.1205.h5`. The other files are
`For_processing_ALFA data.m` (MATLAB preprocessing, not needed) and `ICRA paper/ICRAsim.m` (MATLAB ARX baseline,
reference [11]). The README calls chapter 4 "the code for learning reference [21]", but that chapter is the
same stacked LSTM with per-state residuals. No separate baseline network is trained, so there was no extra
baseline to retrain.

## Steps

1. Read the README and dumped the notebook's cells and outputs. It is Windows-only: `import winsound`, data
   paths written with backslashes (`r'data_LSTM\normal'`), and a checkpoint path `models_L\\...`. It uses
   `np.int`, which numpy 1.24 removed.
2. Wrote `docker/nb_runner.py`, which loads the .ipynb and `exec`s the original code cells. It applies only
   textual portability patches: stub `winsound`, `os.path.join` paths, `sorted(glob)` (Windows returns files
   in alphabetical order, Linux does not), `np.int` -> `int`, the model path as a variable, and the Agg backend.
   - `eval` mode runs cells 10-47 (chapters 3-5) and then computes extra metrics.
   - `train` mode runs cell 8 (chapter 2). It patches only the window list, the output path and the epoch
     count, and adds a CSVLogger and a per-window `done_L*` marker so training can resume. It then picks the
     checkpoint with the lowest val_loss, as the notebook's comment says.
3. Dockerfile: `tensorflow/tensorflow:2.13.0-gpu`, the last Keras-2 TF with CUDA 11.8 (TF 2.3.1 has no
   Ampere kernels), plus scipy and matplotlib. The image built in about 30 s after a 3-minute pull. The
   released TF 2.3 .h5 loads without changes.
4. Demo on the released model (GPU): 91-112 s, most of it the notebook's own 2 x 271 beta-sweep predictions.
   Beta, threshold and detection times match the values saved in the notebook to all printed digits.
5. Retraining: the full notebook schedule, 14 windows x 100 epochs at batch 128 (about 0.27 s/epoch on the
   RTX 3080 Laptop), 9 minutes per run. Because it was cheap, it ran with seeds 0, 1 and 2 (the notebook is
   unseeded). Each run's best model was then evaluated with the same notebook cells.

Metrics added (the notebook has none beyond detection times):
- **Flight level, ALFA style:** a fault flight is correct if the residual first crosses the threshold after
  the fault onset. A crossing before the onset counts as a false alarm, and no crossing counts as a miss. A
  normal flight (normal + valid sets) is correct if it never crosses.
- **Sample level:** fault label vs residual > threshold, over all sets.

## Result

Released model, default `docker run` (chapter 4 per-state betas and thresholds; `total` = full-state residual):

```
[eval] chapter3 beta=0.9160 T=1.9941
[eval] chapter4 betas = [0.916, 0.891, 0.939, 0.97, 0.94, 0.97, 0.936, 0.906, 0.95, 0.963, 0.97]
[eval] chapter4 thresholds = [1.9941, 0.4699, 0.4838, 0.8536, 0.4039, 0.3946, 0.2732, 0.3108, 1.0733, 0.5562, 0.812]
[eval] chapter5 detection times (state 10, yaw rate) = [7.25, 8.25, 25.25] mean 13.583333333333334
[metrics] total flights: acc=0.957 prec=0.923 rec=0.923 F1=0.923 (fault 12/13 detected, 0 pre-onset alarm; normal 1/33 alarm) det.time mean=8.38 max=21.75 s | samples: acc=0.953 prec=0.957 rec=0.225 F1=0.364
[metrics] q     flights: acc=0.804 prec=0.562 rec=0.692 F1=0.621 (fault 9/13 detected, ...) det.time mean=9.17 max=21.5 s
[demo] released model: beta=0.916 T=1.9941 (notebook 0.916 / 1.9941); total-state residual: 12/13 fault flights detected, mean 8.38 s
[demo] RESULT: PASS
```

The values saved in the notebook are beta=0.916, T=1.9941, the same chapter-4 betas and thresholds, and
yaw-rate detection times [7.25 8.25 25.25] (mean 13.58). All of them are identical in this run.

Retraining with the full notebook schedule (paper's validation loss of the released model: 0.1205 at L=4):

| run | best L (val_loss) | val_loss at L=4 | beta / T (ch. 3) | fault flights detected | pre-onset alarms | normal flights with alarm | flight acc / F1 | mean / max detection time (s) |
|---|---|---|---|---|---|---|---|---|
| released .h5 | 4 (0.1205) | 0.1205 | 0.916 / 1.994 | 12/13 | 0 | 1/33 | 0.957 / 0.923 | 8.38 / 21.75 |
| seed 0 | 4 (0.1197) | 0.1197 | 0.784 / 2.150 | 11/13 | 1 | 2/33 | 0.913 / 0.815 | 5.73 / 13.5 |
| seed 1 | 3 (0.1188) | 0.1224 | 0.786 / 2.125 | 12/13 | 0 | 3/33 | 0.913 / 0.857 | 5.15 / 13.25 |
| seed 2 | 4 (0.1207) | 0.1207 | 0.880 / 2.055 | 11/13 | 1 | 1/33 | 0.935 / 0.846 | 7.77 / 13.25 |

Across L, the best validation loss is always at small windows (L=3-4: 0.119-0.122; L>=5: 0.122-0.134), which
agrees with the notebook's choice of L=4. As in the released model, the total-state residual is the best
detector in every run; single-state residuals give flight F1 of 0.1-0.7. Residual update cost is about 3 us per
step (the notebook printed 6.2 us).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/superhumangod__Model-free-unsupervised-anomaly-detection.git
cd superhumangod__Model-free-unsupervised-anomaly-detection
docker build -t osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo .
# released model (about 2 min); drop --gpus all to run on CPU
docker run --rm --gpus all osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo
# full retraining, chapter 2 (about 9 min on an RTX 3080 Laptop; resumable per window)
mkdir -p out && docker run --rm --gpus all -u $(id -u):$(id -g) -e MPLCONFIGDIR=/tmp -v $PWD/out:/out \
  osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo \
  python3 /workspace/repo/docker/nb_runner.py train --windows 3-16 --epochs 100 --seed 0 --out /out
cat out/best.json   # e.g. {"window": 4, "path": "/out/models_L/L=4_model.45-0.1197.h5"}
docker run --rm --gpus all -u $(id -u):$(id -g) -e MPLCONFIGDIR=/tmp -v $PWD/out:/out \
  osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo \
  python3 /workspace/repo/docker/nb_runner.py eval --model /out/models_L/<best>.h5 --window <L> --out /out
```

## Limitations / notes

- **No comparison with the paper's table.** The IROS paper is closed access and its numbers could not be
  retrieved. The reference values are the outputs saved in the notebook, and the accuracy/precision/recall/F1
  above are this replication's ALFA-style definitions, not necessarily the paper's.
- **The "normal" flight counts include the 25 training flights.** The validation flights are the ones used to
  set the threshold. Only the 13 fault flights are truly held out. Several files in `normal/` are the
  pre-fault parts of fault flights (preprocessed by the authors).
- **Retrained models differ from the released one.** Beta and threshold change with the random seed (beta
  0.78-0.88 vs 0.916), so detection times differ from flight to flight, but overall detection quality is in the
  same range.
- **TF version.** TF 2.13 instead of 2.3.1. Results on the released .h5 are bit-for-bit consistent with the
  notebook at the printed precision.
- **Not run.** The MATLAB ARX baseline (`ICRA paper/ICRAsim.m`, reference [11]) and the MATLAB preprocessing
  were not run (not needed; no MATLAB).
- **Earlier run.** The 2026-12-07 classic-round run skipped this repo (`skipped_nn`) because of the training.
