# OSRR replication: stacked-LSTM anomaly detection on ALFA (IROS 2022).
# The notebook targets TF 2.3.1 (no Ampere kernels); this image uses TF 2.13 (Keras 2, CUDA 11.8).
#
#   docker build -t osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo .
#   # demo: evaluate the released L=4 model (chapters 3-5 of the notebook) + detection metrics
#   docker run --rm --gpus all osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo
#   # retrain (chapter 2: L=3..16, 100 epochs each; resumable), then evaluate the best model
#   docker run --rm --gpus all -v $PWD/out:/out osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo \
#       python3 /workspace/repo/docker/nb_runner.py train --windows 3-16 --epochs 100 --out /out
#   docker run --rm --gpus all -v $PWD/out:/out osrr/superhumangod__model-free-unsupervised-anomaly-detection:demo \
#       python3 /workspace/repo/docker/nb_runner.py eval --model /out/models_L/<best>.h5 --window <L> --out /out
# Runs on CPU too (drop --gpus all); the model is tiny.
FROM tensorflow/tensorflow:2.13.0-gpu
RUN pip install --no-cache-dir scipy==1.10.1 matplotlib==3.7.2
COPY . /workspace/repo
WORKDIR /workspace/repo
ENV NB_DIR="/workspace/repo/Stacked LSTM" TF_CPP_MIN_LOG_LEVEL=2
CMD ["bash", "/workspace/repo/docker/run_demo.sh"]
