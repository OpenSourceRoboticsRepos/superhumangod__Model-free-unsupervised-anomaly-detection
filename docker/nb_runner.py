#!/usr/bin/env python3
"""Run the cells of 'Stacked LSTM/20220114_the_stacked_LSTM_v2.ipynb' headless, unchanged except
for portability patches (no winsound, POSIX paths, sorted glob, np.int -> int, model path as a
variable, Agg backend), then add per-flight / per-sample detection metrics.

  nb_runner.py eval  [--model H5] [--out DIR]          # chapters 3-5 with a trained model
  nb_runner.py train [--windows 3-16] [--epochs 100] --out DIR   # chapter 2 (resumable per window)
"""
import argparse, json, os, sys, types, glob, time

NB_DIR = os.environ.get('NB_DIR', '/workspace/repo/Stacked LSTM')
NB = os.path.join(NB_DIR, '20220114_the_stacked_LSTM_v2.ipynb')
RELEASED = '20220113_L=4_model.47-0.1205.h5'

import matplotlib
matplotlib.use('Agg')
sys.modules['winsound'] = types.SimpleNamespace(Beep=lambda f, d: None)


def cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) if c['cell_type'] == 'code' else None for c in nb['cells']]


def patch(src):
    for d in ('normal', 'valid', 'engine', 'elevator', 'rudder'):
        src = src.replace("r'data_LSTM\\%s'" % d, "os.path.join('data_LSTM', '%s')" % d)
    src = src.replace('glob.glob(', 'sorted_glob(')
    src = src.replace('np.int(', 'int(')
    src = src.replace("keras.models.load_model('%s')" % RELEASED, 'keras.models.load_model(MODEL_PATH)')
    return src


def run(ns, C, idx):
    for i in idx:
        t0 = time.time()
        exec(compile(patch(C[i]), 'cell%d' % i, 'exec'), ns)
        print('[nb] cell %d done (%.1fs)' % (i, time.time() - t0), flush=True)


def base_ns():
    import glob as _g
    ns = {'__name__': '__nb__', 'sorted_glob': lambda p: sorted(_g.glob(p))}
    return ns


def train(args):
    import tensorflow as tf
    C = cells()
    os.chdir(NB_DIR)
    ns = base_ns()
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    run(ns, C, [0, 1, 3, 4, 5, 7])
    lo, hi = map(int, args.windows.split('-'))
    os.makedirs(os.path.join(args.out, 'models_L'), exist_ok=True)
    src = C[8]
    src = src.replace('for window in range(3,17):', 'for window in WINDOWS:')
    src = src.replace("filepath='models_L\\\\20220113_L='", "filepath=OUT+'/models_L/L='")
    src = src.replace('epochs=100', 'epochs=EPOCHS')
    src = src.replace('callbacks = [model_checkpoint_callback, lr_scheduler])',
                      "callbacks = [model_checkpoint_callback, lr_scheduler, keras.callbacks.CSVLogger(OUT+'/hist_L%d.csv' % window)], verbose=2)\n"
                      "    open(OUT+'/done_L%d' % window, 'w').write('ok')")
    assert 'WINDOWS' in src and 'OUT+' in src and 'CSVLogger' in src, src
    todo = [w for w in range(lo, hi + 1) if not os.path.exists(os.path.join(args.out, 'done_L%d' % w))]
    print('[train] windows to do:', todo, 'epochs', args.epochs, flush=True)
    ns.update(WINDOWS=todo, OUT=args.out, EPOCHS=args.epochs)
    exec(compile(patch(src), 'cell8', 'exec'), ns)
    # select best checkpoint per window and overall (lowest val_loss), as the notebook comment says
    best = {}
    for w in range(lo, hi + 1):
        fs = glob.glob(os.path.join(args.out, 'models_L', 'L=%d_model.*.h5' % w))
        if fs:
            f = min(fs, key=lambda p: float(p.rsplit('-', 1)[1][:-3]))
            best[w] = (float(f.rsplit('-', 1)[1][:-3]), f)
    for w, (v, f) in sorted(best.items()):
        print('[train] L=%d best val_loss=%.4f %s' % (w, v, os.path.basename(f)))
    if best:
        w, (v, f) = min(best.items(), key=lambda kv: kv[1][0])
        print('[train] BEST overall L=%d val_loss=%.4f %s' % (w, v, f))
        json.dump({'window': w, 'val_loss': v, 'path': f}, open(os.path.join(args.out, 'best.json'), 'w'))


def metrics(ns):
    """Sample level: fault label vs residual > T (all five sets, incl. training flights).
    Flight level (ALFA-style): a fault flight is correct if the residual first crosses T after the fault
    onset; a normal flight is correct if it never crosses T. Detection time = first crossing - onset."""
    import numpy as np
    window, T = ns['window'], ns['Threshold']
    sets = {}
    for name in ('normal', 'valid', 'engine', 'elevator', 'rudder'):
        pred = ns['model'].predict(ns[name + '_X'], verbose=0)
        res = ns['find_residual'](pred, ns[name + '_Y'], ns[name + '_num'], ns[name + '_seq_length'])
        sets[name] = (res, ns[name + '_label'], ns[name + '_seq_length'])
    names = ['total', 'vx', 'vy', 'vz', 'qw', 'qx', 'qy', 'qz', 'p', 'q', 'r']
    out = {}
    for s in range(11):
        tp = fp = tn = fn = 0
        ftp = ffn = ffa = ntn = nfp = 0
        dts = []
        for name, (res, lab, L) in sets.items():
            r = res[:, s] > T[s]
            y = np.sum(lab[:, 1:], axis=1) > 0
            tp += int(np.sum(r & y)); fp += int(np.sum(r & ~y)); tn += int(np.sum(~r & ~y)); fn += int(np.sum(~r & y))
            idx = 0
            for n in L:
                m = n - window
                rr, yy = r[idx:idx + m], y[idx:idx + m]
                idx += m
                if yy.any():
                    k = int(np.argmax(yy))
                    if rr[:k].any():
                        ffa += 1
                    elif rr[k:].any():
                        ftp += 1; dts.append(0.25 * int(np.argmax(rr[k:])))
                    else:
                        ffn += 1
                else:
                    nfp += int(rr.any()); ntn += int(not rr.any())
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        fP = ftp / max(ftp + ffa + nfp, 1); fR = ftp / max(ftp + ffn + ffa, 1)
        o = out[s] = dict(acc=(tp + tn) / (tp + tn + fp + fn), prec=P, rec=R, f1=2 * P * R / max(P + R, 1e-12),
                          fault_flights=ftp + ffn + ffa, fault_detected=ftp, fault_missed=ffn, fault_prealarm=ffa,
                          normal_flights=ntn + nfp, normal_alarm=nfp,
                          flight_acc=(ftp + ntn) / (ftp + ffn + ffa + ntn + nfp), flight_prec=fP, flight_rec=fR,
                          flight_f1=2 * fP * fR / max(fP + fR, 1e-12),
                          mean_det_s=float(np.mean(dts)) if dts else None,
                          max_det_s=float(np.max(dts)) if dts else None, det_s=dts)
        print('[metrics] %-5s flights: acc=%.3f prec=%.3f rec=%.3f F1=%.3f (fault %d/%d detected, %d pre-onset alarm; '
              'normal %d/%d alarm) det.time mean=%s max=%s s | samples: acc=%.3f prec=%.3f rec=%.3f F1=%.3f'
              % (names[s], o['flight_acc'], fP, fR, o['flight_f1'], ftp, o['fault_flights'], ffa, nfp, o['normal_flights'],
                 None if not dts else round(o['mean_det_s'], 2), None if not dts else o['max_det_s'],
                 o['acc'], P, R, o['f1']), flush=True)
    return out


def evaluate(args):
    import numpy as np
    C = cells()
    os.chdir(NB_DIR)
    ns = base_ns()
    ns['MODEL_PATH'] = args.model or RELEASED
    print('[eval] model:', ns['MODEL_PATH'], flush=True)
    ns['np'] = np
    # chapter 1 + 3 (single beta, total-state residual), chapter 4 (per-state betas), chapter 5
    run(ns, C, [0, 1, 3, 4, 5, 7])
    if args.window != 4:   # retrained best model may have another L
        C[11] = C[11].replace('window=4', 'window=%d' % args.window)
    run(ns, C, [10, 11, 12, 14])
    ch3 = (float(ns['beta_list'][ns['argmin']]), float(ns['Threshold_list'][ns['argmin']]))
    print('[eval] chapter3 beta=%.4f T=%.4f' % ch3)
    run(ns, C, [16, 17, 18])
    print('[eval] chapter3 time_for_one_prediction (residual update only) = %.3g s' % ns['time_for_one_prediction'])
    run(ns, C, [20, 22, 23, 26, 27, 28, 29, 30])
    print('[eval] chapter4 betas =', np.round(ns['beta'], 3).tolist())
    run(ns, C, [32, 33])
    print('[eval] chapter4 thresholds =', np.round(ns['Threshold'], 4).tolist())
    run(ns, C, [39, 42, 44, 46, 47])
    print('[eval] chapter5 detection times (state 10, yaw rate) =', ns['fault_detection_time'].tolist(),
          'mean', float(np.mean(ns['fault_detection_time'])) if ns['fault_detection_time'].size else None)
    m = metrics(ns)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        json.dump({'model': ns['MODEL_PATH'], 'window': ns['window'],
                   'beta_T_ch3': ch3,
                   'betas_ch4': ns['beta'].tolist(), 'thresholds_ch4': ns['Threshold'].tolist(),
                   'det_times_state10': ns['fault_detection_time'].tolist(), 'metrics': m},
                  open(os.path.join(args.out, 'eval.json'), 'w'), indent=1)
    return ns


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['eval', 'train'])
    ap.add_argument('--model'); ap.add_argument('--window', type=int, default=4)
    ap.add_argument('--windows', default='3-16'); ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--seed', type=int); ap.add_argument('--out')
    a = ap.parse_args()
    train(a) if a.mode == 'train' else evaluate(a)
