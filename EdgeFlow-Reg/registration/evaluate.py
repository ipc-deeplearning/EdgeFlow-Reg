"""
Per-landmark target registration error (TRE) evaluation for EdgeFlow-Reg.

Reads the HE->MM displacement fields saved by run_registration.py
(stage1_flow.npy, combined_flow.npy) and computes per-landmark errors at each
stage, transforming HE landmarks into MM space (mm_pred = he + flow[he]) and
comparing against the annotated MM landmarks.

Outputs:
  - <out_dir>/per_landmark.csv : one row per landmark with deltas and TRE
  - console summary : mean / median / std / success rates for each stage

Usage:
    python evaluate.py --landmarks /your/data/path/landmarks.xlsx
    python evaluate.py --landmarks /your/data/path/landmarks.xlsx \
        --results_dir /your/outputs/registration
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgeflow_reg import load_landmarks, get_slice_ids

DEFAULT_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', 'registration')


def sample_flow(flow, x, y):
    """Bilinear-sample flow [2, H, W] at float position (x, y)."""
    H, W = flow.shape[1], flow.shape[2]
    xi, yi = int(np.clip(np.floor(x), 0, W - 2)), int(np.clip(np.floor(y), 0, H - 2))
    xf, yf = x - xi, y - yi
    dx = (flow[0, yi, xi] * (1 - xf) * (1 - yf) + flow[0, yi, xi + 1] * xf * (1 - yf) +
          flow[0, yi + 1, xi] * (1 - xf) * yf + flow[0, yi + 1, xi + 1] * xf * yf)
    dy = (flow[1, yi, xi] * (1 - xf) * (1 - yf) + flow[1, yi, xi + 1] * xf * (1 - yf) +
          flow[1, yi + 1, xi] * (1 - xf) * yf + flow[1, yi + 1, xi + 1] * xf * yf)
    return float(dx), float(dy)


def _stats(errors):
    errors = np.asarray(errors, dtype=float)
    return {
        'mean': float(errors.mean()),
        'median': float(np.median(errors)),
        'std': float(errors.std()),
        'success_2px': float((errors < 2).sum() / len(errors) * 100),
        'success_5px': float((errors < 5).sum() / len(errors) * 100),
    }


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--results_dir', type=str, default=DEFAULT_RESULTS_DIR,
                        help='directory written by run_registration.py')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='where to write per_landmark.csv (default: results_dir)')
    parser.add_argument('--landmarks', type=str, required=True,
                        help='your landmark xlsx path, e.g. /your/data/path/landmarks.xlsx')
    args = parser.parse_args()
    out_dir = args.out_dir or args.results_dir

    landmarks_df = load_landmarks(args.landmarks)
    slice_ids = get_slice_ids(args.landmarks)

    rows = []
    for sid in slice_ids:
        slice_dir = os.path.join(args.results_dir, sid)
        s1_path = os.path.join(slice_dir, 'stage1_flow.npy')
        comb_path = os.path.join(slice_dir, 'combined_flow.npy')
        if not os.path.exists(comb_path):
            continue
        flow_s1 = np.load(s1_path) if os.path.exists(s1_path) else None
        flow_comb = np.load(comb_path)

        for _, row in landmarks_df[landmarks_df['slice_id'] == sid].iterrows():
            name = row['Name']
            he_x, he_y = float(row['HE_X']), float(row['HE_Y'])
            mm_x, mm_y = float(row['M11_X']), float(row['M11_Y'])

            rec = {
                'Name': name, 'slice_id': sid,
                'HE_X': he_x, 'HE_Y': he_y, 'MM_X': mm_x, 'MM_Y': mm_y,
                'before_TRE': np.sqrt((he_x - mm_x) ** 2 + (he_y - mm_y) ** 2),
            }
            if flow_s1 is not None:
                dx, dy = sample_flow(flow_s1, he_x, he_y)
                rec.update(stage1_delta_X=dx, stage1_delta_Y=dy,
                           stage1_TRE=np.sqrt((he_x + dx - mm_x) ** 2 + (he_y + dy - mm_y) ** 2))
            dx, dy = sample_flow(flow_comb, he_x, he_y)
            rec.update(combined_delta_X=dx, combined_delta_Y=dy,
                       combined_TRE=np.sqrt((he_x + dx - mm_x) ** 2 + (he_y + dy - mm_y) ** 2))
            rows.append(rec)

    if not rows:
        print(f"No results found under {args.results_dir}. "
              f"Run run_registration.py first.")
        return

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'per_landmark.csv'), index=False)

    print(f"\nLandmarks evaluated: {len(df)}\n")
    print(f"{'Stage':<12} {'mean':>8} {'median':>8} {'std':>8} {'<2px':>8} {'<5px':>8}")
    print('-' * 54)
    for label, col in [('Before', 'before_TRE'),
                       ('Stage1', 'stage1_TRE'),
                       ('Combined', 'combined_TRE')]:
        if col in df.columns:
            s = _stats(df[col].dropna())
            print(f"{label:<12} {s['mean']:>8.3f} {s['median']:>8.3f} "
                  f"{s['std']:>8.3f} {s['success_2px']:>7.1f}% {s['success_5px']:>7.1f}%")

    print(f"\nSaved: {os.path.join(out_dir, 'per_landmark.csv')}")


if __name__ == '__main__':
    main()
