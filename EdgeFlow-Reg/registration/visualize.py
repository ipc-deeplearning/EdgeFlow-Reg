"""
Visualization helpers for EdgeFlow-Reg registration results.

Reads the outputs of run_registration.py from a results directory and produces
publication-style figures: deformation field (magnitude + quiver), stage
comparison, deformation grid overlay, and landmark overlay.

Usage:
    python visualize.py --slice 2-3-1 --all \
        --landmarks /your/data/path/landmarks.xlsx
    python visualize.py --slice 2-3-1 --type flow
    python visualize.py --slice 2-3-1 --type landmark \
        --landmarks /your/data/path/landmarks.xlsx
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgeflow_reg import load_landmarks

DEFAULT_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', 'registration')
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', 'figures')


def _load(slice_id, name, results_dir):
    path = os.path.join(results_dir, slice_id, name)
    return np.load(path) if name.endswith('.npy') and os.path.exists(path) \
        else (np.array(Image.open(path)) if os.path.exists(path) else None)


def _sample_flow(flow, x, y):
    H, W = flow.shape[1], flow.shape[2]
    xi, yi = int(np.clip(np.floor(x), 0, W - 2)), int(np.clip(np.floor(y), 0, H - 2))
    xf, yf = x - xi, y - yi
    dx = (flow[0, yi, xi] * (1 - xf) * (1 - yf) + flow[0, yi, xi + 1] * xf * (1 - yf) +
          flow[0, yi + 1, xi] * (1 - xf) * yf + flow[0, yi + 1, xi + 1] * xf * yf)
    dy = (flow[1, yi, xi] * (1 - xf) * (1 - yf) + flow[1, yi, xi + 1] * xf * (1 - yf) +
          flow[1, yi + 1, xi] * (1 - xf) * yf + flow[1, yi + 1, xi + 1] * xf * yf)
    return float(dx), float(dy)


def plot_flow(slice_id, results_dir, save=True):
    """Deformation field: magnitude heatmap + quiver."""
    flow = _load(slice_id, 'combined_flow.npy', results_dir)
    mm = _load(slice_id, 'original_mm.png', results_dir)
    if flow is None:
        print(f"  [flow] no combined_flow.npy for {slice_id}")
        return
    dx, dy = flow[0], flow[1]
    mag = np.sqrt(dx ** 2 + dy ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(mm, cmap='gray') if mm is not None else None
    axes[0].imshow(mag, cmap='jet', alpha=0.5)
    axes[0].set_title(f'Magnitude  (mean={mag.mean():.2f}, max={mag.max():.2f} px)')
    axes[0].axis('off')

    step = 32
    Y, X = np.mgrid[step // 2:dy.shape[0]:step, step // 2:dx.shape[1]:step]
    axes[1].imshow(mm, cmap='gray') if mm is not None else None
    axes[1].quiver(X, Y, dx[step // 2::step, step // 2::step],
                   dy[step // 2::step, step // 2::step], color='r', scale=200)
    axes[1].set_title('Displacement vectors')
    axes[1].axis('off')
    plt.tight_layout()
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, f'{slice_id}_flow.png'), dpi=150)
        print(f"  saved {slice_id}_flow.png")
    plt.close()


def plot_stages(slice_id, results_dir, save=True):
    """Side-by-side: MM, HE original, HE after stage 1, HE after stage 2."""
    imgs = [
        ('MM (fixed)', _load(slice_id, 'original_mm.png', results_dir)),
        ('HE (moving)', _load(slice_id, 'original_he.png', results_dir)),
        ('HE after stage 1', _load(slice_id, 'stage1_warped.png', results_dir)),
        ('HE after stage 2', _load(slice_id, 'combined_warped.png', results_dir)),
    ]
    if any(im is None for _, im in imgs):
        print(f"  [stages] missing images for {slice_id}")
        return
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, (title, im) in zip(axes, imgs):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, f'{slice_id}_stages.png'), dpi=150)
        print(f"  saved {slice_id}_stages.png")
    plt.close()


def plot_grid(slice_id, results_dir, grid_spacing=64, save=True):
    """Deformation grid overlay on the MM image."""
    flow = _load(slice_id, 'combined_flow.npy', results_dir)
    mm = _load(slice_id, 'original_mm.png', results_dir)
    if flow is None:
        print(f"  [grid] no combined_flow.npy for {slice_id}")
        return
    H, W = flow.shape[1], flow.shape[2]
    yy, xx = np.mgrid[0:H, 0:W]
    map_x = xx + flow[0]
    map_y = yy + flow[1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(mm, cmap='gray') if mm is not None else None
    for y in range(0, H, grid_spacing):
        ax.plot(map_x[y, :], map_y[y, :], 'c', lw=0.5)
    for x in range(0, W, grid_spacing):
        ax.plot(map_x[:, x], map_y[:, x], 'c', lw=0.5)
    ax.set_title('Deformation grid')
    ax.axis('off')
    plt.tight_layout()
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, f'{slice_id}_grid.png'), dpi=150)
        print(f"  saved {slice_id}_grid.png")
    plt.close()


def plot_landmark(slice_id, results_dir, landmarks_path=None, save=True):
    """Landmark overlay on MM: HE landmarks (red), predicted MM (green),
    ground-truth MM landmarks (blue)."""
    flow = _load(slice_id, 'combined_flow.npy', results_dir)
    mm = _load(slice_id, 'original_mm.png', results_dir)
    if flow is None or mm is None:
        print(f"  [landmark] missing data for {slice_id}")
        return
    if landmarks_path is None:
        print("  [landmark] pass --landmarks /your/data/path/landmarks.xlsx to plot landmarks")
        return
    df = load_landmarks(landmarks_path)
    sdf = df[df['slice_id'] == slice_id]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(mm, cmap='gray')
    for _, r in sdf.iterrows():
        he_x, he_y = float(r['HE_X']), float(r['HE_Y'])
        mm_x, mm_y = float(r['M11_X']), float(r['M11_Y'])
        dx, dy = _sample_flow(flow, he_x, he_y)
        pred_x, pred_y = he_x + dx, he_y + dy
        ax.plot(he_x, he_y, 'r.', ms=10)
        ax.plot(pred_x, pred_y, 'g.', ms=10)
        ax.plot(mm_x, mm_y, 'b+', ms=10, mew=1.5)
        ax.plot([pred_x, mm_x], [pred_y, mm_y], 'y-', lw=0.5)
    ax.set_title(f'Landmarks: HE (red), predicted MM (green), GT MM (blue)')
    ax.axis('off')
    plt.tight_layout()
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, f'{slice_id}_landmark.png'), dpi=150)
        print(f"  saved {slice_id}_landmark.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--slice', type=str, required=True, help='slice id, e.g. 461')
    parser.add_argument('--type', type=str, default=None,
                        choices=['flow', 'stages', 'grid', 'landmark'])
    parser.add_argument('--all', action='store_true', help='generate all plot types')
    parser.add_argument('--results_dir', type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--landmarks', type=str, default=None,
                        help='your landmark xlsx path, e.g. /your/data/path/'
                             'landmarks.xlsx (required for --type landmark)')
    args = parser.parse_args()

    fns = {'flow': plot_flow, 'stages': plot_stages,
           'grid': plot_grid, 'landmark': plot_landmark}
    types = list(fns.keys()) if args.all else ([args.type] if args.type else [])
    for t in types:
        if t == 'landmark':
            fns[t](args.slice, args.results_dir, landmarks_path=args.landmarks)
        else:
            fns[t](args.slice, args.results_dir)


if __name__ == '__main__':
    main()
