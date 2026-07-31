"""
EdgeFlow-Reg registration entry point.

Runs the two-stage MS-EdgeNCC + Farneback pipeline on every annotated slice,
evaluates landmark TRE at each stage, and saves the displacement fields and
warped images.

Per slice, writes to <out_dir>/<slice_id>/:
    original_mm.png, original_he.png,
    stage1_flow.npy, stage1_warped.png,
    stage2_flow.npy, combined_flow.npy, combined_warped.png,
    metrics.json
and a top-level <out_dir>/metrics.csv summarizing all slices.

The saved stage1_flow.npy / combined_flow.npy are HE->MM forward displacement
fields (sample at an HE landmark: mm_pred = he + flow[he]).

Usage:
    python run_registration.py \
        --mm_dir /your/data/path/MM_2048 \
        --he_dir /your/data/path/HE_2048 \
        --landmarks /your/data/path/landmarks.xlsx
    python run_registration.py ... --num_slices 5 --verbose
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgeflow_reg import (
    get_slice_ids, get_image_paths, load_image_tensor, load_landmarks,
    run_stage1_affine, run_stage2_farneback,
    theta_to_flow, compose_flows, warp_with_flow,
    evaluate_landmarks_he2mm, save_flow_npy, save_image_png,
)

DEFAULT_RESULT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', 'registration')


def process_slice(slice_id, landmarks_df, device, result_dir,
                  mm_dir=None, he_dir=None, verbose=False):
    mm_path, he_path = get_image_paths(slice_id, mm_dir, he_dir)
    if not os.path.exists(mm_path) or not os.path.exists(he_path):
        return None

    mm_t = load_image_tensor(mm_path, is_tif=True, device=device)    # [1,1,H,W] gray
    he_t = load_image_tensor(he_path, is_tif=False, device=device)   # [1,1,H,W] gray
    # HE RGB for color visualization (registration still uses grayscale edges).
    he_rgb = np.array(Image.open(he_path).convert('RGB')).astype(np.float32) / 255.0
    he_t_color = torch.from_numpy(he_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    H, W = mm_t.shape[2], mm_t.shape[3]

    t0 = time.time()

    # === Stage 1: MS-EdgeNCC Affine (fixed=MM, warp HE) ===
    # theta: MM->HE (affine_grid sampling map); he_affine_gray: HE warped to MM space.
    theta, he_affine_gray = run_stage1_affine(he_t, mm_t)

    # HE->MM forward flow for evaluation. theta_to_flow inverts theta.
    flow_s1 = theta_to_flow(theta, H, W, device)                     # HE->MM forward

    # === Stage 2: Farneback in MM space (forward he_affine -> mm) ===
    flow_s2 = run_stage2_farneback(he_affine_gray, mm_t,
                                   edge_type='multi', use_clahe=True)

    # Compose HE->MM forward flow: apply s1 first, then s2  ->  compose_flows(s2, s1).
    flow_combined = compose_flows(flow_s2, flow_s1)                  # HE->MM forward

    dt = time.time() - t0

    # === Visualization (same convention as make_dataset) ===
    # aff_flow: MM->HE backward displacement derived from affine_grid(theta),
    # for use with warp_with_flow (backward sampling).
    with torch.no_grad():
        gy, gx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=device),
            torch.arange(W, dtype=torch.float32, device=device), indexing='ij')
        identity_grid = torch.stack([gx, gy], dim=0).unsqueeze(0)    # [1,2,H,W] pixel coords

        grid_s1 = F.affine_grid(theta, he_t.size(), align_corners=False)
        gp = grid_s1.clone()
        gp[..., 0] = (gp[..., 0] + 1) / 2 * (W - 1)
        gp[..., 1] = (gp[..., 1] + 1) / 2 * (H - 1)
        aff_flow = gp.permute(0, 3, 1, 2) - identity_grid            # MM->HE backward

        # HE color -> MM space (affine), then refine with -flow_s2 (sign fix).
        he_affine_color = warp_with_flow(he_t_color, aff_flow)
        he_warped = warp_with_flow(he_affine_color, -flow_s2)

    # === Evaluation (forward HE->MM; sample at HE landmark) ===
    err_before = evaluate_landmarks_he2mm(landmarks_df, slice_id, None,          H, W, device)
    err_s1     = evaluate_landmarks_he2mm(landmarks_df, slice_id, flow_s1,       H, W, device)
    err_final  = evaluate_landmarks_he2mm(landmarks_df, slice_id, flow_combined, H, W, device)

    # === Save ===
    out = os.path.join(result_dir, slice_id)
    os.makedirs(out, exist_ok=True)
    save_image_png(mm_t.squeeze().cpu().numpy(), os.path.join(out, 'original_mm.png'))
    save_image_png(he_rgb, os.path.join(out, 'original_he.png'))
    save_flow_npy(flow_s1, os.path.join(out, 'stage1_flow.npy'))
    save_image_png(he_affine_color.squeeze().cpu().numpy().transpose(1, 2, 0),
                   os.path.join(out, 'stage1_warped.png'))
    save_flow_npy(flow_s2, os.path.join(out, 'stage2_flow.npy'))
    save_flow_npy(flow_combined, os.path.join(out, 'combined_flow.npy'))
    save_image_png(he_warped.squeeze().cpu().numpy().transpose(1, 2, 0),
                   os.path.join(out, 'combined_warped.png'))

    metrics = {
        'slice_id': slice_id,
        'theta_0_0': float(theta[0, 0, 0].item()),
        'mean_before': float(err_before.mean()),
        'mean_stage1': float(err_s1.mean()),
        'mean_combined': float(err_final.mean()),
        'median_combined': float(np.median(err_final)),
        'success_2px': float((err_final < 2).sum() / len(err_final) * 100),
        'time_s': round(dt, 2),
    }
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    if verbose:
        print(f"  {slice_id}: theta[0,0]={metrics['theta_0_0']:.4f}  "
              f"before={metrics['mean_before']:.3f} -> s1={metrics['mean_stage1']:.3f} -> "
              f"final={metrics['mean_combined']:.3f}  t={dt:.1f}s")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--num_slices', type=int, default=None,
                        help='limit to the first N slices')
    parser.add_argument('--out_dir', type=str, default=DEFAULT_RESULT_DIR,
                        help='output directory for flows, images, and metrics')
    parser.add_argument('--mm_dir', type=str, required=True,
                        help='your MM image dir, e.g. /your/data/path/MM_2048 '
                             '(contains MM<slice_id>/M11.tif)')
    parser.add_argument('--he_dir', type=str, required=True,
                        help='your HE image dir, e.g. /your/data/path/HE_2048 '
                             '(contains HE<slice_id>.jpg)')
    parser.add_argument('--landmarks', type=str, required=True,
                        help='your landmark xlsx path, e.g. /your/data/path/landmarks.xlsx')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    landmarks_df = load_landmarks(args.landmarks)
    slice_ids = get_slice_ids(args.landmarks)
    if args.num_slices:
        slice_ids = slice_ids[:args.num_slices]
    print(f"EdgeFlow-Reg (MS-EdgeNCC + Farneback, HE->MM): {len(slice_ids)} slices")
    os.makedirs(args.out_dir, exist_ok=True)

    all_m = []
    for sid in slice_ids:
        m = process_slice(sid, landmarks_df, device, args.out_dir,
                          mm_dir=args.mm_dir, he_dir=args.he_dir, verbose=args.verbose)
        if m:
            all_m.append(m)

    if all_m:
        df = pd.DataFrame(all_m)
        df.to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
        helped = sum(1 for m in all_m if m['mean_combined'] < m['mean_stage1'])
        print(f"\n  Mean TRE: {df['mean_combined'].mean():.3f}px  "
              f"<2px: {df['success_2px'].mean():.1f}%  "
              f"stage2 helped: {helped}/{len(all_m)}")


if __name__ == '__main__':
    main()
