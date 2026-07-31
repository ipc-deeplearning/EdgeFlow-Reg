"""
Build the aligned patch dataset for BBDM virtual staining.

Runs EdgeFlow-Reg on each slice, warps the HE image into the MM frame, then
tiles both the (un-warped) 16-channel Mueller matrix and the registered HE
image into 256x256 patches with 50% overlap. Output layout matches what the
BBDM data loader expects:

    <out_dir>/
        trainA/{slice}/patch_{y}_{x}.npy   # MM, (256, 256, 16) uint16
        trainB/{slice}/patch_{y}_{x}.png   # registered HE, RGB
        testA/  ...
        testB/  ...

A = condition (MM), B = target (HE). Point the BBDM config at <out_dir>
(`data.dataset_config.dataset_path`), which defaults to ../data/MM_HE.

Usage:
    python make_dataset.py \
        --mm_dir /your/data/path/MM_2048 \
        --he_dir /your/data/path/HE_2048
    python make_dataset.py ... --slices 2-3-1,2-3-2
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import tifffile
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgeflow_reg import (
    run_stage1_affine, run_stage2_farneback, warp_with_flow, discover_slices,
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PATCH, STRIDE = 256, 128
DEFAULT_OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'MM_HE')

# Standard 4x4 Mueller matrix channels (M11 is used as the grayscale/edge image).
MM_CHANNELS = ['M11', 'M12', 'M13', 'M14', 'M21', 'M22', 'M23', 'M24',
               'M31', 'M32', 'M33', 'M34', 'M41', 'M42', 'M43', 'M44']


def process_slice(sid, data_mm, data_he, out_dir):
    mm_dir = os.path.join(data_mm, f'MM{sid}')
    he_path = os.path.join(data_he, f'HE{sid}.jpg')
    if not os.path.exists(mm_dir) or not os.path.exists(he_path):
        return 0

    # Load 16-channel MM (kept as uint16; the BBDM loader divides by 65535).
    chs = [tifffile.imread(os.path.join(mm_dir, f'{cn}.tif')) for cn in MM_CHANNELS]
    mm_u16 = np.stack(chs, axis=-1)                                  # (H, W, 16) uint16
    H, W = mm_u16.shape[:2]

    he_rgb = np.array(Image.open(he_path).convert('RGB')).astype(np.float32) / 255.0
    he_gray = np.array(Image.open(he_path).convert('L')).astype(np.float32) / 255.0
    mm_gray = mm_u16[..., 0].astype(np.float32)
    mm_gray = (mm_gray - mm_gray.min()) / (mm_gray.max() - mm_gray.min() + 1e-8)

    mm_t = torch.from_numpy(mm_gray).unsqueeze(0).unsqueeze(0).to(DEVICE)
    he_t = torch.from_numpy(he_gray).unsqueeze(0).unsqueeze(0).to(DEVICE)
    he_c = torch.from_numpy(he_rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    t0 = time.time()

    # Stage 1: MS-EdgeNCC affine (fixed=MM, warp HE).
    theta, he_affine_gray = run_stage1_affine(he_t, mm_t)

    # MM->HE backward displacement from affine_grid(theta), for warp_with_flow.
    with torch.no_grad():
        gy, gx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=DEVICE),
            torch.arange(W, dtype=torch.float32, device=DEVICE), indexing='ij')
        ident = torch.stack([gx, gy], dim=0).unsqueeze(0)
        gs = F.affine_grid(theta, he_t.size(), align_corners=False)
        gp = gs.clone()
        gp[..., 0] = (gp[..., 0] + 1) / 2 * (W - 1)
        gp[..., 1] = (gp[..., 1] + 1) / 2 * (H - 1)
        aff_flow = gp.permute(0, 3, 1, 2) - ident

    he_s1_color = warp_with_flow(he_c, aff_flow)

    # Stage 2: edge-space Farneback refinement; negate flow for backward warp.
    flow_s2 = run_stage2_farneback(he_affine_gray, mm_t,
                                   edge_type='multi', use_clahe=True)
    he_final = warp_with_flow(he_s1_color, -flow_s2)
    he_final_np = np.clip(he_final.squeeze().permute(1, 2, 0).cpu().numpy(), 0, 1)
    dt = time.time() - t0

    # Tile into patches (test split every 10th patch, else train).
    count, pi = 0, 0
    for y in range(0, H - PATCH + 1, STRIDE):
        for x in range(0, W - PATCH + 1, STRIDE):
            split = 'test' if pi % 10 == 9 else 'train'
            pn = f'patch_{y}_{x}'
            mp = mm_u16[y:y + PATCH, x:x + PATCH]                     # uint16
            hp = (he_final_np[y:y + PATCH, x:x + PATCH] * 255).astype(np.uint8)

            os.makedirs(os.path.join(out_dir, f'{split}A', sid), exist_ok=True)
            os.makedirs(os.path.join(out_dir, f'{split}B', sid), exist_ok=True)
            np.save(os.path.join(out_dir, f'{split}A', sid, f'{pn}.npy'), mp)
            Image.fromarray(hp).save(os.path.join(out_dir, f'{split}B', sid, f'{pn}.png'))
            count += 1
            pi += 1

    print(f'  {sid}: {count} patches ({dt:.1f}s)')
    return count


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--mm_dir', type=str, required=True,
                        help='your MM image dir, e.g. /your/data/path/MM_2048 '
                             '(contains MM<slice_id>/M11.tif)')
    parser.add_argument('--he_dir', type=str, required=True,
                        help='your HE image dir, e.g. /your/data/path/HE_2048 '
                             '(contains HE<slice_id>.jpg)')
    parser.add_argument('--out_dir', type=str, default=DEFAULT_OUT_DIR,
                        help='output dataset directory (default ../data/MM_HE, '
                             'matches the BBDM config dataset_path)')
    parser.add_argument('--slices', type=str, default=None,
                        help='comma-separated slice ids to use (default: all '
                             'discovered under mm_dir, e.g. "2-3-1,2-3-2")')
    args = parser.parse_args()

    data_mm = args.mm_dir
    data_he = args.he_dir
    if args.slices:
        slices = [s.strip() for s in args.slices.split(',') if s.strip()]
    else:
        slices = discover_slices(data_mm)
    if not slices:
        print(f'No slices found under {data_mm}. Expected MM<slice_id>/M11.tif subdirs.')
        return
    print(f'Device: {DEVICE}, slices: {len(slices)}, out: {args.out_dir}')
    total = 0
    for i, sid in enumerate(slices):
        total += process_slice(sid, data_mm, data_he, args.out_dir)
        if (i + 1) % 10 == 0:
            print(f'  [{i + 1}/{len(slices)}] {total} patches')
    print(f'Done: {total} patches')


if __name__ == '__main__':
    main()
