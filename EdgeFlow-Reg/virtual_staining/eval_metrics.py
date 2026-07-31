"""Evaluate MM -> HE virtual staining predictions against ground truth.

Per-image metrics: PSNR, SSIM, MS-SSIM, MAE, LPIPS, DISTS, CW-SSIM
Distributional metrics: FID, KID

`pred_dir` and `gt_dir` must contain matching PNG filenames (as produced by
`infer.py`). Results are printed and written to `--out`.

CW-SSIM: complex Gabor wavelet SSIM (Sampat et al., 2009), pure numpy/scipy.
         scales=(4,8,16,32), norient=4, window=11x11.
DISTS:   official DISTS_pytorch (VGG16-based, bundled weights).
LPIPS:   AlexNet variant.
"""
import argparse
import csv
import multiprocessing as mp
import os

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter
from torchvision import transforms
from tqdm import tqdm

# Heavy / eval-only third-party deps (lpips, pytorch_msssim, torch_fidelity,
# DISTS_pytorch) are imported lazily inside the functions that use them, so that
# `--help` and module import do not require every eval dependency to be present.


# ====================== CW-SSIM (complex Gabor, Sampat 2009) ======================
_BANK = {}


def gabor_bank(shape, scales=(4, 8, 16, 32), norient=4, gamma=0.5, sigma_factor=0.56):
    rows, cols = shape
    cy, cx = rows // 2, cols // 2
    y, x = np.mgrid[-cy:rows - cy, -cx:cols - cx].astype(np.float64)
    filters = []
    for lam in scales:
        sigma = sigma_factor * lam
        for o in range(norient):
            theta = o * np.pi / norient
            ct, st = np.cos(theta), np.sin(theta)
            xp = x * ct + y * st
            yp = -x * st + y * ct
            env = np.exp(-(xp ** 2 + (gamma ** 2) * (yp ** 2)) / (2 * sigma ** 2))
            gab = env * np.exp(1j * 2 * np.pi * xp / lam)
            gab = gab - gab.mean()
            filters.append(np.fft.fft2(np.fft.ifftshift(gab)))
    return filters


def cw_ssim_np(img1, img2, win=11, c=1e-4):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    shp = img1.shape[:2]
    if shp not in _BANK:
        _BANK[shp] = gabor_bank(shp)
    bank = _BANK[shp]

    def ws(a):
        return uniform_filter(a, size=win, mode='reflect') * win * win

    chans = []
    for k in range(img1.shape[2]):
        F1 = np.fft.fft2(img1[..., k])
        F2 = np.fft.fft2(img2[..., k])
        sims = []
        for H in bank:
            r1 = np.fft.ifft2(F1 * H)
            r2 = np.fft.ifft2(F2 * H)
            c1c2 = r1 * np.conj(r2)
            den = ws(np.abs(r1) ** 2) + ws(np.abs(r2) ** 2) + c
            mag = ((2 * ws(np.abs(c1c2)) + c) / den).mean()
            phs = ((2 * np.abs(ws(c1c2)) + c) / den).mean()
            sims.append(mag * phs)
        chans.append(np.mean(sims))
    return float(np.mean(chans))


def _cw_worker(args):
    p1, p2 = args
    try:
        a = np.array(Image.open(p1).convert('RGB'))
        b = np.array(Image.open(p2).convert('RGB'))
        return cw_ssim_np(a, b)
    except Exception:
        return float('nan')


def compute_cw_ssim(pred_dir, gt_dir, files, n_workers=8):
    args = [(os.path.join(pred_dir, f), os.path.join(gt_dir, f)) for f in files]
    with mp.Pool(n_workers) as pool:
        vals = list(tqdm(pool.imap(_cw_worker, args, chunksize=8),
                         total=len(args), desc='  CW-SSIM'))
    return vals


# ====================== GPU per-image metrics ======================
def compute_gpu_metrics(pred_dir, gt_dir, device, batch=16):
    import lpips
    from pytorch_msssim import ms_ssim, ssim
    from DISTS_pytorch.DISTS_pt import DISTS

    files = sorted(set(f for f in os.listdir(pred_dir) if f.endswith('.png'))
                   & set(f for f in os.listdir(gt_dir) if f.endswith('.png')))
    lp = lpips.LPIPS(net='alex').to(device).eval()
    dm = DISTS().to(device).eval()
    to_t = transforms.ToTensor()

    psnr_l, ssim_l, mss_l, mae_l, lp_l, di_l = [], [], [], [], [], []
    buf_p, buf_g = [], []

    def flush():
        if not buf_p:
            return
        P = torch.stack(buf_p).to(device)
        G = torch.stack(buf_g).to(device)
        with torch.no_grad():
            for i in range(P.shape[0]):
                p, g = P[i:i + 1], G[i:i + 1]
                mse = torch.mean((p - g) ** 2)
                psnr_l.append(float('inf') if mse == 0 else 10 * torch.log10(1.0 / mse).item())
                ssim_l.append(ssim(p, g, data_range=1.0, size_average=True).item())
                pp, gg = p, g
                if p.shape[2] < 160:
                    pp = torch.nn.functional.interpolate(p, size=(256, 256), mode='bilinear', align_corners=False)
                    gg = torch.nn.functional.interpolate(g, size=(256, 256), mode='bilinear', align_corners=False)
                mss_l.append(ms_ssim(pp, gg, data_range=1.0, size_average=True).item())
                mae_l.append(torch.mean(torch.abs(p - g)).item())
            lp_l.extend(lp(P * 2 - 1, G * 2 - 1).flatten().tolist())
            di_l.extend(dm(P, G).flatten().tolist())
        buf_p.clear()
        buf_g.clear()

    for f in tqdm(files, desc='  GPU metrics'):
        buf_p.append(to_t(Image.open(os.path.join(pred_dir, f)).convert('RGB')))
        buf_g.append(to_t(Image.open(os.path.join(gt_dir, f)).convert('RGB')))
        if len(buf_p) == batch:
            flush()
    flush()
    return files, psnr_l, ssim_l, mss_l, mae_l, lp_l, di_l


def compute_fid_kid(pred_dir, gt_dir):
    import torch_fidelity

    metrics = torch_fidelity.calculate_metrics(
        input1=gt_dir, input2=pred_dir,
        cuda=torch.cuda.is_available(), fid=True, kid=True,
        isc=False, prc=False, verbose=False,
    )
    return {
        'FID': metrics['frechet_inception_distance'],
        'KID': metrics['kernel_inception_distance_mean'] * 100,
    }


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--pred_dir', type=str, required=True)
    parser.add_argument('--gt_dir', type=str, required=True)
    parser.add_argument('--out', type=str, default='all_metrics.txt')
    parser.add_argument('--name', type=str, default='result')
    parser.add_argument('--gpu_ids', type=str, default='0')
    parser.add_argument('--perimg_csv', type=str, default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_ids}" if torch.cuda.is_available() else "cpu")

    pred_dir, gt_dir = args.pred_dir, args.gt_dir
    if not (os.path.isdir(pred_dir) and os.path.isdir(gt_dir)):
        raise FileNotFoundError(f"pred_dir and gt_dir must exist: {pred_dir}, {gt_dir}")

    print(f"\n{'=' * 60}\nEvaluating: {args.name}\n  pred: {pred_dir}\n  gt:   {gt_dir}\n{'=' * 60}")

    files, psnr_l, ssim_l, mss_l, mae_l, lp_l, di_l = compute_gpu_metrics(pred_dir, gt_dir, device)
    cw_l = compute_cw_ssim(pred_dir, gt_dir, files)
    fid_kid = compute_fid_kid(pred_dir, gt_dir)

    res = {
        'PSNR':    float(np.mean(psnr_l)),
        'SSIM':    float(np.mean(ssim_l)),
        'MS-SSIM': float(np.mean(mss_l)),
        'MAE':     float(np.mean(mae_l)),
        'LPIPS':   float(np.mean(lp_l)),
        'DISTS':   float(np.mean(di_l)),
        'CW-SSIM': float(np.nanmean(cw_l)),
        'FID':     float(fid_kid['FID']),
        'KID':     float(fid_kid['KID']),
        'count':   len(files),
    }

    print(f"\n  {args.name}:")
    for k in ['PSNR', 'SSIM', 'MS-SSIM', 'MAE', 'LPIPS', 'DISTS', 'CW-SSIM', 'FID', 'KID']:
        print(f"    {k:<8}: {res[k]:.4f}")

    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(f'MM-HE Virtual Staining Evaluation: {args.name}\n')
        f.write('=' * 60 + '\n')
        f.write(f'pred: {pred_dir}\ngt:   {gt_dir}\n')
        f.write(f'Per-image metrics averaged over {res["count"]} pairs; FID/KID distributional.\n')
        f.write('CW-SSIM: complex Gabor (Sampat 2009). DISTS: DISTS_pytorch (VGG16). LPIPS: alex.\n\n')
        for k, val in res.items():
            f.write(f'  {k}: {val:.4f}\n')

    if args.perimg_csv:
        with open(args.perimg_csv, 'w', newline='') as fcsv:
            w = csv.writer(fcsv)
            w.writerow(['file', 'PSNR', 'SSIM', 'MS-SSIM', 'MAE', 'LPIPS', 'DISTS', 'CW-SSIM'])
            for i, fn in enumerate(files):
                w.writerow([fn, f'{psnr_l[i]:.4f}', f'{ssim_l[i]:.4f}', f'{mss_l[i]:.4f}',
                            f'{mae_l[i]:.4f}', f'{lp_l[i]:.4f}', f'{di_l[i]:.4f}', f'{cw_l[i]:.4f}'])
        print(f"Saved per-image CSV: {args.perimg_csv}")

    print(f"\nSaved: {args.out}")


if __name__ == '__main__':
    main()
