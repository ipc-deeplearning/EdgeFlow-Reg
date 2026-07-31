"""
EdgeFlow-Reg: two-stage cross-modal deformable registration between label-free
Mueller matrix (MM) microscopy and H&E histopathology images.

This module is the core algorithm library. It implements:

  Stage 1 - MS-EdgeNCC affine
      Multi-scale Sobel edges (scales 1, 2, 4) + global normalized
      cross-correlation, optimized with Adam (lr=1e-3, 300 iters, cosine
      annealing) to estimate a 2x3 affine that warps the HE (moving) image to
      match the MM (fixed) image in an edge-derived structural space.

  Stage 2 - edge-space Farneback refinement
      Farneback optical flow on Sobel edge maps (multi-scale + 5x5 Gaussian
      smoothing + CLAHE) between the affine-aligned HE and the fixed MM, both
      in MM space, producing a dense residual displacement field.

The two stages are composed into a single HE->MM forward displacement field,
which is used both to warp the HE image and to transform HE landmarks into MM
space for target registration error (TRE) evaluation.

Reference:
    J. Xu et al., "EdgeFlow-Reg: Pixel-Level Cross-Modal Registration of
    Label-Free and Histopathology Images for High-Fidelity Virtual Staining."

Convention notes (important):
  * Fixed = MM (M11 channel), moving = HE. HE is warped into the MM frame.
  * theta returned by run_stage1_affine is the affine_grid sampling map
    (MM->HE); theta_to_flow(theta) inverts it to a HE->MM forward flow.
  * warp_with_flow performs backward sampling (out[p] = img[p + flow[p]]).
    Farneback returns a forward flow, so warping an image by the stage-2
    residual requires the NEGATED flow: warp_with_flow(img, -flow_s2).
  * Landmark evaluation transforms HE landmarks to MM space
    (mm_pred = he + flow_he2mm[he]) and compares against MM landmarks.
"""
import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from PIL import Image


# ============================================================
# Paths
# ============================================================
# No data is shipped with this repository. Supply your own image and landmark
# paths via the CLI (--mm_dir, --he_dir, --landmarks); the functions below
# require them explicitly. Expected layout under your data path:
#     <mm_dir>/MM<slice_id>/M11.tif      e.g. /your/data/MM_2048/MM2-3-1/M11.tif
#     <he_dir>/HE<slice_id>.jpg          e.g. /your/data/HE_2048/HE2-3-1.jpg
#     <landmarks>                        e.g. /your/data/landmarks.xlsx


def get_image_paths(slice_id, mm_dir, he_dir):
    """Return (mm_path, he_path) for a given slice id like '2-3-1'.

    ``mm_dir`` / ``he_dir`` are your data directories (see layout above).
    """
    a, b, c = slice_id[0], slice_id[1], slice_id[2]
    mm_path = os.path.join(mm_dir, f"MM{a}-{b}-{c}", "M11.tif")
    he_path = os.path.join(he_dir, f"HE{a}-{b}-{c}.jpg")
    return mm_path, he_path


def load_landmarks(path):
    """Load landmark pairs from an Excel file at ``path`` (your data path).

    Expected columns: ``Name, M11_X, M11_Y, HE_X, HE_Y``. The slice id is taken
    from ``Name[1:4]`` (e.g. ``'S2-3-1'`` -> ``'2-3-1'``).
    """
    df = pd.read_excel(path)
    df['slice_id'] = df['Name'].str[1:4]
    return df


def get_slice_ids(path):
    """Slice ids found in the landmark file at ``path`` (in sorted order)."""
    return sorted(load_landmarks(path)['slice_id'].unique())


def discover_slices(mm_dir):
    """Discover available slice ids by listing ``MM{slice_id}/`` subdirectories
    that contain an ``M11.tif``. Used to iterate over all available image pairs
    without a hard-coded slice list."""
    if not os.path.isdir(mm_dir):
        return []
    slices = []
    for name in sorted(os.listdir(mm_dir)):
        if name.startswith('MM'):
            p = os.path.join(mm_dir, name)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, 'M11.tif')):
                slices.append(name[2:])
    return slices


# ============================================================
# Image Loading
# ============================================================
def load_image(path, is_tif=False):
    """Load an image as float32 in [0, 1].

    MM (tif, 16-bit) is min-max normalized; HE (jpg) is converted to grayscale
    luminance and divided by 255. No histogram equalization is applied.
    """
    if is_tif:
        img = np.array(Image.open(path)).astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    else:
        img = np.array(Image.open(path).convert('L')).astype(np.float32) / 255.0
    return img


def load_image_tensor(path, is_tif=False, device='cuda'):
    img = load_image(path, is_tif)
    return torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)


# ============================================================
# Edge Extraction
# ============================================================
def _sobel_kernels(device):
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                      dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                      dtype=torch.float32, device=device).view(1, 1, 3, 3)
    return sx, sy


def single_scale_edge(x):
    """Sobel gradient magnitude at native resolution."""
    sx, sy = _sobel_kernels(x.device)
    return torch.sqrt(F.conv2d(x, sx, padding=1) ** 2 +
                      F.conv2d(x, sy, padding=1) ** 2 + 1e-8)


def multi_scale_edge(x, scales=(1, 2, 4)):
    """Multi-scale Sobel edges: extract at each downsampled scale, resize back,
    and average. Coarser scales widen structural responses and suppress
    modality-specific high-frequency patterns."""
    sx, sy = _sobel_kernels(x.device)
    edges = []
    for s in scales:
        xs = x if s == 1 else F.interpolate(x, scale_factor=1.0 / s,
                                            mode='bilinear', align_corners=False)
        e = torch.sqrt(F.conv2d(xs, sx, padding=1) ** 2 +
                       F.conv2d(xs, sy, padding=1) ** 2 + 1e-8)
        if s > 1:
            e = F.interpolate(e, size=x.shape[2:], mode='bilinear', align_corners=False)
        edges.append(e)
    return torch.stack(edges).mean(dim=0)


# ============================================================
# NCC Loss
# ============================================================
def global_ncc_loss(fixed, moving):
    """Global normalized cross-correlation (maximized -> returns negative)."""
    f_norm = (fixed - fixed.mean()) / (fixed.std() + 1e-8)
    m_norm = (moving - moving.mean()) / (moving.std() + 1e-8)
    return -(f_norm * m_norm).mean()


# ============================================================
# Stage 1: MS-EdgeNCC Affine (fixed=MM, moving=HE)
# ============================================================
def run_stage1_affine(he_tensor, mm_tensor, num_iters=300, lr=1e-3):
    """MS-EdgeNCC affine registration, correct direction.

    fixed = MM, moving = HE. The HE image is warped so that its multi-scale
    edges match the MM edges under global NCC. Optimized with Adam + cosine
    annealing. The best-loss theta is kept.

    Args:
        he_tensor: [1, 1, H, W] moving (HE, grayscale).
        mm_tensor: [1, 1, H, W] fixed (MM, M11 grayscale).
    Returns:
        theta: [1, 2, 3] affine_grid sampling map (MM->HE). Invert via
            theta_to_flow to get a HE->MM forward displacement field.
        he_affine: [1, 1, H, W] HE warped into MM space.
    """
    device = mm_tensor.device
    edge_fixed = multi_scale_edge(mm_tensor, scales=(1, 2, 4))

    theta = torch.eye(2, 3, device=device).unsqueeze(0).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([theta], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_iters)

    best_loss = float('inf')
    best_theta = theta.clone().detach()

    for _ in range(num_iters):
        grid = F.affine_grid(theta, he_tensor.size(), align_corners=False)
        warped = F.grid_sample(he_tensor, grid, align_corners=False,
                               mode='bilinear', padding_mode='border')
        edge_warped = multi_scale_edge(warped, scales=(1, 2, 4))
        loss = global_ncc_loss(edge_fixed, edge_warped)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_theta = theta.clone().detach()

    with torch.no_grad():
        grid = F.affine_grid(best_theta, he_tensor.size(), align_corners=False)
        he_affine = F.grid_sample(he_tensor, grid, align_corners=False,
                                  mode='bilinear', padding_mode='border')

    return best_theta, he_affine


# ============================================================
# Stage 2: Farneback on Edge Maps (in MM space)
# ============================================================
def run_stage2_farneback(he_affine, mm_tensor, edge_type='multi',
                         use_clahe=True, blur_ksize=5):
    """Edge-space Farneback refinement in MM space.

    Computes a dense residual displacement field between the edges of the
    affine-aligned HE and the fixed MM (both already in MM space). Farneback
    parameters: pyr_scale=0.5, levels=2, winsize=127, iterations=10,
    poly_n=7, poly_sigma=3.0.

    Args:
        he_affine: [1, 1, H, W] HE after stage-1 affine warp (in MM space).
        mm_tensor: [1, 1, H, W] original MM (target).
    Returns:
        flow: [1, 2, H, W] forward displacement (he_affine -> mm). Negate it
            when warping an image with warp_with_flow (backward sampling).
    """
    device = mm_tensor.device

    if edge_type == 'multi':
        edge_moving = multi_scale_edge(he_affine, scales=(1, 2))
        edge_fixed = multi_scale_edge(mm_tensor, scales=(1, 2))
    else:
        edge_moving = single_scale_edge(he_affine)
        edge_fixed = single_scale_edge(mm_tensor)

    e_mn = (edge_moving.squeeze().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    e_fn = (edge_fixed.squeeze().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    if blur_ksize > 0:
        e_mn = cv2.GaussianBlur(e_mn, (blur_ksize, blur_ksize), 0)
        e_fn = cv2.GaussianBlur(e_fn, (blur_ksize, blur_ksize), 0)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        e_mn = clahe.apply(e_mn)
        e_fn = clahe.apply(e_fn)

    # Farneback: prev = edge(he_affine), next = edge(mm). Returns forward flow.
    flow_cv = cv2.calcOpticalFlowFarneback(e_mn, e_fn, None,
                                           0.5, 2, 127, 10, 7, 3.0, 0)
    flow_tensor = torch.from_numpy(flow_cv.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    return flow_tensor


# ============================================================
# Affine -> Flow Conversion & Composition
# ============================================================
def theta_to_flow(theta, H, W, device):
    """Convert 2x3 affine theta (MM->HE sampling map) to a dense HE->MM forward
    displacement field [1, 2, H, W] in pixel coordinates."""
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing='ij'
    )
    x_norm = 2.0 * grid_x / (W - 1) - 1.0
    y_norm = 2.0 * grid_y / (H - 1) - 1.0
    ones = torch.ones_like(x_norm)
    grid_homo = torch.stack([x_norm, y_norm, ones], dim=0)  # [3, H, W]

    theta_3x3 = torch.eye(3, device=device)
    theta_3x3[:2, :] = theta.squeeze(0)
    theta_inv = torch.inverse(theta_3x3)[:2, :]

    src = torch.matmul(theta_inv, grid_homo.view(3, -1)).view(2, H, W)
    src_x = (src[0] + 1.0) * (W - 1) / 2.0
    src_y = (src[1] + 1.0) * (H - 1) / 2.0

    flow_x = src_x - grid_x
    flow_y = src_y - grid_y
    return torch.stack([flow_x, flow_y], dim=0).unsqueeze(0)


def compose_flows(flow_1, flow_2):
    """Compose two displacement fields: apply flow_2 first, then flow_1
    (i.e. flow_1 ∘ flow_2). Returns the composed field."""
    B, _, H, W = flow_1.shape
    device = flow_1.device
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing='ij'
    )
    identity = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)

    grid_2 = identity + flow_2
    grid_2_norm = grid_2.clone()
    grid_2_norm[:, 0] = 2.0 * grid_2_norm[:, 0] / (W - 1) - 1.0
    grid_2_norm[:, 1] = 2.0 * grid_2_norm[:, 1] / (H - 1) - 1.0
    grid_2_norm = grid_2_norm.permute(0, 2, 3, 1)

    flow_1_warped = F.grid_sample(flow_1, grid_2_norm, align_corners=False,
                                  mode='bilinear', padding_mode='border')
    return flow_1_warped + flow_2


# ============================================================
# Warp Image with Flow
# ============================================================
def warp_with_flow(image, flow):
    """Warp image by displacement flow [1, 2, H, W] via backward sampling:
    out[p] = image[p + flow[p]]. Bilinear interpolation, border padding."""
    B, C, H, W = image.shape
    device = image.device
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing='ij'
    )
    identity = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
    grid = identity + flow
    grid_norm = grid.clone()
    grid_norm[:, 0] = 2.0 * grid_norm[:, 0] / (W - 1) - 1.0
    grid_norm[:, 1] = 2.0 * grid_norm[:, 1] / (H - 1) - 1.0
    grid_norm = grid_norm.permute(0, 2, 3, 1)
    return F.grid_sample(image, grid_norm, align_corners=False,
                         mode='bilinear', padding_mode='border')


# ============================================================
# Landmark Evaluation (HE -> MM)
# ============================================================
def sample_flow_at_point(flow, x, y):
    """Bilinear-sample flow [1, 2, H, W] at float position (x, y)."""
    H, W = flow.shape[2], flow.shape[3]
    xi, yi = int(np.floor(x)), int(np.floor(y))
    if xi < 0 or xi >= W - 1 or yi < 0 or yi >= H - 1:
        return 0.0, 0.0
    xf, yf = x - xi, y - yi
    f = flow.squeeze(0).cpu().numpy()
    dx = (f[0, yi, xi] * (1 - xf) * (1 - yf) + f[0, yi, xi + 1] * xf * (1 - yf) +
          f[0, yi + 1, xi] * (1 - xf) * yf + f[0, yi + 1, xi + 1] * xf * yf)
    dy = (f[1, yi, xi] * (1 - xf) * (1 - yf) + f[1, yi, xi + 1] * xf * (1 - yf) +
          f[1, yi + 1, xi] * (1 - xf) * yf + f[1, yi + 1, xi + 1] * xf * yf)
    return float(dx), float(dy)


def evaluate_landmarks_he2mm(landmarks_df, slice_id, flow_he2mm, H, W, device):
    """TRE for the HE->MM direction.

    MM landmarks are ground truth. Each HE landmark is transformed to MM space
    using the forward HE->MM flow (mm_pred = he + flow[he]) and compared to the
    corresponding MM landmark. Pass flow_he2mm=None for the unregistered
    baseline (HE landmark stays put).
    """
    slice_df = landmarks_df[landmarks_df['slice_id'] == slice_id]
    if len(slice_df) == 0:
        return None

    errors = []
    for _, row in slice_df.iterrows():
        he_x, he_y = row['HE_X'], row['HE_Y']
        mm_x, mm_y = row['M11_X'], row['M11_Y']

        if flow_he2mm is not None:
            dx, dy = sample_flow_at_point(flow_he2mm, he_x, he_y)
            pred_x, pred_y = he_x + dx, he_y + dy
        else:
            pred_x, pred_y = he_x, he_y

        errors.append(np.sqrt((pred_x - mm_x) ** 2 + (pred_y - mm_y) ** 2))

    return np.array(errors)


# ============================================================
# Save Utilities
# ============================================================
def save_flow_npy(flow, path):
    """Save flow [1, 2, H, W] (or [2, H, W]) as .npy."""
    if isinstance(flow, np.ndarray):
        arr = flow
    else:
        arr = flow.squeeze(0).cpu().numpy()
    np.save(path, arr)


def save_image_png(img_array, path):
    """Save a float32 [0, 1] image (2D or HWC) as uint8 PNG."""
    img_uint8 = (img_array * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(path)
