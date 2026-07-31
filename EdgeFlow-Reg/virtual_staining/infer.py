"""BBDM inference for MM -> HE virtual staining.

Loads a checkpoint, runs the reverse diffusion sampler on the test split, and
writes paired `gt/` + `pred/` PNG folders that `eval_metrics.py` consumes.

Example:
  python infer.py -c configs/MM-HE-BBDM.yaml \
      --checkpoint results/MM_HE_dataset/BrownianBridge/checkpoint/last_model.pth \
      --output_dir infer_results --gpu_ids 0
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import dict2namespace
from runners.utils import get_dataset
from runners.base.EMA import EMA
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
import datasets  # noqa: F401  (registers dataset types)


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('-c', '--config', type=str, default='configs/MM-HE-BBDM.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='infer_results')
    parser.add_argument('--gpu_ids', type=str, default='0')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu_ids}" if torch.cuda.is_available() else "cpu")

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config = dict2namespace(config)

    model = BrownianBridgeModel(config.model).to(device)
    model_states = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(model_states['model'])

    # Apply EMA weights if available
    if config.model.EMA.use_ema and 'ema' in model_states:
        ema = EMA(config.model.EMA.ema_decay)
        ema.register(model)
        ema.shadow = model_states['ema']
        ema.reset_device(model)
        for name, param in model.named_parameters():
            if name in ema.shadow:
                param.data = ema.shadow[name]

    model.eval()

    _, _, test_dataset = get_dataset(config.data)
    print(f"Test samples: {len(test_dataset)}")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, drop_last=False)

    pred_dir = os.path.join(args.output_dir, 'pred')
    gt_dir = os.path.join(args.output_dir, 'gt')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    to_normal = config.data.dataset_config.to_normal

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            (x, x_name), (x_cond, x_cond_name) = batch
            x = x.to(device)
            x_cond = x_cond.to(device)

            if x_cond.shape[1] > 3:
                y_bridge = x_cond[:, :3, :, :]
                context = x_cond
            else:
                y_bridge = x_cond
                context = None

            sample = model.sample(y_bridge, context=context, clip_denoised=False)

            for i in range(x.shape[0]):
                gt = x[i].cpu()
                pred = sample[i].cpu()
                if to_normal:
                    gt = gt.mul(0.5).add(0.5).clamp(0, 1)
                    pred = pred.mul(0.5).add(0.5).clamp(0, 1)
                gt_np = gt.mul(255).permute(1, 2, 0).numpy().astype(np.uint8)
                pred_np = pred.mul(255).permute(1, 2, 0).numpy().astype(np.uint8)
                Image.fromarray(pred_np).save(os.path.join(pred_dir, f'{x_name[i]}.png'))
                Image.fromarray(gt_np).save(os.path.join(gt_dir, f'{x_name[i]}.png'))

    print(f"Saved {len(os.listdir(pred_dir))} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
