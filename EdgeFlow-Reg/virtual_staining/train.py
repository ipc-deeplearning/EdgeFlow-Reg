"""BBDM training for MM -> HE virtual staining.

Single entry point for both fresh starts and resumes. It does NOT run sampling
or validation mid-training (each sampling pass runs the full 200-step reverse
diffusion and spikes GPU memory -> OOM around ~60 epochs on a 24 GB GPU).
Run `infer.py` then `eval_metrics.py` for evaluation after training.

Examples:
  # fresh start
  python train.py -c configs/MM-HE-BBDM.yaml --gpu_ids 0 --max_epoch 200

  # resume from a checkpoint
  python train.py -c configs/MM-HE-BBDM.yaml \
      --resume_model results/MM_HE_dataset/BrownianBridge/checkpoint/last_model.pth \
      --resume_optim  results/MM_HE_dataset/BrownianBridge/checkpoint/last_optim_sche.pth \
      --gpu_ids 0 --max_epoch 200
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.autonotebook import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import dict2namespace
from runners.utils import get_dataset, weights_init, get_optimizer, make_dir
from runners.base.EMA import EMA
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel


def main():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('-c', '--config', type=str, default='configs/MM-HE-BBDM.yaml')
    parser.add_argument('--resume_model', type=str, default=None,
                        help='model checkpoint to resume from (omit for a fresh start)')
    parser.add_argument('--resume_optim', type=str, default=None,
                        help='optimizer/scheduler checkpoint to resume from')
    parser.add_argument('--gpu_ids', type=str, default='0')
    parser.add_argument('--max_epoch', type=int, default=None,
                        help='override training.n_epochs from the config')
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

    n_epochs = args.max_epoch if args.max_epoch is not None else config.training.n_epochs

    # Model
    model = BrownianBridgeModel(config.model).to(device)
    model.apply(weights_init)
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Resume or fresh start
    start_epoch = 0
    global_step = 0
    if args.resume_model is not None:
        print(f"Loading model: {args.resume_model}")
        model_states = torch.load(args.resume_model, map_location='cpu')
        start_epoch = model_states.get('epoch', 0)
        global_step = model_states.get('step', 0)
        model.load_state_dict(model_states['model'])
        print(f"Resuming from epoch {start_epoch}, step {global_step}")

    # EMA
    use_ema = config.model.EMA.use_ema
    ema = None
    if use_ema:
        ema = EMA(config.model.EMA.ema_decay)
        ema.register(model)
        if args.resume_model is not None and 'ema' in model_states:
            ema.shadow = model_states['ema']
            ema.reset_device(model)

    # Optimizer & scheduler
    optimizer = get_optimizer(config.model.BB.optimizer, model.get_parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer, mode='min', verbose=True,
        threshold_mode='rel', **vars(config.model.BB.lr_scheduler),
    )
    if args.resume_optim is not None:
        print(f"Loading optimizer: {args.resume_optim}")
        optim_states = torch.load(args.resume_optim, map_location='cpu')
        optimizer.load_state_dict(optim_states['optimizer'][0])
        if optim_states.get('scheduler') is not None:
            scheduler.load_state_dict(optim_states['scheduler'][0])

    # Data
    train_dataset, val_dataset, _ = get_dataset(config.data)
    train_loader = DataLoader(train_dataset, batch_size=config.data.train.batch_size,
                              shuffle=True, num_workers=4, drop_last=True)
    iters_per_epoch = len(train_loader)
    print(f"Start from epoch {start_epoch}, step {global_step}, {iters_per_epoch} iters/epoch")

    # Output dirs
    result_path = f'results/{config.data.dataset_name}/{config.model.model_name}'
    ckpt_path = make_dir(os.path.join(result_path, 'checkpoint'))

    accumulate_grad_batches = config.training.accumulate_grad_batches

    try:
        for epoch in range(start_epoch, n_epochs):
            model.train()
            start_time = time.time()
            pbar = tqdm(train_loader, total=iters_per_epoch, smoothing=0.01)

            for train_batch in pbar:
                global_step += 1
                (x, x_name), (x_cond, x_cond_name) = train_batch
                x = x.to(device)
                x_cond = x_cond.to(device)

                if x_cond.shape[1] > 3:
                    y_bridge = x_cond[:, :3, :, :]
                    context = x_cond
                else:
                    y_bridge = x_cond
                    context = None

                loss, _ = model(x, y_bridge, context=context)
                loss.backward()

                if global_step % accumulate_grad_batches == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step(loss)

                pbar.set_description(f"Epoch: [{epoch + 1}/{n_epochs}] step:{global_step} loss:{loss.item():.4f}")

                if use_ema and global_step % config.model.EMA.update_ema_interval == 0:
                    if global_step > config.model.EMA.start_ema_step:
                        ema.update(model, with_decay=True)
                    else:
                        ema.update(model, with_decay=False)

            elapsed = time.time() - start_time
            print(f"Epoch {epoch + 1} done in {elapsed:.0f}s, loss={loss.item():.4f}")

            model_states = {
                'epoch': epoch + 1,
                'step': global_step,
                'model': model.state_dict(),
            }
            if use_ema:
                model_states['ema'] = ema.shadow
            optim_states = {
                'optimizer': [optimizer.state_dict()],
                'scheduler': [scheduler.state_dict()],
            }

            torch.save(model_states, os.path.join(ckpt_path, 'last_model.pth'))
            torch.save(optim_states, os.path.join(ckpt_path, 'last_optim_sche.pth'))

            if (epoch + 1) % config.training.save_interval == 0:
                torch.save(model_states, os.path.join(ckpt_path, f'latest_model_{epoch + 1}.pth'))
                torch.save(optim_states, os.path.join(ckpt_path, f'latest_optim_sche_{epoch + 1}.pth'))
                print(f"Saved checkpoint at epoch {epoch + 1}")

    except Exception as e:
        print(f"Exception: {e}")
        import traceback
        traceback.print_exc()
        torch.save(model_states, os.path.join(ckpt_path, 'last_model.pth'))
        torch.save(optim_states, os.path.join(ckpt_path, 'last_optim_sche.pth'))
        print("Emergency save done")

    print("Training finished")


if __name__ == "__main__":
    main()
