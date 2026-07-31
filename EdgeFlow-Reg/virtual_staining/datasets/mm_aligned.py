"""Paired Mueller-matrix -> H&E dataset.

Layout (produced by the registration pipeline, see registration/make_dataset.py):

    {dataset_path}/
        trainA/{slice_id}/patch_{y}_{x}.npy   # MM, shape (H, W, C) uint16
        trainB/{slice_id}/patch_{y}_{x}.png   # H&E, RGB
        testA/  ...                            # (val falls back to test)
        testB/  ...

`A` is the condition (Mueller matrix), `B` is the target (H&E). The dataset
returns ((B, name), (A, name)) to match the BBDM training loop convention.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

from Register import Registers


@Registers.datasets.register_with_name('mm_aligned_npy')
class MMAlignedNpyDataset(Dataset):
    def __init__(self, dataset_config, stage='train'):
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.flip = dataset_config.flip if stage == 'train' else False
        self.to_normal = dataset_config.to_normal
        # Optional channel slice; if unset, use all channels in the .npy.
        self.num_channels = getattr(dataset_config, 'num_channels', None)

        if stage == 'val':
            stage = 'test'

        a_base = os.path.join(dataset_config.dataset_path, f'{stage}A')
        b_base = os.path.join(dataset_config.dataset_path, f'{stage}B')

        self.a_paths = []
        self.b_paths = []
        self.names = []

        for slice_id in sorted(os.listdir(a_base)):
            slice_a_dir = os.path.join(a_base, slice_id)
            slice_b_dir = os.path.join(b_base, slice_id)
            if not os.path.isdir(slice_a_dir):
                continue
            for fname in sorted(os.listdir(slice_a_dir)):
                if not fname.endswith('.npy'):
                    continue
                a_path = os.path.join(slice_a_dir, fname)
                b_path = os.path.join(slice_b_dir, fname.replace('.npy', '.png'))
                if os.path.exists(b_path):
                    self.a_paths.append(a_path)
                    self.b_paths.append(b_path)
                    self.names.append(f'{slice_id}_{fname.replace(".npy", "")}')

        self._length = len(self.a_paths)

    def __len__(self):
        if self.flip:
            return self._length * 2
        return self._length

    def __getitem__(self, i):
        p = 0.0
        if i >= self._length:
            i = i - self._length
            p = 1.0

        try:
            # A: (H, W, C) uint16 -> (C, H, W) float32 [0, 1]
            a = np.load(self.a_paths[i]).astype(np.float32) / 65535.0
            if self.num_channels is not None:
                a = a[..., :self.num_channels]
            a = torch.from_numpy(a).permute(2, 0, 1)

            # B: RGB PNG -> (3, H, W) [0, 1]
            b = Image.open(self.b_paths[i])
            if b.mode != 'RGB':
                b = b.convert('RGB')
            b = transforms.ToTensor()(b)
        except Exception:
            return self.__getitem__(np.random.randint(0, self._length))

        a = F.interpolate(a.unsqueeze(0), size=self.image_size, mode='bilinear', align_corners=False).squeeze(0)
        b = F.interpolate(b.unsqueeze(0), size=self.image_size, mode='bilinear', align_corners=False).squeeze(0)

        if p > 0.5:
            a = torch.flip(a, [2])
            b = torch.flip(b, [2])

        if self.to_normal:
            a = (a - 0.5) * 2.0
            a.clamp_(-1., 1.)
            b = (b - 0.5) * 2.0
            b.clamp_(-1., 1.)

        name = self.names[i]
        return (b, name), (a, name)
