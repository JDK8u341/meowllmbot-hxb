"""Batched inference for a pool of fixed opponents in PPO training."""
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import silu


class League:
    def __init__(self, folder, games, device='cuda', temperature_scale=1.):
        if not .1 <= temperature_scale <= 10:
            raise ValueError('Invalid temperature scale')
        paths = sorted(Path(folder).glob('*.npz'))
        if not paths or games % 4 or (3 * games // 4) % len(paths):
            raise ValueError('Number of policies must divide the number of opponent seats')
        # Match Env::style.side and train.py's learning-seat mask.
        rows = torch.arange(2 * games).view(-1, 8)[:, [1, 2, 5]].flatten()
        # Interleave models across both seats and style variants.
        generator = torch.Generator().manual_seed(341)
        self.rows = rows[torch.randperm(len(rows), generator=generator)].to(device)
        self.n = len(paths)
        self.groups = []
        models = []
        for path in paths:
            with np.load(path, allow_pickle=False) as file:
                models.append({name: file[name] for name in file.files})
        widths = [320, 192, 192, 144, 48]
        dtype = torch.bfloat16 if str(device).startswith('cuda') else torch.float32
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            w = np.stack([state[f'{2*i}.weight'].T for state in models])
            bias = np.stack([state[f'{2*i}.bias'] for state in models])
            if w.shape != (self.n, a, b) or bias.shape != (self.n, b):
                raise ValueError('Opponent policy has unexpected dimensions')
            if not np.isfinite(w).all() or not np.isfinite(bias).all():
                raise ValueError('Nonfinite opponent policy')
            self.groups.append((torch.as_tensor(w, device=device, dtype=dtype).contiguous(),
                                torch.as_tensor(bias[:, None], device=device, dtype=dtype)))
        self.dtype = dtype
        # More deterministic than self-play, closer to deployed policies.
        temp = torch.linspace(.30, 1., len(rows) // self.n, device=device)
        self.temperature = (temp * temperature_scale).expand(self.n, -1).reshape(-1, 1)

    @torch.no_grad()
    def snapshot(self, slot, actor):
        # Copy into existing storage. CUDA graphs keep pointers to these tensors.
        if not 0 <= slot < self.n:
            raise IndexError('Policy slot out of range')
        for i, (weight, bias) in enumerate(self.groups):
            layer = actor[2 * i]
            weight[slot].copy_(layer.weight.T)
            bias[slot, 0].copy_(layer.bias)

    @torch.no_grad()
    def replace(self, states, logits):
        rival = states.index_select(0, self.rows)
        v = rival[:, :320].reshape(self.n, -1, 320).to(dtype=self.dtype)
        for j, (weight, bias) in enumerate(self.groups):
            v = torch.bmm(v, weight) + bias
            if j+1 < len(self.groups):
                v = silu(v)
        out = (v.reshape(-1, 48).float() + rival[:, -48:]) / self.temperature
        logits.index_copy_(0, self.rows, out)
