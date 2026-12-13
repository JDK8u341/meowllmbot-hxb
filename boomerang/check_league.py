"""Smoke-test the opponent slot mask and batched inference without training."""
from pathlib import Path
import tempfile
import numpy as np
import torch
from league import League


def run(folder, device):
    games = 128
    group = League(folder, games, device)
    x = torch.randn((games * 2, 432), device=device)
    logits = torch.randn((games * 2, 48), device=device)
    untouched = logits.clone()
    group.replace(x, logits)
    learn = torch.arange(games * 2).view(-1, 8)[:, [0, 3, 4, 6, 7]].flatten().to(device)
    torch.testing.assert_close(logits[learn], untouched[learn], rtol=0, atol=0)
    indices = torch.cat((learn, group.rows)).sort().values
    assert torch.equal(indices, torch.arange(games * 2, device=device))

    # Run each archived policy separately in float32 as an independent oracle.
    z = x[group.rows].view(group.n, -1, x.shape[1])
    targets = []
    for j, path in enumerate(sorted(folder.glob('*.npz'))):
        v = z[j, :, :320]
        with np.load(path, allow_pickle=False) as ck:
            for i in (0, 2, 4, 6):
                w = torch.from_numpy(ck[f'{i}.weight']).to(device)
                b = torch.from_numpy(ck[f'{i}.bias']).to(device)
                v = torch.nn.functional.linear(v, w, b)
                if i != 6:
                    v = torch.nn.functional.silu(v)
        targets.append(v + z[j, :, -48:])
    expected = torch.cat(targets)
    actual = logits[group.rows] * group.temperature
    error = ((actual - expected).norm() / expected.norm()).item()
    if error > (0.015 if device == 'cuda' else 1e-5):
        raise AssertionError(error)
    # Recycle exactly one opponent in-place, with distinct source weights.
    from train import model
    actor = model([320, 192, 192, 144, 48], .03).to(device)
    addresses = [t.data_ptr() for pair in group.groups for t in pair]
    group.snapshot(4, actor)
    assert addresses == [t.data_ptr() for pair in group.groups for t in pair]
    after = untouched.clone()
    group.replace(x, after)
    ix = group.rows.view(group.n, -1)[4]
    others = torch.ones(games * 2, device=device, dtype=torch.bool)
    others[ix] = False
    torch.testing.assert_close(after[others], logits[others], rtol=0, atol=0)
    temp = group.temperature.view(group.n, -1, 1)[4]
    with torch.no_grad():
        expected = actor(x[ix, :320])
    observed = after[ix] * temp - x[ix, -48:]
    error2 = ((observed - expected).norm() / expected.norm()).item()
    if error2 > (0.02 if device == 'cuda' else 1e-5):
        raise AssertionError(error2)
    print(device, 'relative RMS', error, 'rotation', error2, 'learning slots unchanged')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(345)
    rng = np.random.default_rng(345)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        dims = [320, 192, 192, 144, 48]
        for j in range(8):
            data = {}
            for k, (a, b) in enumerate(zip(dims, dims[1:])):
                data[f'{2*k}.weight'] = (rng.normal(size=(b, a)) / np.sqrt(a)).astype('f')
                data[f'{2*k}.bias'] = (rng.normal(size=b) * .1).astype('f')
            np.savez(folder / f'{j}.npz', **data)
        run(folder, 'cpu')
        if torch.cuda.is_available():
            run(folder, 'cuda')
