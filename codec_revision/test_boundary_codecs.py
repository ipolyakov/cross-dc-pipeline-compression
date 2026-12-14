"""A4: standalone CPU or explicitly requested CUDA checks."""
import argparse
import hashlib
import torch

from boundary_codec_support import load_codecs
from p2p_boundary_codecs import reset_sr

SHAPE = (2048, 1, 1280)


def raw(t):
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def rng_state(device):
    return (torch.random.get_rng_state().clone(),
            torch.cuda.get_rng_state(device).clone() if device.type == 'cuda' else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--skip-u8h', action='store_true', help='explicit partial check without bitsandbytes')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    print(f'torch={torch.__version__} device={device} threads={args.threads}', flush=True)
    old, new = load_codecs(), load_codecs(True)
    gen = torch.Generator(device='cpu').manual_seed(1234)
    for shape in (SHAPE, (129,), (17,), (1,)):
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(shape, generator=gen).to(device=device, dtype=dtype)
            for name in ('none', 'fp8', 'int8', 'nvfp4'):
                w1 = old.encode(old.CODECS.get(name), x)
                w2 = new.encode(new.CODECS.get(name), x)
                assert raw(w1) == raw(w2), (name, shape, dtype)
                if name != 'none':
                    assert raw(old.CODECS[name].decode(w1, shape, dtype)) == raw(new.CODECS[name].decode(w2, shape, dtype))
                print(f'legacy {name} {shape} {dtype}: bytes={len(raw(w1))} SHA256={hashlib.sha256(raw(w1)).hexdigest()} MATCH')
    x = torch.randn(SHAPE, generator=gen).to(device=device, dtype=torch.bfloat16)
    ref = x.float()
    n = x.numel()
    expected = {'nvfp4sr': 4 + 9 * ((n+15)//16), 'int8t': n+4,
                'u8h': n+16+1024+4*((n+4095)//4096)}
    for name in expected:
        if name == 'u8h' and args.skip_u8h:
            print('u8h SKIPPED explicitly')
            continue
        c = new.CODECS[name]
        wire = c.encode(x)
        y = c.decode(wire, x.shape, x.dtype)
        assert wire.dtype == torch.uint8 and wire.numel() == expected[name] == c.packed_nbytes(n)
        assert c.empty_wire(x.shape, device).numel() == expected[name]
        assert y.dtype == x.dtype and y.shape == x.shape and torch.isfinite(y).all()
        print(f'{name}: bytes={wire.numel()} finite=True RMSE={(y.float()-ref).square().mean().sqrt().item():.9g}')
    reset_sr()
    before = rng_state(device)
    sr = new.CODECS['nvfp4sr']
    # Accumulate FP32 to avoid BF16 rounding of the empirical mean.
    total = torch.zeros_like(ref)
    for i in range(1000):
        total += sr.decode(sr.encode(x), x.shape, torch.float32)
    after = rng_state(device)
    assert torch.equal(before[0], after[0])
    if before[1] is not None:
        assert torch.equal(before[1], after[1])
    nearest = new.CODECS['nvfp4']
    nearest_err = (nearest.decode(nearest.encode(x), x.shape, torch.float32)-ref).square().mean().sqrt().item()
    mean_err = (total/1000-ref).square().mean().sqrt().item()
    assert mean_err < nearest_err
    reset_sr()
    a = sr.encode(x)
    reset_sr()
    assert torch.equal(a, sr.encode(x))
    print(f'nvfp4sr: 1000 draws mean RMSE={mean_err:.9g}; nearest RMSE={nearest_err:.9g}; RNG unchanged; seed reproducible')
    print('A4 PARTIAL (u8h skipped)' if args.skip_u8h else 'A4 ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
