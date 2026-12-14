"""C1-C4: CPU lossless timings and per-tensor codec error statistics.

Usage: python analysis_boundary.py --dump 30000=/path/to/dumps --dump 15000=/path/to/dumps
       --output pp_logs/boundary_codecs.txt
Use --device cuda only after checking both hosts; default CPU.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import statistics
import time

import torch

from boundary_codec_support import load_codecs
from p2p_boundary_codecs import reset_sr

SHAPE = (2048, 1, 1280)
NAMES = ('fp8', 'int8', 'nvfp4', 'nvfp4sr', 'int8t', 'u8h')
PATTERN = re.compile(r'(fwd|bwd)_step(\d+)_mb(\d+)_rank(\d+)\.pt')


def add(rows, key, **metrics):
    for name, value in metrics.items():
        rows[key][name].append(float(value))


def measure(rows, x, codecs, device, lossless):
    assert x.dtype == torch.bfloat16 and tuple(x.shape) == SHAPE
    v = x.to(device=device, dtype=torch.float32)
    flat = v.flatten()
    if not torch.isfinite(flat).all():
        raise ValueError('Nonfinite input tensor')
    rms = flat.square().mean().sqrt()
    centered = flat-flat.mean()
    variance = centered.square().mean()
    if rms.item() == 0 or variance.item() == 0:
        raise ValueError('Zero RMS or variance: metrics undefined')
    blocks = flat.view(-1, 128)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    add(rows, 'C1', rms=rms.item(), amax_over_rms=(flat.abs().max()/rms).item(),
        excess_kurtosis=(centered.pow(4).mean()/variance.square()-3).item(),
        fraction_lt_block_amax_over_14=(blocks.abs()<amax/14).float().mean().item())
    source = x.to(device)
    for name in NAMES:
        if name not in codecs:
            continue
        c = codecs[name]
        wire = c.encode(source)
        decoded = c.decode(wire, source.shape, source.dtype).float()
        assert wire.numel() == c.packed_nbytes(source.numel()) and torch.isfinite(decoded).all()
        add(rows, name, rel_rmse=((decoded-v).square().mean().sqrt()/rms).item(),
            cosine=torch.nn.functional.cosine_similarity(decoded.flatten(), flat, dim=0).item(),
            bytes_per_element=wire.numel()/source.numel())
    if lossless:
        import zstandard as zstd
        import lz4.frame
        data = x.cpu().contiguous().view(torch.uint8).numpy().tobytes()
        for name, enc, dec in (
            ('zstd1', zstd.ZstdCompressor(level=1).compress, zstd.ZstdDecompressor().decompress),
            ('zstd3', zstd.ZstdCompressor(level=3).compress, zstd.ZstdDecompressor().decompress),
            ('lz4', lz4.frame.compress, lz4.frame.decompress),
        ):
            ct, dt = [], []
            for _ in range(3):
                start = time.perf_counter_ns()
                packed = enc(data)
                middle = time.perf_counter_ns()
                unpacked = dec(packed)
                end = time.perf_counter_ns()
                assert unpacked == data
                ct.append((middle-start)/1e6)
                dt.append((end-middle)/1e6)
            add(rows, name, ratio_raw_over_compressed=len(data)/len(packed),
                compress_ms=statistics.median(ct), decompress_ms=statistics.median(dt))


def report(out, title, rows):
    print(f'\n[{title}]', file=out, flush=True)
    for kind, metrics in rows.items():
        print(kind, file=out)
        for name, values in metrics.items():
            sd = statistics.stdev(values) if len(values)>1 else 0.0
            print(f'  {name}: mean={statistics.mean(values):.9g} sd={sd:.9g} n={len(values)}', file=out)
    out.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dump', action='append', default=[], metavar='CHECKPOINT=DIR')
    p.add_argument('--output', type=Path, default=Path('pp_logs/boundary_codecs.txt'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--synthetic-count', type=int, default=32)
    p.add_argument('--skip-u8h', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    codecs = load_codecs(True).CODECS
    if args.skip_u8h:
        codecs.pop('u8h')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        print(f'torch={torch.__version__} device={args.device} threads={args.threads}', file=out)
        if not args.skip_u8h:
            import bitsandbytes
            print(f'bitsandbytes={bitsandbytes.__version__}', file=out)
        else:
            print('PARTIAL: u8h skipped explicitly', file=out)
        print('sd=sample SD across tensors; lossless times=median of 3 CPU runs per tensor; ratio=raw/compressed', file=out)
        if not args.dump:
            print('NO REAL DUMPS SUPPLIED; synthetic results only', file=out)
        for item in args.dump:
            ckpt, directory = item.split('=', 1)
            ckpt = int(ckpt)
            paths = defaultdict(list)
            keys = defaultdict(set)
            for path in sorted(Path(directory).glob('*.pt')):
                m = PATTERN.fullmatch(path.name)
                if m is None:
                    raise ValueError(f'Unexpected filename: {path}')
                direction, step, mb, rank = m.groups()
                key = int(step), int(mb)
                if key in keys[direction]:
                    raise ValueError(f'Duplicate tensor: {path}')
                keys[direction].add(key)
                paths[direction].append(path)
            expected = {(step, mb) for step in (ckpt+1, ckpt+2) for mb in range(16)}
            for direction in ('fwd', 'bwd'):
                if keys[direction] != expected:
                    raise ValueError(f'{directory} {direction}: expected 32 unique tensors, got {len(keys[direction])}')
                rows = defaultdict(lambda: defaultdict(list))
                reset_sr()
                for path in paths[direction]:
                    measure(rows, torch.load(path, map_location='cpu', weights_only=True),
                            codecs, args.device, True)
                report(out, f'checkpoint={ckpt} direction={direction}', rows)
        reset_sr()
        gen = torch.Generator(device='cpu').manual_seed(1234)
        rows = defaultdict(lambda: defaultdict(list))
        for _ in range(args.synthetic_count):
            x = torch.randn(SHAPE, generator=gen).to(torch.bfloat16)
            measure(rows, x, codecs, args.device, False)
        rows.pop('C1')
        report(out, 'C4 synthetic Gaussian BF16', rows)
        print('\nCOMPLETE' if args.dump and not args.skip_u8h else '\nPARTIAL', file=out)
    print(args.output.read_text(), end='')


if __name__ == '__main__':
    main()
