"""Additional codecs and opt-in boundary dumps for the cross-region experiments.

u8h adapts Learning@home authors and collaborators' MIT-licensed
BlockwiseQuantization (see HIVEMIND_LICENSE.txt):
https://github.com/learning-at-home/hivemind/blob/4bd43b77895019b20d18d81d0d0c1a5ab9a10847/hivemind/compression/quantization.py#L130-L200
SWARM selects BLOCKWISE_8BIT:
https://github.com/yandex-research/swarm/blob/f66855f7266338b0cbad345e12e84c1229c03047/swarm/setup_and_launch_server.sh#L27
Use the original bitsandbytes algorithm on the input device, not uniform int8.
"""
import math
import os
from pathlib import Path

import torch

SR_SEED = 1234
_generators = {}


def sr_generator(device):
    device = torch.device(device)
    if device not in _generators:
        _generators[device] = torch.Generator(device=device).manual_seed(SR_SEED)
    return _generators[device]


def reset_sr():
    _generators.clear()


def make_codecs(base):
    class Nvfp4SR(base._Nvfp4Codec):
        name = 'nvfp4sr'

        def encode(self, x):
            # Keep scales, signs, saturation, padding and wire layout identical to nvfp4.
            blocks, num_blocks = base._blocks(x, self.block)
            block_amax = blocks.abs().amax(dim=1, keepdim=True)
            tensor_scale = base._scale(block_amax.amax().view(1), base._FP4_MAX * base._FP8_MAX)
            block_scale = (block_amax / base._FP4_MAX / tensor_scale).clamp(max=base._FP8_MAX)
            block_scale = torch.nan_to_num(block_scale, nan=0.0).to(torch.float8_e4m3fn)
            effective = block_scale.float() * tensor_scale
            scaled = torch.where(effective > 0, blocks / effective, torch.zeros_like(blocks))
            magnitude = scaled.abs().clamp(max=base._FP4_MAX)
            levels = base._table(base._E2M1_VALUES, blocks.device)
            hi = torch.bucketize(magnitude, levels).clamp(1, len(base._E2M1_VALUES) - 1)
            lo = hi - 1
            prob = ((magnitude - levels[lo]) / (levels[hi] - levels[lo])).clamp(0, 1)
            index = lo + (torch.rand(prob.shape, device=prob.device, dtype=torch.float32,
                                    generator=sr_generator(prob.device)) < prob).long()
            codes = (index | (scaled < 0).long() << 3).to(torch.uint8).view(-1)
            wire = torch.empty(self.packed_nbytes(x.numel()), dtype=torch.uint8, device=x.device)
            wire[:4].view(torch.float32).copy_(tensor_scale)
            wire[4 : 4 + num_blocks].view(torch.float8_e4m3fn).copy_(block_scale.view(-1))
            wire[4 + num_blocks :].copy_(codes[0::2] | (codes[1::2] << 4))
            return wire

    class Int8Tensor(base._Int8Codec):
        name = 'int8t'

        def packed_nbytes(self, numel):
            return 4 + numel

        def encode(self, x):
            flat = x.detach().reshape(-1).float()
            scale = base._scale(flat.abs().amax().view(1), 127.0) if flat.numel() else flat.new_ones(1)
            wire = self.empty_wire(x.shape, x.device)
            wire[:4].view(torch.float32).copy_(scale)
            wire[4:].view(torch.int8).copy_(self._quantize(flat / scale))
            return wire

        def decode(self, wire, shape, dtype):
            return (wire[4:].view(torch.int8).float() * wire[:4].view(torch.float32)).view(shape).to(dtype)

    class HivemindBlockwise:
        name = 'u8h'
        block = 4096
        # Hivemind's payload: two int64 lengths, FP32 absmax, FP32 codebook, uint8 indices.
        # No protobuf metadata: the PP receiver already knows shape and dtype.
        def packed_nbytes(self, numel):
            return 16 + 4 * math.ceil(numel / self.block) + 4 * 256 + numel

        def empty_wire(self, shape, device):
            return torch.empty(self.packed_nbytes(math.prod(shape)), dtype=torch.uint8, device=device)

        def encode(self, x):
            from bitsandbytes.functional import quantize_blockwise
            flat = x.detach().reshape(-1).float().contiguous()
            if not flat.numel():
                raise ValueError('u8h requires a nonempty tensor')
            q, state = quantize_blockwise(flat, blocksize=self.block, nested=False)
            nblocks = math.ceil(flat.numel() / self.block)
            if state.absmax.numel() != nblocks or state.code.numel() != 256 or q.dtype != torch.uint8:
                raise RuntimeError('Unexpected bitsandbytes blockwise layout')
            wire = self.empty_wire(x.shape, x.device)
            wire[:16].view(torch.int64).copy_(torch.tensor([nblocks, 256], dtype=torch.int64, device=x.device))
            end = 16 + 4 * nblocks
            wire[16:end].view(torch.float32).copy_(state.absmax.reshape(-1))
            wire[end:end + 1024].view(torch.float32).copy_(state.code.reshape(-1))
            wire[end + 1024:].copy_(q.reshape(-1))
            return wire

        def decode(self, wire, shape, dtype):
            from bitsandbytes.functional import dequantize_blockwise
            nblocks = math.ceil(math.prod(shape) / self.block)
            end = 16 + 4 * nblocks
            return dequantize_blockwise(
                wire[end + 1024:].contiguous(), absmax=wire[16:end].view(torch.float32),
                code=wire[end:end + 1024].view(torch.float32), blocksize=self.block,
                nested=False,
            ).view(shape).to(dtype)

    return {c.name: c for c in (Nvfp4SR(), Int8Tensor(), HivemindBlockwise())}


_dump = None


def dump_begin(step, pp_rank, pp_size, microbatches):
    global _dump
    directory = os.environ.get('PP_P2P_DUMP_DIR')
    if not directory:
        return
    if _dump is not None or pp_size != 2 or microbatches != 16:
        raise RuntimeError('boundary dump expects PP=2, 16 microbatches, nonnested training steps')
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    _dump = dict(path=path, step=step, rank=rank, direction='fwd' if pp_rank == 0 else 'bwd',
                 count=0, expected=microbatches)


def dump_send(direction, tensor):
    if _dump is None or tensor is None:
        return
    d = _dump
    if direction != d['direction'] or d['count'] >= d['expected']:
        raise RuntimeError(f'Unexpected boundary send: {direction}, {d}')
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (2048, 1, 1280):
        raise RuntimeError(f'Unexpected boundary tensor: {tensor.dtype} {tensor.shape}')
    filename = d['path'] / f"{direction}_step{d['step']:08d}_mb{d['count']:02d}_rank{d['rank']:03d}.pt"
    # No overwrite, no RNG, no autograd graph, no cast. Store the exact BF16 values.
    with filename.open('xb') as f:
        torch.save(tensor.detach().to('cpu').contiguous(), f)
    d['count'] += 1


def dump_end():
    global _dump
    if _dump is None:
        return
    d, _dump = _dump, None
    if d['count'] != d['expected']:
        raise RuntimeError(f"Incomplete boundary dump: {d}")
    print(f"BOUNDARY_DUMP step={d['step']} direction={d['direction']} count={d['count']} path={d['path']}", flush=True)
