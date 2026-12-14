"""Load the exact pre-extension codec module without importing Megatron or CUDA."""
from pathlib import Path
from types import ModuleType
import sys

HERE = Path(__file__).resolve().parent
PATCH = HERE / 'pp_p2p_compression.patch'


def legacy_source():
    name = 'megatron/core/pipeline_parallel/p2p_compression.py'
    section = PATCH.read_text().split(f'diff --git a/{name} b/{name}\n', 1)[1].split('\ndiff --git ', 1)[0]
    lines = section.splitlines()
    hunk = next(i for i, line in enumerate(lines) if line.startswith('@@ '))
    return '\n'.join(line[1:] for line in lines[hunk+1:] if line.startswith('+')) + '\n'


def load_codecs(extended=False):
    name = '_boundary_codec_extended' if extended else '_boundary_codec_legacy'
    mod = ModuleType(name)
    sys.modules[name] = mod
    exec(compile(legacy_source(), str(PATCH), 'exec'), mod.__dict__)
    if extended:
        from p2p_boundary_codecs import make_codecs
        mod.CODECS.update(make_codecs(mod))
    return mod
