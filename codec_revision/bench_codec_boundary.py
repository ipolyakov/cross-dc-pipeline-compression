#!/usr/bin/env python3
import statistics
import torch
from boundary_codec_support import load_codecs
from p2p_boundary_codecs import reset_sr
torch.manual_seed(1234)
x=torch.randn((2048,1,1280),device="cuda",dtype=torch.bfloat16)
c=load_codecs(True).CODECS
print("GPU",torch.cuda.get_device_name(),"torch",torch.__version__,flush=True)
print("codec packed ratio enc_ms dec_ms B*_Mbit/s rel_RMSE",flush=True)
for name in ("nvfp4","nvfp4sr","u8h","int8t"):
    reset_sr()
    codec=c[name]
    for _ in range(20):
        w=codec.encode(x); y=codec.decode(w,x.shape,x.dtype)
    torch.cuda.synchronize()
    times=[]
    for _ in range(100):
        a,b,d=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record();w=codec.encode(x);b.record();y=codec.decode(w,x.shape,x.dtype);d.record();d.synchronize()
        times.append((a.elapsed_time(b),b.elapsed_time(d)))
    enc=statistics.median(t[0] for t in times);dec=statistics.median(t[1] for t in times)
    raw=x.numel()*x.element_size(); packed=w.numel()*w.element_size()
    err=((y.float()-x.float()).square().mean()/x.float().square().mean()).sqrt().item()
    assert torch.isfinite(y).all() and packed==codec.packed_nbytes(x.numel())
    print(f"{name} {packed} {raw/packed:.6f} {enc:.6f} {dec:.6f} {(raw-packed)*8/(enc+dec)/1000:.3f} {err:.8f}",flush=True)
print("BENCH_COMPLETE",flush=True)
