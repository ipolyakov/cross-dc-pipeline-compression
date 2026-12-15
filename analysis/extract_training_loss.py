#!/usr/bin/env python3
"""Extract measured seed-1234 loss; standard library, no GPU or TensorBoard dependency.
Inputs are five run folders with output and tensorboard/events.out.tfevents.*.
The per-step source is the float32 simple_value of the TensorBoard 'lm loss' tag.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import struct
from compute_ma1000_threshold import LABELS, calculate, load_series

RUNS = dict(zip(LABELS, ('loss30k-none','loss30k-fp8','loss30k-int8','loss30k-nvfp4','nvfp4-sr-1234')))
TRAIN = re.compile(r'^\s*iteration\s+(\d+)/\s*30000\s*\|[^\n]*?\| lm loss:\s*([\d.Ee+-]+)', re.M)
VAL = re.compile(r'^\s*validation loss at iteration (\d+)\s*\| lm loss value:\s*([\d.Ee+-]+)', re.M)


def need(condition, message):
    if not condition:
        raise ValueError(str(message))


def csv_series(path, data, stride):
    with path.open('w', newline='') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(['step',*LABELS])
        for i in range(stride,30001,stride):
            w.writerow([i,*[data[k][i] for k in LABELS]])


def parse_stdout(path):
    s=path.read_text(errors='strict')
    out=[]
    for pattern,stride in ((TRAIN,10),(VAL,500)):
        rows=pattern.findall(s)
        need([int(i) for i,v in rows]==list(range(stride,30001,stride)), f'Unexpected steps in {path} stride={stride}')
        need(all(math.isfinite(float(v)) for i,v in rows),f'Nonfinite loss in {path}')
        out.append({int(i):v for i,v in rows})
    return out


def varint(b,i):
    v=0
    for n in range(10):
        need(i<len(b),'Truncated protobuf varint')
        x=b[i];i+=1;v|=(x&127)<<(7*n)
        if x<128: return v,i
    raise ValueError('Oversized varint')


def fields(b):
    i=0
    while i<len(b):
        key,i=varint(b,i); number,wire=key>>3,key&7
        if wire==0: value,i=varint(b,i)
        elif wire==1: value=b[i:i+8];i+=8
        elif wire==2:
            size,i=varint(b,i);value=b[i:i+size];i+=size
        elif wire==5: value=b[i:i+4];i+=4
        else: raise ValueError(f'Unsupported protobuf wire type {wire}')
        need(i<=len(b),'Truncated protobuf value')
        yield number,wire,value


def event_losses(path):
    with path.open('rb') as f:
        while True:
            header=f.read(12)
            if not header: return
            need(len(header)==12,f'Truncated TFRecord header: {path}')
            size=struct.unpack_from('<Q',header)[0]
            need(size<100_000_000,'Invalid TFRecord size')
            raw=f.read(size);crc=f.read(4)
            need(len(raw)==size and len(crc)==4,f'Truncated TFRecord: {path}')
            # The record layout is read directly. No TensorBoard process is started.
            step=0;summaries=[]
            for n,w,v in fields(raw):
                if n==2 and w==0:step=v
                elif n==5 and w==2:summaries.append(v)
            for summary in summaries:
                for n,w,v in fields(summary):
                    if n!=1 or w!=2:continue
                    tag=None;loss=None
                    for fnum,fw,fv in fields(v):
                        if fnum==1 and fw==2:tag=fv
                        elif fnum==2 and fw==5:loss=struct.unpack('<f',fv)[0]
                    if tag==b'lm loss':
                        need(loss is not None,'Expected simple_value for lm loss')
                        yield step,loss


def per_step(folder):
    values={};files=[]
    for p in sorted((folder/'tensorboard').glob('events.out.tfevents.*')):
        n=0
        for step,loss in event_losses(p):
            need(step not in values,f'Duplicate lm loss step {step}: {p}')
            need(math.isfinite(loss),f'Nonfinite lm loss step {step}: {p}')
            values[step]=loss;n+=1
        if n:files.append(p)
    need(sorted(values)==list(range(1,30001)),f'Incomplete step-1 coverage: {folder}: {len(values)}')
    return values,files


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path,help='Root containing five original run folders')
    p.add_argument('--output',type=Path,required=True,help='Directory for three CSV files and manifest')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    train={};val={};tb={};manifest=[]
    for k in LABELS:
        run=a.inputs/RUNS[k];log=run/'output'
        train[k],val[k]=parse_stdout(log)
        tb[k],events=per_step(run)
        manifest.append((k,RUNS[k],'stdout',sha(log)))
        for f in events:manifest.append((k,RUNS[k],'tensorboard_lm_loss',sha(f)))
        print(k, '3000 train / 60 val / 30000 TB steps',flush=True)
    csv_series(a.output/'training_loss_step10.csv',train,10)
    csv_series(a.output/'validation_loss_step500.csv',val,500)
    csv_series(a.output/'training_loss_step1.csv',tb,1)
    with (a.output/'source_manifest.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['codec','run','source_type','sha256']);w.writerows(manifest)
    target,rows=calculate(load_series(a.output/'training_loss_step1.csv',1))
    expected=[('baseline',25298,25377),('FP8',26005,26026),('INT8',25406,25631),('NVFP4',28668,30000),('NVFP4-SR',26607,26857)]
    need(abs(target-3.3932423825263975)<1e-12 and rows==expected,'MA1000 check disagrees with measured reference')
    print('MA1000_REFERENCE_OK',repr(target),flush=True)

if __name__=='__main__':main()
