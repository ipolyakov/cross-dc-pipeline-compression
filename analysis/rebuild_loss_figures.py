#!/usr/bin/env python3
"""Rebuild paper loss plots from the five measured seed-1234 CSV series."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compute_ma1000_threshold import load_series

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('INT8','FP8','NVFP4','baseline','NVFP4-SR')
COLORS = {'INT8':'green','FP8':'#0000cc','NVFP4':'#cc0000','baseline':'black','NVFP4-SR':'#D96D00'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'results/training/revision_20261212')
    p.add_argument('--output',type=Path,default=Path.cwd())
    p.add_argument('--original-only',action='store_true')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    labels=[k for k in LABELS if not (a.original_only and k=='NVFP4-SR')]
    train=load_series(a.inputs/'training_loss_step10.csv',10)
    val=load_series(a.inputs/'validation_loss_step500.csv',500)
    data={k:(np.array(train[k]),np.array(val[k])) for k in labels}
    train_steps=np.arange(10,30001,10); val_steps=np.arange(500,30001,500)
    rolling=lambda t:np.convolve(t,np.ones(10)/10,mode='valid')
    plt.rcdefaults()
    fig,axes=plt.subplots(1,2,figsize=(10,4),dpi=150)
    for k in labels:
        t,v=data[k]
        axes[0].plot(train_steps[9:],rolling(t),color=COLORS[k],label=k,lw=1.1)
        axes[1].plot(val_steps,v,color=COLORS[k],label=k,lw=1.1)
    for ax,y in zip(axes,['Training loss','Validation loss']):
        ax.set(xlim=(0,30000),ylim=(3.2,4.5),xlabel='Step',ylabel=y)
        ax.set_xticks(np.arange(0,30001,5000));ax.set_yticks(np.arange(3.2,4.5,.2));ax.grid(alpha=.3);ax.legend(loc='upper right')
    fig.subplots_adjust(left=99/1500,right=1445/1500,bottom=87/600,top=577/600,wspace=132/607);fig.savefig(a.output/'loss_curves.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),dpi=150)
    for k in labels:
        if k=='baseline':continue
        gap=(data[k][0]-data['baseline'][0]).reshape(-1,10).mean(axis=1)
        # The original figure places each non-overlapping block at its left edge.
        ax.plot(np.arange(0,30000,100),gap,color=COLORS[k],label=k,lw=1.1)
        print(f'{k}: peak={gap.max():.6f}, step={(gap.argmax()+1)*100}, last5000={gap[-50:].mean():.6f}')
    ax.axhline(0,color='gray',ls='--',lw=.8);ax.set(xlim=(0,30000),ylim=(-.011,.178),xlabel='Step',ylabel='Training-loss gap (100-step mean)');ax.set_xticks(np.arange(0,30001,5000));ax.set_yticks(np.arange(0,.176,.025));ax.grid(alpha=.3);ax.legend(loc='upper right');fig.subplots_adjust(left=126/1200,right=1145/1200,bottom=87/600,top=577/600);fig.savefig(a.output/'loss_gap.png');plt.close(fig)

if __name__=='__main__':main()
