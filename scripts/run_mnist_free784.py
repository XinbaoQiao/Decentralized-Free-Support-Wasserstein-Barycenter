"""Original MNIST free-support ITG with only atom count changed to784."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import ot
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from decentralized_wb.interpolate import interpolate_support
from decentralized_wb.gossip import gossip_message_passing
from decentralized_wb.runner import InterpolateThenGossipRunner
from run_mnist_fixed_vs_free import _coarse_grid_support
from run_mnist_sinkhorn_free_variant import _load_measures
from run_stationarity import atomic_json,input_fingerprints
MEASURES=();A=None


def initialize(measures,weights):
    global MEASURES,A
    MEASURES=measures;A=weights


def local_update(item):
    i,B=item;result=interpolate_support(B,MEASURES[i],A,.9,solver='emd',allow_emd_fallback=False)
    P=result.ot_plan;error=max(abs(P.sum(1)-A/A.sum()).max(),abs(P.sum(0)-MEASURES[i].weights).max())
    assert np.isfinite(result.interpolated_support).all() and error<1e-7
    return result.interpolated_support,float(error)


def objective(item):
    i,B,a=item;C=ot.dist(B,MEASURES[i].support,metric='sqeuclidean');weights=a/a.sum()
    value,log=ot.emd2(weights,MEASURES[i].weights,C,numItermax=100000,log=True)
    if log.get('warning') or not np.isfinite(value):raise RuntimeError(str(log.get('warning')))
    return float(value)


def run(args):
    authority=Path(args.authority);rd=authority/'round_data';manifest=json.loads((rd/'manifest.json').read_text());historical=json.loads((authority/'metrics.json').read_text())
    assert historical['seed']==3407
    measures=_load_measures(rd,manifest);W=np.load(rd/manifest['files']['mixing_matrix']);B0=_coarse_grid_support(784)
    assert len(measures)==1024 and all(x.size==784 for x in measures)
    runner=InterpolateThenGossipRunner(measures=measures,initial_support=B0,mixing_matrix=W,gossip_steps=3,rounds=100,eta=.9,solver='emd',num_workers=1,compute_gossip_equivalence=False)
    B=runner.state.supports;weights=runner.state.weights;out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'per_round.csv').exists():raise FileExistsError('Preserve exact run identity; resume/reconcile, do not restart')
    bound_files=['metrics.json','round_data/manifest.json','round_data/'+manifest['local_measures']['supports'],'round_data/'+manifest['local_measures']['weights'],'round_data/'+manifest['files']['mixing_matrix'],'round_data/'+manifest['fixed_support']['support'],'round_data/'+manifest['fixed_support']['consensus_weights']]
    protocol=dict(scene='mnist',seed=3407,method='free_support_784',n=1024,m=784,dimension=2,rounds=100,eta=.9,gossip_steps=3,solver='exact EMD',tau=0.,initialization='original free-support coarse_grid rule;28x28 coordinates in[.08,.92],center ordered',initialization_boundary='fixed baseline retains pixel grid; original method initialization conventions retained',weights='uniform fixed masses',input_fingerprints=input_fingerprints(measures,measures,B0,W),authority_hashes={name:hashlib.sha256((authority/name).read_bytes()).hexdigest() for name in bound_files},controlled_change='free_support.num_atoms78to784',execution='production interpolate_support and gossip_message_passing; process-parallel local updates; sparse checkpoint readouts instead of redundant per-round diagnostic OT',workers=args.workers,normalization='historical saved DiscreteMeasure arrays reloaded with existing helper',claim_tier='single-seed cardinality-controlled extension of original MNIST protocol')
    atomic_json(out/'protocol.json',protocol);np.savez_compressed(out/'initial.npz',B=B0,a=weights,W=W)
    edges=int(np.count_nonzero(W)-np.count_nonzero(np.diag(W)));per_round_bytes=3*edges*784*2*8;started=time.perf_counter();training=0.;max_error=0.;rows=[];checkpoints={0,1,3,5,10,20,50,100}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(measures,weights)) as pool,(out/'per_round.csv').open('x',newline='') as stream:
        writer=None
        for r in range(101):
            common=B.mean(0);value=''
            if r in checkpoints:
                value=float(np.mean(list(pool.map(objective,((i,common,weights) for i in range(len(measures))),chunksize=1))))
                temp=out/f'checkpoint_{r:04d}.tmp.npz';np.savez_compressed(temp,node_B=B,B=common,a=weights);temp.replace(out/f'checkpoint_{r:04d}.npz')
            row=dict(round=r,evaluation_objective=value,communication_bytes=r*per_round_bytes,training_seconds=training,max_marginal_error=max_error,support_disagreement=float(np.sqrt(np.mean((B-common)**2))),elapsed_seconds=time.perf_counter()-started)
            if writer is None:writer=csv.DictWriter(stream,fieldnames=row);writer.writeheader()
            writer.writerow(row);stream.flush();rows.append(row);atomic_json(out/'progress.json',row)
            if r in checkpoints or r%10==0:print(json.dumps(row),flush=True)
            if r==100:break
            tick=time.perf_counter();results=list(pool.map(local_update,((i,B[i]) for i in range(len(measures))),chunksize=1));interpolated=np.stack([x[0] for x in results]);max_error=max(max_error,max(x[1] for x in results));B=gossip_message_passing(interpolated,W,3);training+=time.perf_counter()-tick
    atomic_json(out/'summary.json',dict(status='completed',rows=101,final=rows[-1]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authority',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=128);run(p.parse_args())
