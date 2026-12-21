"""ITG updates and common-state stationarity for one realization."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ot
from scipy import sparse
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def solve(item):
    B, a, X, q, tau = item
    C = ot.dist(B, X, metric='sqeuclidean')
    if tau:
        P, log = ot.bregman.sinkhorn_log(a, q, C, tau, numItermax=100000,
                                        stopThr=1e-9, log=True, warn=False)
        if not log['err'] or log['err'][-1] >= 1e-9:
            raise RuntimeError('Sinkhorn did not converge; no EMD fallback permitted')
        phi = tau * log['log_u']
        phi -= phi.mean()
        entropy = np.sum(P[P > 0] * (np.log(P[P > 0]) - 1))
        value = np.sum(P * C) + tau * entropy
        iterations = int(log['niter']) + 1
    else:
        P = ot.emd(a, q, C, numItermax=1000000)
        phi = np.zeros_like(a)
        value = np.sum(P * C)
        iterations = 0
    error = max(np.max(np.abs(P.sum(1)-a)), np.max(np.abs(P.sum(0)-q)))
    if not np.isfinite(P).all() or error > 1e-7:
        raise RuntimeError(f'invalid transport marginals: {error}')
    PX = P @ X
    return PX / a[:, None], phi, float(value), iterations, float(error), 2*(a[:, None]*B-PX)


def evaluate_emd(item):
    B, a, X, q = item
    return float(ot.emd2(a, q, ot.dist(B, X, metric='sqeuclidean'), numItermax=1000000))


def load_scene(scene, authority, seed=None):
    import yaml
    from decentralized_wb.graph import build_graph_topology
    from decentralized_wb.mixing import build_mixing_matrix
    if scene == 'gaussian':
        from run_decentralized_baseline_comparison import _build_kroshnin_dataset, _resolve_config, _initial_itg_support
        from decentralized_wb.experiment_artifacts import regular_grid_support
        cfg = _resolve_config(yaml.safe_load((ROOT/'configs/decentralized_baseline_objective_curves_1024.yaml').read_text()))
        if seed is not None:
            cfg['seed'] = int(seed)
            cfg['measure_setting'].update(data_seed=int(seed), train_sample_seed=int(seed)+1,
                                           eval_sample_seed=int(seed)+2)
            cfg['graph']['seed'] = int(seed)+20
        data = _build_kroshnin_dataset(cfg)
        g = cfg['graph']
        adj = build_graph_topology(1024, g['topology'], seed=g['seed'])
        W = build_mixing_matrix(adj, method=g['mixing_method'])
        B = _initial_itg_support(regular_grid_support(data.metadata['domain'], (8,8)), num_atoms=64, initialization=cfg['baselines']['ours_decentralized_free_support_itg']['initialization'], seed=int(cfg['seed'])+100)
        return data.train_measures, data.eval_measures, B, W, .8, 500, cfg
    if scene == 'sharp10':
        import run_sharp_features_fixed_vs_free as sharp
        cfg = sharp._resolve_config(yaml.safe_load((ROOT/'configs/sharp_features_fixed_vs_free_formal_10.yaml').read_text()))
        data = sharp._build_dataset(cfg)
        B = sharp._initial_free_support(cfg, sharp._domain_for_grid(cfg, data))
        adj = build_graph_topology(10, cfg['graph']['topology'], seed=cfg['graph']['seed'])
        W = build_mixing_matrix(adj, method=cfg['mixing']['method'])
        return data.train_measures, data.eval_measures, B, W, .85, 20, cfg
    if scene == 'pointcloud':
        import generate_fancy_wasserstein_scene as pointcloud
        from decentralized_wb.distributions import DiscreteMeasure
        metrics_path = Path(authority) / 'metrics.json'
        metrics = json.loads(metrics_path.read_text())
        effective_seed = int(metrics['seed'] if seed is None else seed)
        names, sources = pointcloud.make_pointcloud_sources(
            metrics['source_points'], effective_seed, metrics['pointcloud_scenario'])
        scene_data = pointcloud.run_decentralized_pointcloud_simulation(
            names, sources, num_nodes=metrics['num_nodes'], num_support=metrics['num_support'],
            rounds=0, gossip_steps=metrics['gossip_steps'], eta=metrics['eta'],
            topology=metrics['topology'], solver='emd',
            sinkhorn_reg=metrics['sinkhorn_regularization'], seed=effective_seed)
        measures = [DiscreteMeasure(points, np.full(len(points), 1 / len(points)))
                    for points in scene_data.local_targets]
        initial = scene_data.initial_supports[0]
        mixing = pointcloud._metropolis_mixing(scene_data.adjacency)
        config = {key: metrics[key] for key in (
            'seed', 'num_nodes', 'num_support', 'source_points', 'pointcloud_scenario',
            'topology', 'gossip_steps', 'eta', 'rounds', 'local_measure_point_count',
            'initialization_note')}
        config['seed'] = effective_seed
        config['authority_metrics_sha256'] = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        if effective_seed == int(metrics['seed']):
            config['source_fixed_r1_objective'] = metrics['estimated_network_consensus_ot_objectives'][0]
            config['source_fixed_terminal_objective'] = metrics['estimated_network_consensus_ot_objectives'][-1]
        config['input_arrays_sha256'] = hashlib.sha256(scene_data.local_targets.tobytes()).hexdigest()
        assert metrics['solver'] == 'emd' and metrics['gossip_steps'] == 3
        return measures, measures, initial, mixing, float(metrics['eta']), int(metrics['rounds']), config
    from run_mnist_sinkhorn_free_variant import _load_measures
    cfg = yaml.safe_load((ROOT/'configs/mnist_fixed_vs_free_formal_1024.yaml').read_text())
    if seed is not None:
        from run_mnist_fixed_vs_free import _load_measures as build_mnist, _coarse_grid_support
        cfg['seed'] = int(seed)
        cfg['dataset']['data_dir'] = str(Path(authority).resolve().parents[1]/'data/MNIST/raw')
        data, metadata, _ = build_mnist(cfg)
        # Historical stationarity reloads the stored DiscreteMeasure arrays,
        # applying normalization once more; preserve that exact convention.
        from decentralized_wb.distributions import DiscreteMeasure
        data = [DiscreteMeasure(x.support, x.weights) for x in data]
        g = cfg['graph']
        adj = build_graph_topology(len(data), g['topology'], grid_shape=g.get('grid_shape'),
                                  edge_prob=g.get('edge_prob'), seed=int(seed))
        W = build_mixing_matrix(adj, method=cfg['mixing']['method'])
        B = _coarse_grid_support(cfg['free_support']['num_atoms'])
        cfg['data_realization'] = metadata
        return data, data, B, W, .9, 100, cfg
    rd = Path(authority)/'round_data'
    manifest = json.loads((rd/'manifest.json').read_text())
    data = _load_measures(rd, manifest)
    W = np.load(rd/manifest['files']['mixing_matrix'])
    B = np.load(rd/'free_initial_support.npy')
    return data, data, B, W, .9, 100, cfg


def input_fingerprints(train, evaluation, initial, mixing):
    def measure_hash(measures):
        digest = hashlib.sha256()
        for measure in measures:
            for array in (measure.support, measure.weights):
                value = np.ascontiguousarray(array, dtype=np.float64)
                digest.update(str(value.shape).encode('ascii'))
                digest.update(value.tobytes())
        return digest.hexdigest()
    return dict(train_sha256=measure_hash(train), evaluation_sha256=measure_hash(evaluation),
                initial_support_sha256=hashlib.sha256(np.asarray(initial,dtype=np.float64).tobytes()).hexdigest(),
                mixing_sha256=hashlib.sha256(np.asarray(mixing,dtype=np.float64).tobytes()).hexdigest())


def initialize_nodes(scene, initial, num_nodes, seed, mode):
    if mode=='shared':
        return np.broadcast_to(initial,(num_nodes,*initial.shape)).copy(),dict(mode=mode)
    if mode!='independent':raise ValueError(mode)
    rng=np.random.default_rng(int(seed)+100000)
    shape=(num_nodes,*initial.shape)
    if scene=='pointcloud':
        # Match the original radius while drawing independent directions and
        # preserving the original sphere center, rather than aligning agents.
        center=np.zeros(3)
        radius=float(np.mean(np.linalg.norm(initial-center,axis=1)))
        directions=rng.normal(size=shape)
        B=center+radius*directions/np.linalg.norm(directions,axis=2,keepdims=True)
        distribution=dict(distribution='independent uniform sphere directions',center=center.tolist(),radius=radius)
    else:
        # Both manuscript 2D settings use the unit-square coordinate domain.
        B=rng.uniform(0.,1.,size=shape)
        distribution=dict(distribution='independent uniform unit-square atoms',low=[0.,0.],high=[1.,1.])
    return B,dict(mode=mode,rng_seed=int(seed)+100000,**distribution,
                  node_support_sha256=hashlib.sha256(B.tobytes()).hexdigest())


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def run(args):
    train, evaluation, initial, W, eta, rounds, cfg = load_scene(args.scene, args.authority, getattr(args,'seed',None))
    effective_seed = int(cfg.get('seed', 3407))
    fingerprints = input_fingerprints(train, evaluation, initial, W)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'per_round.csv').exists():
        raise RuntimeError('Existing output; preserve evidence and use an explicit successor')
    n, m, d = len(train), *initial.shape
    B,initialization=initialize_nodes(args.scene,initial,n,effective_seed,getattr(args,'initialization','shared'))
    s = np.zeros((n,m))
    tau = 0.0 if args.method == 'exact' else .01
    W = sparse.csr_matrix(W)
    directed = int(W.nnz - np.count_nonzero(W.diagonal()))
    if args.regime == 'exact_aggregation': directed = n*(n-1)
    atomic_json(out/'protocol.json', dict(scene=args.scene, method=args.method, regime=args.regime,
        tau=tau, beta=args.beta, eta=eta, rounds=rounds, seed=effective_seed, seed_repeats=1,
        input_fingerprints=fingerprints,
        initialization=initialization,
        beta_source='prospectively fixed; PDF specifies positive beta but no numeric value',
        input_config=cfg, common_weights='softmax(mean centered log weights)',
        paper_text_setting_discrepancy='sharp figure provenance binds ring; prose says exponential' if args.scene=='sharp10' else None,
        communication_accounting='modeled transmitted float64 payload; all-to-all one sweep for exact aggregation; excludes offline diagnostic OT',
        claim_tier='source-faithful', stationary_objective='training plain entropy' if tau else 'training exact OT'))
    np.savez_compressed(out/'initial.npz', B=initial, node_B=B, W=W.toarray())
    started = time.perf_counter()
    comm = 0
    training_seconds = 0.0
    inner = 0
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (out/'per_round.csv').open('w', newline='') as stream:
        writer = None
        for r in range(rounds+1):
            eval_started = time.perf_counter()
            common_B, common_a = B.mean(0), softmax(s.mean(0))
            diag = list(pool.map(solve, ((common_B,common_a,x.support,x.weights,tau) for x in train), chunksize=max(1,n//(args.workers*4))))
            grad_B = np.mean([v[5] for v in diag], axis=0)
            phi = np.mean([v[1] for v in diag], axis=0)
            phi -= phi.mean()
            support_residual = float(np.linalg.norm(grad_B))
            weight_residual = float(np.linalg.norm(phi)) if args.method == 'joint' else 0.0
            row = dict(round=r, training_objective=float(np.mean([v[2] for v in diag])),
                support_gradient_norm=support_residual, centered_weight_dual_norm=weight_residual,
                combined_gradient_residual=math.hypot(support_residual,weight_residual),
                exact_ot_selected_residual=support_residual if not tau else '',
                support_disagreement=float(np.sqrt(np.mean((B-common_B)**2))),
                log_weight_disagreement=float(np.sqrt(np.mean((s-s.mean(0))**2))),
                min_weight=float(softmax(s,axis=1).min()), communication_bytes=comm,
                training_seconds=training_seconds, training_sinkhorn_iterations=inner,
                diagnostic_sinkhorn_iterations=sum(v[3] for v in diag),
                diagnostic_max_marginal_error=max(v[4] for v in diag), evaluation_objective='',
                offline_evaluation_seconds=0.0, elapsed_seconds=time.perf_counter()-started)
            if r in {0,1,3,5,10,rounds}:
                row['evaluation_objective'] = float(np.mean(list(pool.map(evaluate_emd,
                    ((common_B,common_a,x.support,x.weights) for x in evaluation), chunksize=max(1,n//(args.workers*4))))))
                np.savez_compressed(out/f'checkpoint_{r:04d}.npz', B=B, s=s, common_B=common_B, common_a=common_a)
            row['offline_evaluation_seconds'] = time.perf_counter()-eval_started
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); stream.flush()
            rows.append(row)
            atomic_json(out/'progress.json', row)
            print(json.dumps(row), flush=True)
            if r == rounds: break
            train_started = time.perf_counter()
            a = softmax(s,axis=1)
            local = list(pool.map(solve, ((B[i],a[i],x.support,x.weights,tau) for i,x in enumerate(train)), chunksize=max(1,n//(args.workers*4))))
            B = (1-eta)*B + eta*np.array([v[0] for v in local])
            if args.method == 'joint': s -= eta*args.beta*np.array([v[1] for v in local])
            depth = math.ceil(math.log(r+2)**2) if args.regime == 'increasing' else 3
            if args.regime == 'exact_aggregation':
                B[:] = B.mean(0); s[:] = s.mean(0); depth = 1
            else:
                for _ in range(depth):
                    B = (W @ B.reshape(n,-1)).reshape(n,m,d)
                    s = W @ s
            s -= s.mean(1,keepdims=True)
            if not np.isfinite(s).all() or np.any(softmax(s,axis=1)<=0):
                raise FloatingPointError('nonpositive weights; no clipping or hidden projection')
            comm += directed*depth*m*(d+int(args.method=='joint'))*8
            inner += sum(v[3] for v in local)
            training_seconds += time.perf_counter()-train_started
    atomic_json(out/'summary.json', dict(status='completed', final=row, rows=rounds+1))
    atomic_json(out/'round_recording.json', dict(method=args.method, cell_id=f'{args.scene}-{args.method}-{args.regime}-seed{effective_seed}', seed=effective_seed, terminal_round=rounds, stop_reason='max_rounds', rows=rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene', choices=['gaussian','sharp10','mnist','pointcloud'], required=True)
    p.add_argument('--method', choices=['joint','support','exact'], required=True)
    p.add_argument('--regime', choices=['fixed','increasing','exact_aggregation'], default='fixed')
    p.add_argument('--beta',type=float,default=1.0)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--seed',type=int,default=None)
    p.add_argument('--initialization',choices=['shared','independent'],default='shared')
    p.add_argument('--authority',default='')
    p.add_argument('--output',required=True)
    args = p.parse_args()
    if args.scene == 'pointcloud' and args.method != 'exact':
        p.error('the point-cloud replay is scoped to the exact-OT stationarity experiment')
    run(args)
