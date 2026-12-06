"""CPU check for 0012 (map edges). Runs the released checkpoint on the first N validation scenes
(batches of 4) with one code copy and one setting of the road-edge flags, and saves the refiner's
position means and mode logits, target position NLL at 3/5/8 s, and road-edge counts.

  python check_edges.py run <code dir> <label> <out.pt> <N> [--road_edges X] [--road_max_degree N]
  python check_edges.py compare <a.pt> <b.pt>       # identical outputs?
  python check_edges.py summary <x.pt> ...           # edges and NLL per variant

<code dir> is the repo whose modules are imported: the original Mac repo for the reference,
the patched copy for the variants. Data and checkpoint are read from the Mac repo."""
import argparse, glob, os, pickle, sys, time

MAC = os.path.expanduser('~/Desktop/Courses/CSC490/DONUT-NLL')
CKPT = os.path.join(MAC, 'ckpts/donut-nll/epoch=29-step=228300.ckpt')
STEPS = (29, 49, 79)


def run(a):
    sys.path.insert(0, a.code)
    import torch
    from torch_geometric.data import HeteroData, Batch
    from datamodules import DEFAULT_WAYMO_TRANSFORM
    from predictors import DonutNLL
    import layers.donut_attentions as DA

    counts = {'edges': 0, 'calls': 0, 'pl_at_100': 0, 'pl_total': 0}
    orig = DA.RoadAttention.create_edges

    def counting(*args, **kw):
        e, rel = orig(*args, **kw)
        counts['edges'] += e.shape[1]
        counts['calls'] += 1
        if e.shape[1]:
            deg = torch.bincount(e[0], minlength=args[0].shape[0])
            counts['pl_at_100'] += int((deg >= 100).sum())
            counts['pl_total'] += int(args[0].shape[0])
        return e, rel
    DA.RoadAttention.create_edges = staticmethod(counting)

    over = {k: v for k, v in (('road_edges', a.road_edges), ('road_max_degree', a.road_max_degree))
            if v is not None}
    torch.manual_seed(0)
    model = DonutNLL.load_from_checkpoint(CKPT, map_location='cpu', strict=True, **over).eval()
    files = sorted(glob.glob(os.path.join(MAC, 'data/waymo/processed/val/scenario_*.pkl')))[:a.n]
    means, logits, nll, nll_n, tgt_n = [], [], [], 0, 0
    t0 = time.time()
    for i in range(0, len(files), 4):
        datas = [DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(f, 'rb')))) for f in files[i:i + 4]]
        batch = Batch.from_data_list(datas)
        with torch.no_grad():
            pred = model(batch)[-1][0]
        ag = batch['agent']
        gt = ag['position'][:, 11:, :2]
        val = ag['valid_mask'][:, 11:]
        lp = pred.position.log_prob(gt)
        ll = torch.logsumexp(torch.log_softmax(pred.logits, dim=1) + lp, dim=1)   # [N, T]
        tgt = ag['category'] >= 3
        for s in STEPS:
            m = tgt & val[:, s]
            nll.append((-ll[m, s]).sum().item())
            nll_n += int(m.sum())
        tgt_n += int(tgt.sum())
        means.append(pred.position_mean[:, :, list(STEPS)].clone())
        logits.append(pred.logits[:, :, list(STEPS)].clone())
        print(f'{a.label}: {i + len(datas)}/{len(files)} scenes, {time.time() - t0:.0f} s', flush=True)
    out = dict(label=a.label, over=over, counts=counts, means=torch.cat(means), logits=torch.cat(logits),
               nll_sum=sum(nll), nll_n=nll_n, n_scenes=len(files), n_targets=tgt_n, seconds=time.time() - t0)
    torch.save(out, a.out)
    print(a.label, counts, 'mean target NLL (3/5/8 s pooled): %.4f' % (sum(nll) / max(1, nll_n)))


def compare(a):
    import torch
    x, y = torch.load(a.a), torch.load(a.b)
    for k in ('means', 'logits'):
        d = (x[k] - y[k]).abs().max().item()
        print(f'{k}: max |diff| = {d:.3g}', 'identical' if torch.equal(x[k], y[k]) else '')
    print('edges', x['counts']['edges'], y['counts']['edges'])
    same = torch.equal(x['means'], y['means']) and torch.equal(x['logits'], y['logits'])
    print('PASS: identical outputs' if same else 'FAIL: outputs differ')
    sys.exit(0 if same else 1)


def summary(a):
    import torch
    print('| variant | road edges | vs first | polygons with ≥100 tokens | target NLL | time |')
    print('|---|---|---|---|---|---|')
    base = None
    for f in a.files:
        x = torch.load(f)
        c = x['counts']
        base = base or c['edges']
        print(f"| {x['label']} | {c['edges']:,} | ×{c['edges'] / base:.2f} | "
              f"{c['pl_at_100'] / max(1, c['pl_total']):.1%} | "
              f"{x['nll_sum'] / x['nll_n']:.4f} | {x['seconds']:.0f} s |")


p = argparse.ArgumentParser()
sp = p.add_subparsers(dest='cmd', required=True)
r = sp.add_parser('run')
r.add_argument('code'); r.add_argument('label'); r.add_argument('out'); r.add_argument('n', type=int)
r.add_argument('--road_edges', default=None); r.add_argument('--road_max_degree', type=int, default=None)
c = sp.add_parser('compare'); c.add_argument('a'); c.add_argument('b')
s = sp.add_parser('summary'); s.add_argument('files', nargs='+')
a = p.parse_args()
{'run': run, 'compare': compare, 'summary': summary}[a.cmd](a)
