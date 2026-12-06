"""Smoke-test check for 0012: did the fine-tune start from the released model, with the same
architecture, the new road-edge settings, and did the weights move?
Usage: python check_ft.py <run ckpt dir> <released ckpt> [train log]"""
import glob, os, re, sys
import torch

run_dir, released = sys.argv[1], sys.argv[2]
log = sys.argv[3] if len(sys.argv) > 3 else None
files = sorted(glob.glob(os.path.join(run_dir, '*.ckpt')), key=os.path.getmtime)
if not files:
    sys.exit('FAIL: no checkpoint in ' + run_dir)
run = torch.load(files[-1], map_location='cpu', weights_only=False)
ref = torch.load(released, map_location='cpu', weights_only=False)
ok = True

# 1) same model settings as the released checkpoint (training-only settings and edge_limit may differ)
allowed = {'lr', 'decay_epochs', 'max_epochs', 'max_steps', 'velocity_input', 'init_ckpt', 'name',
           'data_root', 'limit_train_batches', 'limit_val_batches', 'batch_size', 'acc_batch_size',
           'num_workers', 'devices', 'nodes', 'accelerator', 'tqdm_update', 'job_id',
           'checkpoint_social', 'ckpt_root', 'dataset', 'edge_limit'}
hr, hf = run.get('hyper_parameters', {}), ref.get('hyper_parameters', {})
diff = {k: (hf[k], hr[k]) for k in set(hr) & set(hf) if k not in allowed and str(hr[k]) != str(hf[k])}
print('checkpoint:', files[-1])
print('settings that differ from the released model:', diff or 'none')
print('road_edges=%s road_max_degree=%s edge_limit=%s (released edge_limit %s)' % (
    hr.get('road_edges'), hr.get('road_max_degree'), hr.get('edge_limit'), hf.get('edge_limit')))
if diff or hr.get('road_edges') != 'nearest_point' or hr.get('road_max_degree') is None or hr.get('edge_limit') != 1:
    ok = False

# 2) exactly the released parameters, and they moved
new = [k for k in run['state_dict'] if k not in ref['state_dict']]
gone = [k for k in ref['state_dict'] if k not in run['state_dict']]
print('new parameters:', new[:5] or 'none', '| released parameters missing:', gone[:5] or 'none')
moved = max(float((run['state_dict'][k].float() - ref['state_dict'][k].float()).abs().max())
            for k in ref['state_dict'] if k in run['state_dict'] and ref['state_dict'][k].is_floating_point())
print('largest weight change from the released model: %.3g' % moved)
ok = ok and not new and not gone and moved > 0
if log and os.path.exists(log):
    m = re.findall(r'Initialized from .*', open(log, errors='replace').read())
    print('train log:', m[-1][:300] if m else 'no "Initialized from" line')
    ok = ok and bool(m)
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
