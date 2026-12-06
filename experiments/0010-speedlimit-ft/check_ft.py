"""Smoke-test check for 0010: did the fine-tune start from the released model, with the same
architecture, and (for speed-limit runs) did the speed-limit layer learn?
Usage: python check_ft.py <run ckpt dir> <released ckpt> <expect_speed_limit: 0|1> [train log]"""
import glob, os, re, sys
import torch

run_dir, released, expect_sl = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
log = sys.argv[4] if len(sys.argv) > 4 else None
files = sorted(glob.glob(os.path.join(run_dir, '*.ckpt')), key=os.path.getmtime)
if not files:
    sys.exit('FAIL: no checkpoint in ' + run_dir)
run = torch.load(files[-1], map_location='cpu', weights_only=False)
ref = torch.load(released, map_location='cpu', weights_only=False)
ok = True

# 1) same model settings as the released checkpoint (training-only settings may differ)
allowed = {'lr', 'decay_epochs', 'max_epochs', 'max_steps', 'speed_limit_input', 'init_ckpt', 'name',
           'data_root', 'limit_train_batches', 'limit_val_batches', 'batch_size', 'acc_batch_size',
           'num_workers', 'devices', 'nodes', 'accelerator', 'tqdm_update', 'job_id',
           'checkpoint_social', 'ckpt_root', 'dataset'}
hr, hf = run.get('hyper_parameters', {}), ref.get('hyper_parameters', {})
diff = {k: (hf[k], hr[k]) for k in set(hr) & set(hf) if k not in allowed and str(hr[k]) != str(hf[k])}
print('checkpoint:', files[-1])
print('settings that differ from the released model:', diff or 'none')
if diff:
    ok = False

# 2) every released weight was loaded, and only the velocity layer is new
new = [k for k in run['state_dict'] if k not in ref['state_dict']]
gone = [k for k in ref['state_dict'] if k not in run['state_dict']]
print('new parameters:', len(new), '(all speed limit)' if all('speed_pl_emb' in k for k in new) else new[:5])
print('released parameters missing:', gone[:5] or 'none')
if gone or not all('speed_pl_emb' in k for k in new) or (bool(new) != expect_sl):
    ok = False
if log and os.path.exists(log):
    m = re.findall(r'Initialized from .*', open(log, errors='replace').read())
    print('train log:', m[-1][:300] if m else 'no "Initialized from" line')
    ok = ok and bool(m)

# 3) speed-limit layer moved off zero (speed-limit runs only)
if expect_sl:
    last = [run['state_dict'][k] for k in new if k.endswith('speed_pl_emb.to_out.2.weight')]
    norm = float(sum(t.abs().sum() for t in last)) if last else 0.0
    print('speed-limit output layer |w| sum: %.6f (starts at exactly 0)' % norm)
    ok = ok and norm > 0
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
