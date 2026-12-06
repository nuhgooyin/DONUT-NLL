"""Smoke-test check: was the velocity branch built and did it learn anything?
Usage: python check_velocity_ckpt.py ckpts/0009-velocity-smoke"""
import glob, os, sys
import torch
files = sorted(glob.glob(os.path.join(sys.argv[1], '*.ckpt')), key=os.path.getmtime)
if not files:
    sys.exit('FAIL: no checkpoint in ' + sys.argv[1])
ck = torch.load(files[-1], map_location='cpu', weights_only=False)
hp = ck.get('hyper_parameters', {})
sd = ck['state_dict']
keys = [k for k in sd if 'state_emb' in k]
print('checkpoint:', files[-1])
print('velocity_input hparam:', hp.get('velocity_input'))
print('state_emb parameters:', len(keys))
last = [sd[k] for k in keys if k.endswith('state_emb.to_out.2.weight')]
norm = float(sum(t.abs().sum() for t in last)) if last else 0.0
print('velocity output layer |w| sum: %.6f (starts at exactly 0)' % norm)
ok = bool(hp.get('velocity_input')) and len(keys) > 0 and norm > 0
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
