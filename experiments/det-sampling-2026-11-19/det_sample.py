"""Run sample_donut_nll.py with or without deterministic GPU kernels (DETERMINISTIC=1), as 0003's
slurm/test_checkpoint_social.py --deterministic does; ops without a deterministic kernel are printed."""
import os, runpy, sys, warnings
sys.path.insert(0, os.getcwd())
if os.environ.get('DETERMINISTIC') == '1':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    seen = set()
    def show(msg, *a, **k):
        m = str(msg).split('\n')[0][:160]
        if m not in seen:
            seen.add(m); print('NONDETERMINISTIC OP:', m, flush=True)
    warnings.showwarning = show
    warnings.simplefilter('always')
sys.argv = ['sample_donut_nll.py'] + sys.argv[1:]
runpy.run_path('sample_donut_nll.py', run_name='__main__')
