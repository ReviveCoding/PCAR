"""Run isolated experiments using one recorded copy of common sources."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'pcar_common').glob('*.py'))}


def worker_env(dest, **updates):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false')
    env.update(updates)
    # A replay working directory may be outside this checkout.
    previous = env.get('PYTHONPATH')
    env['PYTHONPATH'] = str(ROOT) + (os.pathsep + previous if previous else '')
    source = source_hashes()
    (dest / 'common_sources.json').write_text(json.dumps(source, indent=2), encoding='utf-8')
    return env


def run_series(jobs):
    """Execute trusted replay stages in a single worker with fresh study modules."""
    import gc
    import runpy
    import sys
    import warnings
    cwd, argv, path, env = Path.cwd(), sys.argv, sys.path[:], os.environ.copy()
    scripts = {p.stem for p in cwd.glob('*.py')}
    for job in jobs:
        if not job or Path(job[0]).name != job[0] or not job[0].endswith('.py'):
            raise ValueError('Expected a local Python study script')
        try:
            sys.argv = list(job)
            with warnings.catch_warnings():
                try:
                    runpy.run_path(job[0], run_name='__main__')
                except SystemExit as exc:
                    if exc.code not in (0, None):
                        raise
        finally:
            sys.argv = argv
            sys.path[:] = path
            os.chdir(cwd)
            for key in tuple(os.environ):
                if key not in env:
                    os.environ.pop(key)
            os.environ.update(env)
            for name in scripts:
                module = sys.modules.get(name)
                file = getattr(module, '__file__', None)
                if file and Path(file).resolve().parent == cwd:
                    del sys.modules[name]
            gc.collect()
