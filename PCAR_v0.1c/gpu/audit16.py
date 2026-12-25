"""Recompute metrics from the CUDA logs independently of the CSV writer."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import os, hashlib, json, sys, base64, zlib, csv
from pathlib import Path
import numpy as np

os.chdir(Path(__file__).resolve().parent)


def get(n):
    return [json.loads(v) for v in Path(n + '.jsonl').read_text().splitlines()]


def rows(f):
    return list(csv.DictReader(open(f + '.csv')))


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


history = json.loads(Path('lineage.json').read_text())
from pcar_common.experiment import source_hashes

if '--partial' not in sys.argv and history['common'] != source_hashes():
    raise ValueError('Unexpected shared code')


def code_ok(f, digest):
    actual = sha(f)
    return actual == digest or (
        history[f]['original'] == digest and history[f]['release'] == actual
    )


stats = {}
for key, n in [
    ('extract16', 30),
    ('profile16', 512),
    ('head16', 63),
    ('lm16', 42),
    ('freeze16', 22),
    ('guard16', 46),
]:
    if not Path(key + '.jsonl').exists() and '--partial' in sys.argv:
        continue
    a = get(key)
    assert len(a) == n
    stats[key] = {'rows': n, 'sha256_lf': sha(key + '.jsonl')}
    if key == 'profile16':
        continue
    assert a[-1]['tag'] == 'end'
    if key == 'extract16':
        assert all(code_ok(k, v) for k, v in a[0]['code'].items())
        assert [r['j'] for r in a[1:-1]] == list(range(28))
        continue
    assert code_ok(key + '.py', a[0]['source'])
    if key in ('lm16', 'freeze16'):
        S = a[0]['plan']['seeds']
        for r in rows(key + '_scores'):
            h = [x for x in a[1:-1] if x['arm'] == r['arm']]
            assert len(h) == 4 and sorted(d['seed'] for d in h) == S
            y = [(x if key == 'freeze16' else x['data'][r['budget']])['y'] for x in h]
            assert abs(float(r['nll']) - np.mean(y)) < 1e-10
            if key == 'freeze16':
                b = np.array([v['base'] for v in h])
                assert np.allclose(b, [x['y'] for x in a[1:-1] if x['arm'] == 'none'])
        continue
    base = get('head16')
    assert base[0]['groups'] == a[0]['groups'] and base[0]['frozen'] == a[0]['frozen']

    def decode(s):
        return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype='<f4').astype(float)

    V = [decode(d['y']) for d in a if d.get('arm') == 'V']
    v0 = [decode(d['y']) for d in base if d.get('arm') == 'V']
    stats[key]['max_common_margin_diff'] = float(abs(np.array(V) - np.array(v0)).max())
    gt = np.asarray([i[2] for i in a[0]['groups']])
    assert len(gt) == 3328 and (gt[::2] + gt[1::2] == 1).all()
    for b in ('fixed', 'time'):
        for m in a[0]['plan']['arms']:
            z = np.stack(
                [decode(d['rec'][b]['y']) for d in a if d.get('arm') == m and d['tag'] == 'eval']
            )
            assert z.shape == (4, 3328)
            for group, t in [('fresh', slice(1024)), ('prior', slice(1024, None))]:
                r = next(
                    x
                    for x in rows(key + '_scores')
                    if x['budget'] == b and x['arm'] == m and x['set'] == group
                )
                margin = z[:, t] * (2 * gt[t] - 1)
                acc = ((margin > 0).astype(float) + 0.5 * (margin == 0)).mean() * 100
                nll = np.log1p(np.exp(-margin)).mean()
                assert abs(acc - float(r['accuracy'])) < 1e-9 and abs(nll - float(r['nll'])) < 1e-8
                assert (
                    abs(float(r['gradient']) + float(r['curvature']) - float(r['delta'])) < 1.0e-9
                )
                assert float(r['curvature']) >= -1e-10
if '--partial' not in sys.argv and '--report' in sys.argv:
    Path('audit16.json').write_text(json.dumps(stats, indent=2))
print('passed', list(stats))
