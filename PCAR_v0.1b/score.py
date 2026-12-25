"""Compare replay logs with the archived C4 and Qwen scores."""

import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from verify import ROOT, META, evidence, require, sha, unpack


def load(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def lm(log, study):
    plan = json.loads(
        (ROOT / 'gpu' / ('mainplan.json' if study == 'main15' else 'fuseplan.json')).read_bytes()
    )
    if log[0]['plan'].get('arms') == ['c4/pair']:
        plan['arms'] = ['c4/pair']
    require(log[0]['plan'] == plan, study + ' plan')
    require(
        {str(x['book']): x['digest'] for x in log if x['tag'] == 'file'} == META['books'], 'books'
    )
    rows = [r for r in log if r['tag'] == 'run']
    wanted = {(s, m) for s in plan['seeds'] for m in plan['arms']}
    require(
        len(rows) == len(wanted) and {(r['seed'], r['mode']) for r in rows} == wanted,
        'seeds and arms',
    )
    budgets = {'fixed', 'time', '160' if study == 'main15' else 'mac'}
    group = defaultdict(list)
    for r in rows:
        starts = np.random.default_rng(r['seed']).integers(0, 2596726 - 512, 2600)
        require(sha(starts.tobytes()) == r['offset'], 'window offsets')
        require(r['lr'] == plan['lr'] and set(r['stages']) == budgets, 'learning rate and budgets')
        for budget, data in r['stages'].items():
            if budget == 'time':
                feasible = [n for n, secs in r['hist'] if secs <= plan['cap']]
                require(data['sec'] <= plan['cap'] and data['step'] == max(feasible), 'time cutoff')
            elif budget == 'mac':
                require(
                    data['step'] == plan['matrix_budget'] // data['mac_per_token'], 'matrix cutoff'
                )
            else:
                require(data['step'] == (160 if budget == '160' else plan['steps']), 'fixed cutoff')
            for key in ('scores', 'cut', 'reverse', 'square', 'fast'):
                if key not in data:
                    continue
                x = np.array(data[key])
                require(x.shape == (8, 6) and np.isfinite(x).all(), 'window scores')
                name = r['mode'] if key == 'scores' else 'intervention_' + key
                group[study, budget, name].append((x.mean(), data['step'], data['sec']))
    out = {}
    for k, v in group.items():
        require(len(v) == len(plan['seeds']), k)
        a, b, c = np.mean(v, axis=0)
        out[k] = dict(NLL=a)
        if not k[2].startswith('intervention_'):
            out[k].update(steps=b, sec=c)
    return out


def array(text):
    x = np.frombuffer(unpack(text), '<f4').astype(float)
    require(len(x) == 3844 and np.isfinite(x).all(), 'Qwen test logits')
    return x


def qwen(log):
    plan = json.loads((ROOT / 'large/plan715.json').read_bytes())
    require(log[0]['plan'] == plan, 'Qwen plan')
    groups = json.loads(unpack(log[0]['rows']))[2016:]
    require(len(groups) == 3844, 'test rows')
    require(
        all(
            a[0] + '_swap' == b[0] and a[1] == b[1] and a[2] + b[2] == 1
            for a, b in zip(groups[:1152], groups[1152:2304])
        ),
        'swaps',
    )
    require(
        all(a[:2] == b[:2] and a[2] + b[2] == 1 for a, b in zip(groups[2304::2], groups[2305::2])),
        'pairs',
    )
    y = np.array([g[2] for g in groups])
    views = np.arange(2304).reshape(2, -1).T
    pairs = np.arange(2304, 3844).reshape(-1, 2)
    subsets = {'new': (views, plan['primary']), 'context_pairs': (pairs, plan['secondary'])}
    task = np.array([g[0] for g in groups])
    split = {k: [ix[task[ix[:, 0]] == s] for s in names] for k, (ix, names) in subsets.items()}
    require(
        [len(x) for x in split['new']] == [288] * 4
        and [len(x) for x in split['context_pairs']] == [270, 500],
        'task sizes',
    )
    pilot = [r for r in log if r['tag'] == 'pilot']
    require(len(pilot) == 2 * len(plan['modes']) * len(plan['lr']), 'pilot count')
    rows = [r for r in log if r['tag'] == 'eval']
    wanted = {(s, m, b) for s in plan['seeds'] for m in plan['modes'] for b in ('fixed', 'time')}
    require(
        len(rows) == len(wanted) and {(r['seed'], r['mode'], r['budget']) for r in rows} == wanted,
        'Qwen trials',
    )
    out = {}
    for budget in ('fixed', 'time'):
        logits = defaultdict(list)
        costs = defaultdict(list)
        logits['base'].append(array(log[0]['full']))
        for r in rows:
            if r['budget'] != budget:
                continue
            m = r['mode']
            rates = [(a['dev'], a['lr']) for a in pilot if a['mode'] == m and a['budget'] == budget]
            require(
                sorted(k[1] for k in rates) == plan['lr'] and min(rates)[1] == r['lr'],
                'development selection',
            )
            require(
                r['steps'] == plan['steps'] if budget == 'fixed' else r['sec'] <= plan['cap'],
                'Qwen cutoff',
            )
            raw = array(r['raw'])
            cut = raw * r['c'] + r['b']
            delta = array(r['delta']) if 'delta' in r else 0
            scores = {m: cut + delta}
            if m == 'v15':
                scores.update(cut=cut, reverse=cut - delta, raw=raw)
            elif m == 'v14':
                alt = array(r['cut'])
                scores.update(v14_cut=alt * r['c'] + r['b'], v14_raw=raw, v14_raw_cut=alt)
            elif 'delta' in r:
                scores[m + '_cut'] = cut
            for k, v in scores.items():
                logits[k].append(v)
                costs[k].append((r['steps'], r['sec']))
        for m, v in logits.items():
            z = np.stack(v)
            ce = np.logaddexp(0, z) - y * z
            ok = (z > 0) == y
            for study, sets in split.items():
                a, b, c = np.mean(
                    [
                        (ce[:, ix].mean(), ok[:, ix].mean() * 100, ok[:, ix].all(-1).mean() * 100)
                        for ix in sets
                    ],
                    axis=0,
                )
                d = dict(NLL=a, accuracy_pct=b, both_pct=c)
                if m != 'base':
                    d['steps'], d['sec'] = np.mean(costs[m], axis=0)
                out[study, budget, m] = d
    return out


def compare(path):
    evidence()
    log = load(path)
    require(log[-1]['tag'] == 'end', 'incomplete run')
    with (ROOT / 'results.csv').open(newline='') as f:
        ref = {(r['study'], r['budget'], r['model']): r for r in csv.DictReader(f)}
    if log[0]['tag'] == 'plan':
        obs = qwen(log)
        studies = {'new', 'context_pairs'}
    else:
        study = 'fuse15' if 'matrix_budget' in log[0]['plan'] else 'main15'
        obs = lm(log, study)
        studies = {study}
    primary = log[0]['plan'].get('arms') == ['c4/pair']
    want = {k for k in ref if k[0] in studies and k[2] != 'raw_adjusted'}
    if primary:
        want = {k for k in want if k[2] == 'c4/pair' or k[2].startswith('intervention_')}
    require(set(obs) == want, 'summary coverage')
    summary = {}
    for budget in sorted({k[1] for k in obs}):
        rows = [k for k in obs if k[1] == budget]
        summary[budget] = dict(
            rows=len(rows),
            max_abs_difference={
                col: max(abs(obs[k][col] - float(ref[k][col])) for k in rows if col in obs[k])
                for col in sorted({name for k in rows for name in obs[k]})
            },
        )
    if 'new' in studies:
        saved = load(ROOT / 'large/trained.jsonl')
        fixed = {
            r['mode']: r
            for r in log
            if r['tag'] == 'eval' and r['budget'] == 'fixed' and 'params' in r
        }
        summary['exact_readouts'] = sum(
            all(unpack(v) == unpack(fixed[r['mode']]['params'][k]) for k, v in r['params'].items())
            for r in saved
        )
        summary['unscored'] = ['raw_adjusted', 'old_tasks']
    if primary:
        summary['scope'] = 'c4/pair only, all seeds'
        summary['NLL'] = {
            k[1]: [float(ref[k]['NLL']), v['NLL']] for k, v in obs.items() if k[2] == 'c4/pair'
        }
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    print(json.dumps(compare(parser.parse_args().log), allow_nan=False))
