"""Validate pairings, hashes, task sizes and speed summaries from the supplied logs."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding='utf8').splitlines()]

def indexed(name):
    rows = read(name)
    idx = {r['file']:r for r in rows}
    assert len(rows) == len(idx)
    return idx

manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf8'))
full = indexed('full.jsonl')
vus = indexed('vus.jsonl')
direct = indexed('direct.jsonl')
rank = indexed('rank.jsonl')
assert set(rank) == set(vus) == set(full)
assert all(rank[f]['score_sha'] == vus[f]['score_sha'] and
           rank[f]['cpu_sha'] == vus[f]['cpu_sha'] and
           rank[f]['n_changed_decisions'] == vus[f]['n_changed_decisions'] for f in full)
assert set(full) == {r['file'] for r in manifest} and set(full) >= set(vus) and set(full) >= set(direct)
for f, rec in vus.items():
    assert rec['score_sha'] == full[f]['sha256'] and rec['cpu_sha'] == full[f]['cpu']['sha256']
for f, rec in direct.items():
    assert rec['candidate'] == full[f]['sha256']
    if rec['mismatches'] == 0:
        assert rec['reference'] == rec['candidate']
for m in manifest:
    a = full[m['file']]
    assert all(m[k] == a[k] for k in ('n', 'channels', 'task'))
summary = {}
for task, size in (('U',350), ('M',180)):
    rows = [r for r in full.values() if r['task'] == task]
    checks = [r for r in vus.values() if r['task'] == task]
    pairs = [r for r in direct.values() if r['task'] == task]
    assert len(rows) == size
    s = dict(files=size,points=sum(r['n'] for r in rows),
             replay_seconds=sum(r['seconds'] for r in rows), peak_mib=max(r['peak_mib'] for r in rows),
             cpu_max_abs=max(r['cpu']['max_abs'] for r in rows),
             cpu_mean_abs=sum(r['cpu']['mean_abs']*r['n'] for r in rows)/sum(r['n'] for r in rows),
             checked_vus=len(checks), cuda_files=len(pairs),cuda_points=sum(r['n'] for r in pairs),
             cuda_mismatched_points=sum(r['mismatches'] for r in pairs),
             cuda_unequal_hashes=sum(r['reference']!=r['candidate'] for r in pairs),
             cuda_max_abs=max((r['abs_max'] for r in pairs),default=None))
    if len(checks) == size:
        s.update(threshold_changes=sum(r['n_changed_decisions'] for r in checks),
                 files_regraded=sum(r['n_changed_decisions']>0 for r in checks),
                 changed_pr=sum(r['pr_delta']!=0 for r in checks),
                 peak_pr_delta=max(abs(r['pr_delta']) for r in checks))
        for metric in ('pr','roc'):
            for scheme in ('cpu','new'):
                s[scheme+'_'+metric] = statistics.mean(r[scheme+'_'+metric] for r in checks)
    affected = {r['file'] for r in checks if r['pr_delta'] or r['roc_delta']}
    s['changed_vus_files'] = len(affected)
    s['changed_vus_sha_equal'] = sum(r['file'] in affected and r['candidate'] == r['reference'] for r in pairs)
    s['rank_max_abs'] = max(max(abs(rank[r['file']]['new_'+k]-r['new_'+k]),
                                abs(rank[r['file']]['check_'+k])) for r in checks for k in ('pr','roc'))
    assert s['rank_max_abs'] < 1.e-12
    summary[task] = s
speed = []
proof = read('real.jsonl') + read('stress.jsonl')
for r in proof:
    assert not any(r['mismatches']) and all(a==b for a,b in r['hashes'])
    if r['name'] in ('noise','stress'):
        continue
    assert len(r['timers']) == 4
    a, b = (statistics.median(t[i] for t in r['timers'][1:]) for i in range(2))
    assert a == r['seconds_reference'] and b == r['seconds_candidate']
    speed.append(dict(name=r['name'],shape=r['shape'],baseline_ms=a*1000,candidate_ms=b*1000,speedup=a/b))
summary['timings'] = speed
summary['microtests'] = dict(cases=len(proof), timed_pairs=sum(len(r['hashes']) for r in proof),
                              points_with_replicates=sum(r['shape'][0]*len(r['hashes']) for r in proof))
summary['sha256'] = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                     ('old.py','final.py','manifest.json','full.jsonl','direct.jsonl','vus.jsonl','rank.jsonl','real.jsonl','stress.jsonl')}
txt = json.dumps(summary,indent=2,ensure_ascii=False)
print(txt)
(ROOT / 'summary.json').write_text(txt+'\n', encoding='utf8')
