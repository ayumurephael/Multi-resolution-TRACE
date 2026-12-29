"""Build summary.csv using only successful, predefined complete runs.

python collect.py --directory snapshots  # import from new runs
python collect.py                        # replay archived observations
"""
import argparse, ast, csv, json, statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FILES=('classic-compat','fitted-compat','KShapeAD-compat','SAND-compat','stumpy2',
       'geom','grav','eif','dists','topo-out/topo','verity-out/verity','hydra-approx','hydra-exact')
MAP=next(ast.literal_eval(s.value) for s in ast.parse((ROOT/'bench_classical.py').read_text(encoding='utf-8')).body
         if isinstance(s,ast.Assign) and getattr(s.targets[0],'id',None)=='MAP')
MAP.update({'HYDRA':('HYDRA_approx',)*2, 'HYDRA (Exact)':('HYDRA_exact',)*2})
EXPECTED={(m,t,n):key for m,keys in MAP.items() if m!='Series2Graph' for t,key in zip('UM',keys) if key for n in (2048,8192)}

def load_jsonl(src):
    return [json.loads(line) for line in src.read_text(encoding='utf-8').splitlines() if line.strip()]

def write_jsonl(target, rows):
    target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')

def describe(m,t,n,st,hps,periods,prefix):
    def shape(key):
        return '×'.join(map(str,st[key]))
    if 'components' in st: return '主成分矩阵 '+shape('components')
    if 'trees' in st: return f"{st['trees']} 棵隔离树，共 {st['nodes']} 个节点"
    if 'support_vectors' in st: return '支持向量矩阵 '+shape('support_vectors')
    if 'hist' in st:return '直方图 '+shape('hist')+'，分箱边界 '+shape('edges')
    if 'centers' in st:return '簇中心矩阵 '+shape('centers')
    if 'fit_X' in st:return f"参考矩阵 {shape('fit_X')}，k={hps['n_neighbors']}"
    if m=='MCD':
        d=periods[2] if t=='U' else 19
        return f'{d} 维稳健中心与 {d}×{d} 协方差'
    if m=='KNN-MeanRef':
        w=max(8,periods[0])
        return f'{n-w+1}×{w} 窗口库，5 邻居距离、10 邻居均值'
    if m in ('KShapeAD','SAND'):
        return f'k=6，子序列长 {4*periods[0]}，'+('在线更新原型' if m=='SAND' else '全段聚类')
    if m=='POLY':return f'局部四次多项式，每次 5 项，窗长 {periods[0]}'
    if m=='SR':return f'频谱残差，窗长 {periods[0]}'
    if m=='MatrixProfile':return f'子序列最近邻距离，窗长 {periods[0]}'
    return {
      'HYDRA': f'{n-63} 个窗口，窗长 64，K=2，HNSW 索引',
      'HYDRA (Exact)': f'{n-63} 个窗口，窗长 64，K=2，精确近邻',
      'COPOD': '逐通道经验尾概率，19 个通道',
      'EIF':'50 棵扩展隔离树',
      'RobustPCA':f'{n}×19 矩阵低秩稀疏分解，上限 1,000 轮',
      'DR-kNN':f'前 {prefix} 点估计自回归，双参考库，四种视图和多尺度近邻',
      'DualRefKNN':f'前 {prefix} 点与整段双参考，k=3，形状长 32，参考上限 10,000',
      'MMPAD':'多维矩阵轮廓，近邻数 '+str(hps.get('n_neighbor')),
      'GravBits':f'前 {prefix} 点初始化，最多 8 个引力中心',
      'MSGeomAD':f'前 {prefix} 点为参考，五项几何分数',
      'PrismAD':f'前 {prefix} 点为参考，五轴 ST-POT',
      'NeuroPrism':f'前 {prefix} 点训练 ChannelMAEV2，六轴 ST-POT',
      'TopoVoid-0.2B-Acoustic':'冻结波形编码器'+('及跨通道编码器' if t=='M' else ''),
      'VERITY-AD':'前 1,362 点为参考，观测到 sklearn.linear_model 调用，闭源内部总量未公开'
    }[m]

def collect(directory,partial):
    records=ROOT/'observations.jsonl'
    frameworks=ROOT/'framework.jsonl'
    if directory:
        rows=[r for file in FILES for r in load_jsonl(directory/(file+'.jsonl'))]
        probes=[r for k in ('topo','verity') for r in load_jsonl(directory/(k+'-out')/(k+'-params.jsonl'))]
        write_jsonl(frameworks,probes)
    else:
        rows=load_jsonl(records)
        probes=load_jsonl(frameworks)
    data=defaultdict(list)
    for r in rows:
        group=r['method'],r['task'],r['n']
        assert EXPECTED[group]==r['key'] and r['seconds']>0 and r['c']==(1 if r['task']=='U' else 19)
        data[group].append(r)
    state={(s['method'],s['task'],s['n']):s for s in json.loads((ROOT/'states.json').read_text(encoding='utf-8'))}
    visible={(s['method'],s['task']):s for s in probes}
    report=[]; logs=[]; missing=[]
    for group, key in EXPECTED.items():
        m,t,n=group
        arr=sorted(data[group],key=lambda r:r['rep'])
        if [r['rep'] for r in arr]!=[0,1,2,3]:
            missing.append(group)
            continue
        logs.extend(arr)
        r=arr[0]
        assert len({(x['parameters'],x['tsb_tr'],x['hardware']) for x in arr})==1
        prefix=r['tsb_tr']
        measured=arr[1:]
        times=[a['seconds'] for a in measured]
        params=r['parameters']
        source='no neural network'
        if m=='TopoVoid-0.2B-Acoustic':
            probe=visible.get((m,t),{})
            params=probe['parameters']
            assert params>0
            source='PyTorch forward hook, active parameters, PR 96'
        elif m=='VERITY-AD':
            params='undisclosed'
            source='0 observable PyTorch parameters, no sklearn.neural_network call, closed binary, PR 78'
        elif m=='NeuroPrism':
            assert params>0
            source='ChannelMAEV2.parameters()'
        hw=r['hardware']
        if m=='MMPAD' and t=='U':
            assert all(a['peak_mib']==0 for a in arr)
            hw='Xeon Platinum 8558'
        periods=state['period','U',n]['values']
        st=describe(m,t,n,state.get(group,{}),r['hps'],periods,prefix)
        def section(k):
            return statistics.median(a['sections'][k] for a in measured) if k in r['sections'] else 'joint'
        policy='fit+score' if m in {'MCD','OCSVM'} else ('decision includes adaptation' if 'fit' in r['sections'] else
            ('prefix+score' if prefix else 'full-series'))
        report.append(dict(method=m,task=t,n=n,c=r['c'],key=key,parameters=params,
            hardware=hw,prefix=prefix,seconds=statistics.median(times),fit_s=section('fit'),
            decision_s=section('decision_function'),policy=policy,status='ok',
            parameter_source=source,state=st,warmup_s=r['seconds'],min_s=min(times),max_s=max(times),
            repeats=len(measured),unique_digests=len(set(a['sha'] for a in measured)),
            torch_peak_mib=max(a['peak_mib'] for a in measured),numpy=r['np_version']))
    if missing and not partial:raise ValueError(f'Missing or duplicate runs {missing}')
    if directory:write_jsonl(records,logs)
    with (ROOT/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f'{len(report)}/{len(EXPECTED)} complete, {len(set(x["method"] for x in report))} methods, {len(logs)} calls')
    print('Missing or incomplete',missing)
    print('Varying output digests',[(x['method'],x['task'],x['n']) for x in report if x['unique_digests']!=1])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--directory',type=Path)
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    collect(args.directory,args.partial)
