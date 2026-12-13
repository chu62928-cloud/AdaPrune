"""Independent decision and resource audit of phase 4 pilot logs. No model calls."""
import csv,json,hashlib,math,random,argparse
from pathlib import Path
from collections import Counter
from statistics import fmean
from dp.answers import extract_aime_answer
ROOT=Path('outputs/phase4')
LABELS={'static8':'静态 8 路','static16':'静态 16 路','static32':'静态 32 路','random':'随机剪枝','temporal':'时序熵剪枝','adaptive':'自适应剪枝与早停'}
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tab(path,cols,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(cols)
        w.writerows(rows)

def overlap(t):
    s=t['summary']; rows=t['log']
    stops=sum(x['finish']=='stop' for x in rows)
    lengths=sum(x['finish']=='length' for x in rows)
    cancels=[x for x in rows if x['finish']=='client_cancel']
    assert stops+lengths+len(cancels)==s['n']
    assert len(cancels)==s['client_cancels']
    ds=s['stop']-stops; dl=s['length']-lengths
    assert ds>=0 and dl>=0 and ds+dl<=len(cancels)
    assert all(x['discard'] in (128,256,'vote',64) and x['cancel_at']==len(x['entropy']) for x in cancels)
    assert ds+dl<=s['tokens']-s['positions']
    assert dl<=sum(x['cancel_at']>=s['limit']-8 for x in cancels)
    assert s['stop']+s['length']+len(cancels)-(ds+dl)==s['n']
    return ds,dl

def verify(t,gold,qi,probe=False,randseed=None):
    s=t['summary'];m=s['method'];n=s['n'];log=t['log']
    assert len(log)==n and [r['cid'] for r in log]==list(range(n))
    for k in ('tokens','prompt','abort','preempt','error','stop','length'):
        assert s[k]==t['after'][k]-t['before'][k]
    assert t['after']['kv']==t['after']['running']==t['after']['waiting']==0
    assert s['error']==s['preempt']==0 and s['tokens']>0
    assert s['prompt']==n*len(t['prompt_ids']),(s['prompt'],n,len(t['prompt_ids']))
    assert s['positions']==sum(len(x['entropy']) for x in log)
    assert s['tokens']>=s['positions']
    assert all(0<=h<=math.log(5)+1e-8 for x in log for h in x['entropy'])
    assert s['client_cancels']==sum(x['finish']=='client_cancel' for x in log)
    overlap(t)
    assert all(len(x['entropy'])==s['limit'] for x in log if x['finish']=='length')
    assert all(x['answer']==(extract_aime_answer(x['text']) if x['finish']=='stop' else None) for x in log)
    ids=list(range(n));rand=random.Random(91827+qi if randseed is None else randseed)
    assert [z['cp'] for z in t['stages']]==([] if m.startswith('static') else [64] if m=='probe4' else [128,256])
    overs=[]
    for stage in t['stages']:
        cp=stage['cp']; assert stage['inputs']==ids
        scores={}
        for i in ids:
            h=log[i]['entropy'][:cp]
            w=[sum(h[k:k+32])/len(h[k:k+32]) for k in range(0,len(h),32)]
            trig=any(b-a>.08 and c-b>.08 for a,b,c in zip(w,w[1:],w[2:]))
            scores[i]=(trig,math.fsum(h)/len(h),i)
            assert bool(stage['keys'][str(i)][0])==trig
            assert abs(stage['keys'][str(i)][1]-scores[i][1])<1.e-10
        k=n//(2 if cp==128 else 4)
        if m=='adaptive':
            k=sum(not sc[0] for sc in scores.values())
            k=max(8,min(24,k)) if cp==128 else max(4,min(12,k))
        keep=sorted(sorted(ids,key=scores.get)[:k])
        if m=='probe4':keep=[1,2,3]
        if m=='random':keep=sorted(rand.sample(ids,k))
        assert keep==stage['selected']
        for i in set(ids)-set(keep):
            assert log[i]['discard']==cp
            if log[i]['finish']=='client_cancel':
                overs.append(log[i]['cancel_at']-cp)
        ids=keep
    assert ids==t['ids'] and all(x>=0 for x in overs)
    answers=[log[i]['answer'] for i in ids if log[i]['answer'] is not None]
    tally=Counter(answers); pred=tally.most_common(1)[0][0] if tally else None
    assert s['prediction']==pred and s['correct']==(pred==gold)
    if s['early_stop']:
        assert m=='adaptive'
        a=sorted(tally.values(),reverse=True)+[0,0]
        assert a[0]-a[1]>s['early_stop']
    if probe:
        assert s['peak_running']==n and s['client_cancels']==n-len(ids)
        assert s['length']==len(ids) and s['tokens']<n*s['limit']
    return overs

def summarize(data):
    result={}
    for m in LABELS:
        rr=[r for r in data if r['method']==m]
        totals={k:sum(r[k] for r in rr) for k in ['correct','tokens','elapsed_s','client_cancels','early_stop','preempt','abort','length','stop','error','positions']}
        totals.update({k:max(r[k] for r in rr) for k in ['peak_engine_mib','peak_used_mib','peak_running','peak_kv','peak_competing_mib']})
        totals.update(count=len(rr),mean_s=totals['elapsed_s']/len(rr),tps=totals['tokens']/totals['elapsed_s'])
        result[m]=totals
    for m,r in result.items():
        r['speedup']=result['static32']['elapsed_s']/r['elapsed_s']
        r['avoid']=1-r['tokens']/result['static32']['tokens']
    return result

def export(folder,ss,tag):
    stats=summarize(ss)
    (folder/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    tab(folder/f'adaprune_q3_{tag}_summary.csv',
        ['方法','评测题次','答对题次','准确率','实际生成词元','平均每题秒','词元每秒','峰值缓存比例','峰值引擎显存MiB','峰值整卡显存MiB','相对静态32路加速比','相对静态32路词元减少比例','客户端中止路径数','共识早停路径数','截断数','抢占数'],
        [[LABELS[m],r['count'],r['correct'],r['correct']/r['count'],r['tokens'],r['mean_s'],r['tps'],r['peak_kv'],r['peak_engine_mib'],r['peak_used_mib'],r['speedup'],r['avoid'],r['client_cancels'],r['early_stop'],r['length'],r['preempt']] for m,r in stats.items()])
    tab(folder/f'adaprune_q3_{tag}_trials.csv',
        ['题目编号','重复标识','方法','投票答案','是否答对','实际生成词元','端到端秒','排空核验秒','词元每秒','峰值缓存比例','峰值引擎显存MiB','峰值整卡显存MiB','峰值活跃路径','第一轮保留','第二轮保留','客户端中止数','共识早停数','自然结束数','截断数','抢占数','结束后缓存比例','中止指令超出检查点的词元合计'],
        [[r['qid'],r.get('repeat',2026),LABELS[r['method']],r['prediction'] if r['prediction'] is not None else '无有效票',int(r['correct']),r['tokens'],r['elapsed_s'],r['drain_s'],r['tokens']/r['elapsed_s'],r['peak_kv'],r['peak_engine_mib'],r['peak_used_mib'],r['peak_running'],r['first_kept'],r['selected'],r['client_cancels'],r['early_stop'],r['stop'],r['length'],r['preempt'],r['final_kv'],r['overshoot']] for r in ss])
    print('VERIFIED',len(ss),tag)
    for m,r in stats.items(): print(m,r['correct'],r['tokens'],round(r['mean_s'],3),r['client_cancels'],r['early_stop'],r['abort'])
