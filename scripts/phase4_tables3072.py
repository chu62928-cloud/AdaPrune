"""Create the final aggregate tables after both validations."""
from pathlib import Path
from scripts.phase4_reconcile import LABELS,load,tab
from scripts.phase4_schedule import prepare
import csv,statistics,shutil,json,hashlib
from collections import Counter,defaultdict
root=Path('outputs/phase4')
d=root/'formal_3072_v2'
ab=root/'ablation3072'
out=root/'delivery3072'
def export():
    out.mkdir(exist_ok=True)
    g=load(d/'summary.json')
    paired=load(d/'paired_intervals.json')
    assert len(paired)==15 and all(s['count']==54 for s in g.values())
    for name in ('summary','trials'):
        f=d/f'adaprune_q3_formal_{name}.csv'
        shutil.copyfile(f,out/f.name)
    tab(out/'q3_intervals.csv',['方法','对照','指标','估计值','下限','上限'],[[LABELS[r['method']],LABELS[r['ref']],{'accuracy_diff_pp':'准确率差（百分点）','speedup':'加速比','token_reduction_pct':'生成词元减少率（%）'}[r['metric']],r['value'],r['lo'],r['hi']] for r in paired])
    batches=[]; totals=defaultdict(list); pairedq=defaultdict(Counter)
    for q,seed,_,m,n,base,_ in prepare():
        t=load(d/str(seed)/(q+'_'+m+'.json'))
        s=t['summary']
        assert s['error']==s['preempt']==s['final_kv']==0
        assert s['limit']==3072
        totals[m].append(s);pairedq[q][m]+=int(s['correct'])
        for i,b in enumerate(t['batches']):
            batches.append([q,seed,LABELS[m],i+1,min(b['ids']),max(b['ids']),b['end']-b['begin'],s['elapsed_s']])
    assert len(batches)==324
    tab(out/'q3_batches.csv',['题号','重复','策略','批次','首路径编号','末路径编号','本批秒','整题秒'],batches)
    tab(out/'q3_question.csv',['题号']+list(LABELS.values()),[[q]+[c[m] for m in LABELS] for q,c in pairedq.items()])
    extra=[]
    for m,rr in totals.items():
        a=g[m]; n=sum(r['n'] for r in rr)
        assert a['tokens']==sum(r['tokens'] for r in rr)
        extra.append([LABELS[m],n,a['length']/n,a['length']/(a['length']+a['stop']),sum(r['prediction'] is None for r in rr)/54,a['error'],a['peak_competing_mib'],statistics.mean(r['selected'] for r in rr),sum(r['early_stop']>0 for r in rr),a['peak_running']])
    tab(out/'q3_extra.csv',['方法','初始路径','截断占初始比例','截断占未取消比例','无有效票比例','服务错误','其他进程峰值MiB','平均末轮保留','发生早停题次','并发峰值'],extra)
    names={'temporal':'固定','temporal_early':'固定＋早停','adaptive':'自适应','adaptive_early':'自适应＋早停','matched':'匹配自适应名额随机剪枝','static32':'静态 32 路'}
    with (ab/'ablation.csv').open(encoding='utf-8-sig') as f: dev=list(csv.DictReader(f))
    assert len(dev)==18
    tab(out/'q3_ablation.csv',['题号','策略','答对','生成词元','用时秒','第一轮保留','第二轮保留','早停路径'],[[r['qid'],names[r['method']],int(r['correct']=='True'),r['tokens'],r['elapsed_s'],r['first'],r['selected'],r['early_stop']] for r in dev])
    with (ab/'replay.csv').open(encoding='utf-8-sig') as f: replay=list(csv.DictReader(f))
    assert len(replay)==24
    names['random']='固定名额随机剪枝'
    tab(out/'q3_replay.csv',['题号','策略','检查点','保留数','原正确数','保留正确数','正确路径全部误剪'],[[r['qid'],names[r['policy']],r['cp'],r['kept'],r['original_correct'],r['kept_correct'],r['lost_all']] for r in replay])
    print('verified tables',len(list(out.glob('*.csv'))))
    for x,y in [('temporal','random'),('adaptive','static8'),('adaptive','static16'),('adaptive','static32')]:
        print(x,y,Counter((r[x]>r[y])-(r[x]<r[y]) for r in pairedq.values()))
if __name__=='__main__':export()
