from scripts.phase4_counted import choose,vote
from scripts.phase4_reconcile import load,tab,overlap,LABELS
from scripts.phase4_schedule import prepare
from pathlib import Path
import random,json,collections
def main():
    base=Path('outputs/phase4')
    d=base/'formal_3072_v2'
    out=base/'delivery3072'
    gold={x['id']:x['answer'] for x in map(json.loads,Path('data/aime_2024.jsonl').read_text().splitlines())}
    rows=[]; counts=[]; agg=collections.defaultdict(collections.Counter)
    for q,seed,_,m,n,_,rs in prepare():
        t=load(d/str(seed)/(q+'_'+m+'.json'))
        s=t['summary']; ds,dl=overlap(t)
        counts.append([q,seed,LABELS[m],s['client_cancels'],ds,dl,s['client_cancels']-ds-dl,s['stop'],s['length']])
        if m!='static32':continue
        hs=[r['entropy'] for r in t['log']]; a=[r['answer'] for r in t['log']]
        right={i for i,x in enumerate(a) if x==gold[q]}
        for policy in ('temporal','random','adaptive'):
            rng=random.Random(rs); ids=list(range(32))
            for cp in (128,256):
                ids,_=choose(policy,ids,hs,cp,32,rng)
            kept=len(right.intersection(ids))
            ok=int(vote([a[i] for i in ids])[0]==gold[q])
            v=[len(right),len(ids),kept,int(bool(right) and not kept),ok]
            rows.append([q,seed,policy,*v])
            agg[policy].update(dict(available=int(bool(right)),correct=len(right),kept=kept,lost=v[3],vote=ok))
    tab(out/'q3_overlap.csv',['题号','轮次','方法','取消请求','与自然结束重叠','与截断重叠','未记为完成的取消','服务端自然结束','服务端截断'],counts)
    tab(out/'q3_static_replay.csv',['题号','轮次','策略（不早停）','原正确数','保留数','保留正确数','全部误剪','投票答对'],rows)
    print(agg)
if __name__=='__main__':main()
