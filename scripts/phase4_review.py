"""Audit and summarize the later locked campaign; does not launch inference."""
import json,random,statistics
from pathlib import Path
from scripts.phase4_reconcile import load,verify,export,LABELS
from scripts.phase4_resume import snapshot,checkcomplete,validate_schedule,ROOT
from scripts.phase4_schedule import prepare

def main():
    folder=ROOT/'formal_3072_v2'
    assert snapshot()==load(folder/'lock_counts.json')
    validate_schedule()
    gold={q['id']:str(q['answer']) for q in map(json.loads,Path('data/aime_2024.jsonl').read_text().splitlines())}
    rows=[]; groups={}
    for index,job in enumerate(prepare()):
        q,seed,pos,m,n,base,prune_seed=job
        p=folder/str(seed)
        assert (folder/f'{index:03d}.ok').read_text()==checkcomplete(p,job)
        obj=load(p/(q+'_'+m+'.json'))
        over=verify(obj,gold[q],0,randseed=prune_seed)
        r=obj['summary']
        r.update(repeat=seed,first_kept=len(obj['stages'][0]['selected']) if obj['stages'] else n,overshoot=sum(over))
        rows.append(r)
        groups.setdefault(q,{}).setdefault(m,[]).append(r)
    assert len(rows)==324 and len(groups)==18
    assert all(len(g[m])==3 for g in groups.values() for m in LABELS)
    export(folder,rows,'formal')
    averages={q:{m:[statistics.mean([int(r['correct']) for r in reps]),statistics.mean([r['elapsed_s'] for r in reps]),statistics.mean([r['tokens'] for r in reps])] for m,reps in group.items()} for q,group in groups.items()}
    def contrast(ids,x,y):
        a,b=[[sum(averages[q][m][i] for q in ids) for i in range(3)] for m in (x,y)]
        return [100*(a[0]-b[0])/len(ids),b[1]/a[1],100*(1-a[2]/b[2])]
    table=[]
    for x,y in [('temporal','random'),('adaptive','static8'),('adaptive','static16'),('adaptive','static32'),('temporal','static8')]:
        rng=random.Random(12026); ids=list(averages)
        sim=[contrast(rng.choices(ids,k=len(ids)),x,y) for _ in range(10000)]
        for k,(name,val) in enumerate(zip(('accuracy_diff_pp','speedup','token_reduction_pct'),contrast(ids,x,y))):
            trajectory=sorted(z[k] for z in sim)
            table.append(dict(method=x,ref=y,metric=name,value=val,lo=trajectory[249],hi=trajectory[9749]))
    (folder/'paired_intervals.json').write_text(json.dumps(table,indent=2))
    print('VERIFIED_FORMAL')
if __name__=='__main__':main()
