"""Paired dev-only ablations, kept separate from the six formal methods."""
import asyncio,csv,json,random,math
from unittest.mock import patch
import aiohttp
import scripts.phase4_counted as core
from scripts.phase4_gate3072 import validate
from scripts.phase4_reconcile import verify,overlap
from scripts.phase4_counted import ROOT,Path,dump,hashfile,vote,extract_aime_answer
D=ROOT/'ablation3072'
choose=core.choose
locked=core.locked_vote
def check(t,q,i,policy,early,quota):
    s=t['summary']; log=t['log']
    validate(t)
    assert s['preempt']==s['error']==s['final_kv']==t['after']['running']==t['after']['waiting']==0
    assert len(log)==32
    overlap(t)
    assert all(x['seed']==2026+100003*i+j for j,x in enumerate(log))
    assert all(x['answer']==(extract_aime_answer(x['text']) if x['finish']=='stop' else None) for x in log)
    assert s['tokens']==t['after']['tokens']-t['before']['tokens']>=sum(len(x['entropy']) for x in log)
    if policy=='static32':verify(t,q['answer'],i);return
    ids=list(range(32));rng=random.Random(91827+i)
    for z,cp in zip(t['stages'],[128,256],strict=True):
        assert z['inputs']==ids and z['cp']==cp
        scores={}
        for j in ids:
            h=log[j]['entropy'][:cp]
            w=[sum(h[k:k+32])/len(h[k:k+32]) for k in range(0,len(h),32)]
            scores[j]=(any(b-a>.08 and c-b>.08 for a,b,c in zip(w,w[1:],w[2:])),math.fsum(h)/len(h),j)
        lo,hi=(8,24) if cp==128 else (4,12)
        k=max(lo,min(hi,sum(not a[0] for a in scores.values()))) if policy=='adaptive' else (16 if cp==128 else 8)
        ids=sorted(rng.sample(ids,quota[cp])) if policy=='matched' else sorted(sorted(ids,key=scores.get)[:k])
        assert ids==z['selected']
    answers=[log[j]['answer'] for j in ids]
    assert ids==t['ids'] and vote(answers)[0]==s['prediction']
    assert s['correct']==(s['prediction']==q['answer'])
    assert not s['early_stop'] or early and locked(answers,s['early_stop'])
async def main():
    D.mkdir(exist_ok=True)
    assert hashfile('data/aime_dev.jsonl')==core.DEV_SHA
    qs=list(map(json.loads,Path('data/aime_dev.jsonl').read_text().splitlines()))
    rows=[]; replay=[];gpu=core.gpu_reader()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900,sock_read=120)) as ses:
        for i in (3,5,7):
            q=qs[i];quota={}
            for policy,early in [('temporal',False),('temporal',True),('adaptive',False),('adaptive',True),('matched',False),('static32',False)]:
                label=policy+('_early' if early else '')
                m='static32' if policy=='static32' else 'adaptive'
                folder=D/label;folder.mkdir(exist_ok=True)
                p=folder/(q['id']+'_'+m+'.json')
                def pick(method,ids,hs,cp,n,rng):
                    picked,keys=choose(policy,ids,hs,cp,n,rng)
                    if policy=='matched':picked=sorted(rng.sample(ids,quota[cp]))
                    return picked,keys
                if not p.exists():
                    with patch.object(core,'choose',pick),patch.object(core,'locked_vote',locked if early else lambda *args:False):
                        await core.run_trial(ses,gpu,q,i,m,folder,32,3072)
                t=json.loads(p.read_text());check(t,q,i,policy,early,quota)
                if label=='adaptive':quota={z['cp']:len(z['selected']) for z in t['stages']}
                rows.append(dict(t['summary'],method=label,first=len(t['stages'][0]['selected']) if t['stages'] else 32))
            log=t['log']; hs=[r['entropy'] for r in log]
            correct={j for j,x in enumerate(log) if x['answer']==q['answer']}
            for policy in ('temporal','adaptive','random','matched'):
                ids=list(range(32)); rng=random.Random(91827+i)
                for cp in (128,256):
                    if policy=='matched':ids=sorted(rng.sample(ids,replay_quota[cp]))
                    else:ids,_=choose(policy,ids,hs,cp,32,rng)
                    if policy=='adaptive':
                        if cp==128:replay_quota={}
                        replay_quota[cp]=len(ids)
                    replay.append(dict(qid=q['id'],policy=policy,cp=cp,kept=len(ids),original_correct=len(correct),kept_correct=len(correct.intersection(ids)),lost_all=int(bool(correct) and not correct.intersection(ids))))
    for name,data in [('ablation',rows),('replay',replay)]:
        with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print('VERIFIED_ABLATION')
if __name__=='__main__':asyncio.run(main())
