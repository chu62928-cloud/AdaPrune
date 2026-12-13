import asyncio,sys,json,math,time,os
from scripts.phase4_counted import *
from scripts.phase4_reconcile import verify
from scripts.phase4_schedule import prepare
import aiohttp
D=ROOT/'gate3072'
def validate(t):
    s=t['summary']; assert s['peak_kv']<=.9 and s['peak_running']==max(batch_sizes(s['method'],s['n']))
    if s['method'].startswith('static'):
        assert [len(b['ids']) for b in t['batches']]==batch_sizes(s['method'],s['n'])
        assert sum([b['ids'] for b in t['batches']],[])==list(range(s['n']))
        assert all(a['end']<=b['begin'] for a,b in zip(t['batches'],t['batches'][1:]))
    else:
        assert all(max(b['observed'].values())<=b['cp']+128 for b in t['stages'])
        assert len(t['ids'])<=12
    return True
async def main():
    D.mkdir(exist_ok=True)
    assert hashfile('data/aime_dev.jsonl')==DEV_SHA
    qs=[json.loads(x) for x in Path('data/aime_dev.jsonl').read_text().splitlines()]
    gpu=gpu_reader()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900,sock_read=120)) as ses:
        q=qs[7]
        for m in ['static32','temporal','static16','adaptive','static8','random']:
            n=int(m[6:]) if m.startswith('static') else 32
            p=D/(q['id']+'_'+m+'.json')
            if not p.exists():await run_trial(ses,gpu,q,7,m,D,n,3072)
            t=json.loads(p.read_text());verify(t,q['answer'],7);validate(t)
        q=qs[3]
        p=D/(q['id']+'_adaptive.json')
        if not p.exists():await run_trial(ses,gpu,q,3,'adaptive',D,32,3072)
        t=json.loads(p.read_text());verify(t,q['answer'],3);validate(t)
        dump(D/'passed.json',{p.name:hashfile(p) for p in D.glob('aime*.json')})
        print('GATE_PASS')
if __name__=='__main__':asyncio.run(main())
