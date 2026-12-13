"""Run the 324 frozen method cells only after manual freeze and approval of the full campaign."""
import argparse,asyncio,hashlib,json,subprocess,time
from pathlib import Path
from scripts.phase4_counted import dump,hashfile,run_trial,gpu_reader,ROOT
from scripts.phase4_schedule import prepare

from scripts.phase4_gate3072 import validate
from scripts.phase4_reconcile import verify,overlap
def snapshot():
    names=['scripts/serve_qwen3_online.sh','scripts/phase4_env.sh','dp/answers.py','dp/entropy.py',
           'data/aime_dev.jsonl','data/aime_2024.jsonl','outputs/phase4/gate3072/passed.json',
           'outputs/phase4/preflight3072.json','outputs/phase4/formal_schedule.csv','docs/model.sha256']
    names.extend(str(p) for p in sorted(Path('scripts').glob('phase4_*.py')))
    return dict(campaign='q3_fixed_3072_v2_counts',limit=3072,expected=324,inputs={k:hashfile(k) for k in names})
def validate_schedule():
    schedule=subprocess.check_output(['.venv/bin/python','-B','-m','scripts.phase4_schedule'])
    assert schedule==(ROOT/'formal_schedule.csv').read_bytes()
def checkcomplete(folder,job):
    q,seed,pos,m,n,base,randseed=job
    target=folder/(q+'_'+m+'.json')
    t=json.loads(target.read_text())
    s=t['summary']
    assert (s['qid'],s['method'],s['n'],s['limit'])==(q,m,n,3072)
    assert s['preempt']==s['error']==s['final_kv']==0
    assert len(t['log'])==n and all(x['seed']==base+i for i,x in enumerate(t['log']))
    overlap(t)
    gold={r['id']:r['answer'] for r in map(json.loads,Path('data/aime_2024.jsonl').read_text().splitlines())}
    assert s['capacity']==52880 and s['prompt_length']==json.loads((ROOT/'preflight3072.json').read_text())['lengths'][q]
    validate(t)
    verify(t,gold[q],0,randseed=randseed)
    return hashfile(target)
async def run(folder,jobs):
    import aiohttp
    guard=json.loads((folder/'lock_counts.json').read_text())
    assert guard==snapshot()
    tasks={json.loads(x)['id']:json.loads(x) for x in Path('data/aime_2024.jsonl').read_text().splitlines()}
    gpu=gpu_reader()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900,sock_read=90),trust_env=False) as session:
        probe=folder/('startup_'+str(time.time_ns()))
        probe.mkdir()
        r=await run_trial(session,gpu,dict(id='arithmetic',problem='What is 19 + 23?',answer='42'),97,'warmup',probe,1,160)
        assert r['correct']
        for index,job in enumerate(jobs):
            q,seed,pos,m,n,base,randseed=job
            path=folder/str(seed)
            path.mkdir(exist_ok=True)
            done=folder/f'{index:03d}.ok'
            pending=folder/f'{index:03d}.pending'
            if done.exists():
                assert done.read_text()==checkcomplete(path,job)
                continue
            if pending.exists() or (path/(q+'_'+m+'.json')).exists():
                raise RuntimeError('Incomplete trial requires explicit review: '+str(job))
            assert guard==snapshot()
            pending.write_text(json.dumps(job))
            await run_trial(session,gpu,tasks[q],0,m,path,n,3072,seed_base=base,prune_seed=randseed)
            digest=checkcomplete(path,job)
            pending.write_text(digest)
            pending.replace(done)
            print('VERIFIED',index+1,time.strftime('%F %T'),flush=True)
    assert len(list(folder.glob('*.ok')))==324
    print('FORMAL_GENERATION_DONE')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','freeze','run'])
    a=p.parse_args()
    jobs=prepare()
    validate_schedule()
    folder=ROOT/'formal_3072_v2'
    if a.action=='check':
        print('validated',len(jobs),'cells, no model requests')
    elif a.action=='freeze':
        gates=json.loads((ROOT/'gate3072/passed.json').read_text())
        assert len(gates)==7 and all(hashfile(ROOT/'gate3072'/k)==v for k,v in gates.items())
        folder.mkdir(exist_ok=True)
        assert not (folder/'lock_counts.json').exists()
        dump(folder/'lock_counts.json',snapshot())
    elif a.action=='run':
        asyncio.run(run(folder,jobs))
