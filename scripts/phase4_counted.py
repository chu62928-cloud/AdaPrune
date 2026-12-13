"""Qwen3 long-output policy. Use phase4_resume for execution."""
import argparse, asyncio, csv, hashlib, json, math, random, re, statistics, time
from collections import Counter
from pathlib import Path

from dp.answers import extract_aime_answer, vote
from dp.entropy import first_prune_window, entropy_windows

BASE='http://127.0.0.1:8001'
MODEL='qwen3-8b'
DEV_SHA='8615b68676d3ecd8163edc84026e6a961ec1af80efc271aab49d5d9702d10409'
METHODS=['static8','static16','static32','random','temporal','adaptive']
SYSTEM=r'Solve this mathematics problem. Give a concise derivation, then put the final integer from 0 to 999 in \boxed{...}.'
ROOT=Path('outputs/phase4')
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def locked_vote(answers, pending):
    counts=sorted(Counter(x for x in answers if x is not None).values(),reverse=True)+[0,0]
    return counts[0]>counts[1]+pending

def entropy(top):
    # /v1/completions may include sampled token as an extra. Rank by log probability.
    xs=sorted(map(float,top.values()),reverse=True)[:5]
    if len(xs)!=5 or not all(map(math.isfinite,xs)):raise ValueError('invalid top5')
    z=sum(math.exp(x) for x in xs)
    if not 0<z<=1.0001:raise ValueError('invalid returned mass')
    p=[math.exp(x)/z for x in xs]
    return -sum(v*math.log(v) for v in p if v)

def choose(method,ids,hs,cp,n,rng):
    keys={}
    for i in ids:
        a=hs[i][:cp]
        if not a:raise ValueError('missing prefix')
        keys[i]=(first_prune_window(entropy_windows(a,32),.08) is not None,statistics.fmean(a),i)
    k=n//(2 if cp==128 else 4)
    if method=='adaptive':
        lo,hi=(8,24) if cp==128 else (4,12)
        k=min(len(ids),hi,max(lo,sum(not keys[i][0] for i in ids)))
    if method=='probe4':k=3
    if method=='random':picked=rng.sample(ids,k)
    elif method=='probe4':picked=ids[1:]
    else:picked=sorted(ids,key=keys.__getitem__)[:k]
    return sorted(picked),keys

def read_metrics(text):
    fields={'generation_tokens_total':'tokens','kv_cache_usage_perc':'kv','num_requests_running':'running',
            'num_requests_waiting':'waiting','num_preemptions_total':'preempt','prompt_tokens_total':'prompt'}
    result={}
    for line in text.splitlines():
        if not line.startswith('vllm:') or ('model_name="qwen3-8b"' not in line and not line.startswith('vllm:cache_config_info{')):continue
        name=line.split('{')[0][5:]
        if name in fields:result[fields[name]]=float(line.split()[-1])
        if name=='request_success_total':
            result[re.search('finished_reason="([^"]+)"',line)[1]]=float(line.split()[-1])
        if name=='cache_config_info':
            result['capacity']=int(re.search('kv_cache_size_tokens="([0-9]+)"',line)[1])
    for k in [*fields.values(),'capacity','abort','stop','length','error']:
        if k not in result:raise RuntimeError('missing metric '+k)
    return result

async def get_metrics(session):
    async with session.get(BASE+'/metrics') as response:
        response.raise_for_status()
        return read_metrics(await response.text())

async def tokenize(session,q):
    payload=dict(model=MODEL,messages=[{'role':'system','content':SYSTEM},{'role':'user','content':q['problem']}],
                 add_generation_prompt=True,chat_template_kwargs={'enable_thinking':False})
    async with session.post(BASE+'/tokenize',json=payload) as response:
        if response.status!=200:raise ValueError((await response.text())[:400])
        return (await response.json())['tokens']

def batch_sizes(method,n):
    return {'static8':[8],'static16':[8,8],'static32':[12,12,8]}.get(method,[n])

def required(prompt_len,limit,method,n):
    blocks=lambda k:16*math.ceil((prompt_len+k)/16)
    if method.startswith('static') or method=='warmup':
        return max(batch_sizes(method,n))*blocks(limit)
    return max(n*blocks(256),(24 if method=='adaptive' else 16)*blocks(384),
               (12 if method=='adaptive' else 8)*blocks(limit))

async def run_trial(session,gpu,q,qi,method,folder,n,limit,probe=False,*,seed_base=None,prune_seed=None):
    prompt=await tokenize(session,q)
    assert len(prompt)+limit<=4096
    before=await get_metrics(session)
    if before['running']+before['waiting']!=0: raise RuntimeError('busy endpoint')
    if required(len(prompt),limit,method,n)>.9*before['capacity']:raise RuntimeError('over capacity')
    ids=list(range(n)); hs=[[] for _ in ids]; chunks=[[] for _ in ids]
    log=[dict(cid=i,seed=(2026+qi*100003 if seed_base is None else seed_base)+i,finish=None,answer=None,discard=None) for i in ids]
    rng=random.Random(91827+qi if prune_seed is None else prune_seed)
    stages=[]; timeline=[]; errors=[]; changed=asyncio.Event()
    tasks={}; reqtime=time.monotonic
    def check():
        if errors:raise RuntimeError(errors)
    async def watch():
        try:
            while True:
                m=await get_metrics(session)
                m.update(t=reqtime()-start,**gpu())
                timeline.append(m)
                if m['kv']>.90 or m['preempt']>before['preempt']:
                    errors.append('cache or preemption guard');changed.set();return
                await asyncio.sleep(.08)
        except Exception as e:
            errors.append(repr(e));changed.set()
    async def one(i):
        row=log[i]
        params=dict(model=MODEL,prompt=prompt,add_special_tokens=False,stream=True,n=1,seed=row['seed'],
            temperature=.7,top_p=.8,top_k=20,min_p=0.,max_tokens=limit,logprobs=5,
            return_tokens_as_token_ids=True,ignore_eos=probe)
        try:
            async with session.post(BASE+'/v1/completions',json=params) as resp:
                if resp.status!=200:raise ValueError((await resp.text())[:400])
                async for raw in resp.content:
                    if not raw.startswith(b'data:'):continue
                    packet=raw[5:].strip()
                    if packet==b'[DONE]':break
                    data=json.loads(packet)
                    if 'error' in data:raise RuntimeError(str(data['error'])[:300])
                    for c in data['choices']:
                        chunks[i].append(c['text'])
                        probs=c.get('logprobs') or {}
                        for top in probs.get('top_logprobs',[]):
                            hs[i].append(entropy(top))
                        if c.get('finish_reason'):
                            row['finish']=c['finish_reason']
                            if row['finish'] not in ('stop','length'):raise ValueError(row['finish'])
                            if row['finish']=='stop':row['answer']=extract_aime_answer(''.join(chunks[i]))
                    changed.set()
                if row['finish'] is None:raise RuntimeError('SSE without finish')
        except asyncio.CancelledError:
            row['finish']='client_cancel'
            raise
        except Exception as e:errors.append((i,repr(e)))
        finally:
            row['end_s']=reqtime()-start;changed.set()
    async def drop(discard,reason):
        active=[]
        for i in discard:
            log[i]['discard']=reason
            if log[i]['finish'] is None:
                log[i]['cancel_at']=len(hs[i])
                tasks[i].cancel();active.append(tasks[i])
        if active:await asyncio.gather(*active,return_exceptions=True)
    start=reqtime()
    monitor=asyncio.create_task(watch())
    batches=[]
    try:
        offset=0
        for size in batch_sizes(method,n):
            group=ids[offset:offset+size];offset+=size
            begin=reqtime()-start
            tasks.update({i:asyncio.create_task(one(i)) for i in group})
            if method.startswith('static'):
                while any(log[i]['finish'] is None for i in group):
                    check();changed.clear();await changed.wait()
                await asyncio.gather(*(tasks[i] for i in group),return_exceptions=True)
                check()
                batches.append(dict(ids=group,begin=begin,end=reqtime()-start))
        assert offset==n
        if method not in ('static4','static8','static16','static32','warmup'):
            for cp in ([64] if method=='probe4' else [128,256]):
                while not all(len(hs[i])>=cp or log[i]['finish'] is not None for i in ids):
                    check()
                    if any(len(hs[i])>cp+128 for i in ids):raise RuntimeError('checkpoint lag')
                    changed.clear();await changed.wait()
                check()
                if any(len(hs[i])>cp+128 for i in ids):raise RuntimeError('checkpoint lag')
                keep,keys=choose(method,ids,hs,cp,n,rng)
                stages.append(dict(cp=cp,inputs=ids,selected=keep,observed={i:len(hs[i]) for i in ids},
                                   keys=keys,time_s=reqtime()-start))
                await drop(sorted(set(ids)-set(keep)),cp)
                ids=keep
        while True:
            check()
            pending=[i for i in ids if log[i]['finish'] is None]
            if not pending:break
            if method=='adaptive' and locked_vote([log[i]['answer'] for i in ids],len(pending)):
                await drop(pending,'vote')
                break
            changed.clear();await changed.wait()
        await asyncio.gather(*tasks.values(),return_exceptions=True)
        check()
        result=vote([log[i]['answer'] for i in ids])[0]
        elapsed=reqtime()-start
        for _ in range(150):
            after=await get_metrics(session)
            if after['running']==after['waiting']==after['kv']==0:break
            await asyncio.sleep(.1)
        else:raise RuntimeError('no cache drain')
        check()
    finally:
        monitor.cancel()
        for t in tasks.values():
            if not t.done():t.cancel()
        await asyncio.gather(monitor,*tasks.values(),return_exceptions=True)
    for r,h,t in zip(log,hs,chunks):
        r['entropy']=h;r['text']=''.join(t)
    delta={k:int(after[k]-before[k]) for k in ('tokens','preempt','abort','stop','length','error','prompt')}
    samples=[x for x in timeline if x['t']<=elapsed]
    cancels=sum(r['finish']=='client_cancel' for r in log)
    summary=dict(qid=q['id'],method=method,n=n,limit=limit,prompt_length=len(prompt),prediction=result,
                 correct=result==q['answer'],elapsed_s=elapsed,drain_s=reqtime()-start-elapsed,
                 **delta,client_cancels=cancels,early_stop=sum(r['discard']=='vote' for r in log),
                 selected=len(ids),peak_running=max(x['running'] for x in samples),
                 peak_kv=max(x['kv'] for x in samples),peak_used_mib=max(x['device_mib'] for x in samples),
                 peak_engine_mib=max(x['engine_mib'] for x in samples),peak_competing_mib=max(x['other_mib'] for x in samples),
                 capacity=before['capacity'],positions=sum(len(x) for x in hs),final_kv=after['kv'])
    dump(folder/(q['id']+'_'+method+'.json'),dict(summary=summary,batches=batches,stages=stages,log=log,metrics=timeline,
                                                     before=before,after=after,ids=ids,prompt_ids=prompt))
    print('TRIAL',q['id'],method,result,round(elapsed,3),delta,'canceled',cancels,'peak',summary['peak_running'],flush=True)
    assert delta['error']==delta['preempt']==0 and delta['tokens']>=sum(len(x) for x in hs)>0
    assert sum(x['finish'] in ('stop','length') for x in log)+cancels==n
    if probe:assert cancels==n-len(ids)
    return summary

def gpu_reader():
    import pynvml as nv
    nv.nvmlInit()
    h=nv.nvmlDeviceGetHandleByIndex(0)
    ps=nv.nvmlDeviceGetComputeRunningProcesses(h)
    engine=max(ps,key=lambda p:p.usedGpuMemory)
    assert engine.usedGpuMemory>12*2**30 and b'VLLM' in Path(f'/proc/{engine.pid}/cmdline').read_bytes().upper()
    def read():
        procs=nv.nvmlDeviceGetComputeRunningProcesses(h)
        return dict(device_mib=nv.nvmlDeviceGetMemoryInfo(h).used/2**20,
                    engine_mib=next(p.usedGpuMemory for p in procs if p.pid==engine.pid)/2**20,
                    other_mib=sum(p.usedGpuMemory for p in procs if p.pid!=engine.pid)/2**20)
    return read
