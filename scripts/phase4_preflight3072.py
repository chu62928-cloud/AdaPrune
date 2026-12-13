import asyncio,aiohttp,re,json
from scripts.phase4_counted import ROOT,Path,tokenize,required,get_metrics,dump,hashfile
from scripts.phase4_schedule import prepare
async def main():
    jobs=prepare()
    ids={j[0] for j in jobs}
    hist=set(); files={}
    for p in sorted(Path('outputs').rglob('*.jsonl')):
        if 'frozen_questions' in p.name:continue
        with p.open('rb') as f:
            for line in f:hist.update(x.decode() for x in re.findall(rb'aime-2024-[0-9]+',line))
        files[str(p)]=hashfile(p)
    for p in ROOT.rglob('aime-*.json'):hist.update(re.findall('aime-2024-[0-9]+',p.name))
    print('history',len(files),sorted(hist),'overlap',sorted(hist&ids))
    assert hist.isdisjoint(ids)
    qs=[q for q in map(json.loads,Path('data/aime_2024.jsonl').read_text().splitlines()) if q['id'] in ids]
    async with aiohttp.ClientSession() as ses:
        cap=(await get_metrics(ses))['capacity']
        lens={q['id']:len(await tokenize(ses,q)) for q in qs}
    bound=max(required(lens[q],3072,m,n) for q,_,_,m,n,*_ in jobs)
    print('lengths',min(lens.values()),max(lens.values()),'peak bound',bound,cap)
    assert len(lens)==18 and max(lens.values())<=1024 and bound<=.9*cap and cap==52880
    dump(ROOT/'preflight3072.json',dict(history=files,previous=sorted(hist),lengths=lens,capacity=cap,bound=bound))
if __name__=='__main__':asyncio.run(main())
