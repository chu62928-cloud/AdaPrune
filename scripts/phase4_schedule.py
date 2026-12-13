"""Prepare the proposed schedule using question IDs only. No generation or scoring."""
from pathlib import Path
import csv,hashlib,json,sys
from scripts.phase4_counted import METHODS,DEV_SHA,hashfile
TEST_SHA='8cf8730b7600aaa68c3e5c0cd7a6ee026f5ea42abb130f9c63b044dbb353d1ad'
IDS_SHA='2c332f316bc5cca4f07e5a0db0208c25dbda994b2f09c7fe950aa7cd88958f12'
def prepare():
    assert hashfile('data/aime_2024.jsonl')==TEST_SHA and hashfile('data/aime_dev.jsonl')==DEV_SHA
    test=[json.loads(x)['id'] for x in Path('data/aime_2024.jsonl').read_text().splitlines()]
    prev=['aime-2024-61', 'aime-2024-62', 'aime-2024-66', 'aime-2024-67', 'aime-2024-69', 'aime-2024-74', 'aime-2024-76', 'aime-2024-78', 'aime-2024-80', 'aime-2024-83', 'aime-2024-84', 'aime-2024-87']
    ids=[qid for qid in test if qid not in prev]
    assert len(set(ids))==len(ids)==18 and set(ids).isdisjoint(prev) and len(set(test))==30
    assert hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()==IDS_SHA
    jobs=[]
    for i,q in enumerate(ids):
        for j,seed in enumerate((2026,2027,2028)):
            # Separate the public batch label from the candidate seed. Avoid a one-step seed overlap.
            base=2026+10000000*j+100003*i
            offset=(i+2*j)%6
            for pos,m in enumerate(METHODS[offset:]+METHODS[:offset]):
                n=int(m[6:]) if m.startswith('static') else 32
                jobs.append([q,seed,pos+1,m,n,base,91827+10000000*j+i])
    assert len(jobs)==324 and sum(r[4] for r in jobs)==8208
    assert len(set((r[0],r[1],r[3]) for r in jobs))==324
    assert len({r[5]+k for r in jobs for k in range(r[4])})==18*3*32
    return jobs
if __name__=='__main__':
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['question_id','repeat_label','order','method','n','seed_base','random_prune_seed'])
    w.writerows(prepare())
