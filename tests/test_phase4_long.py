from scripts.phase4_counted import required,batch_sizes
from scripts.phase4_schedule import prepare

def test_batch():
    for n,arr in [(8,[8]),(16,[8,8]),(32,[12,12,8])]:
        assert batch_sizes('static'+str(n),n)==arr and sum(arr)==n
    for m in ['adaptive','temporal','random']:
        assert batch_sizes(m,32)==[32]
def test_capacity():
    assert required(440,3072,'adaptive',32)==42240
    assert required(440,3072,'static32',32)==42240
    assert required(440,3072,'temporal',32)==28160
    assert required(1024,3072,'adaptive',32)>.9*52880
def test_distinct_seeds():
    from pathlib import Path
    import pytest
    if not Path('data/aime_dev.jsonl').exists():
        pytest.skip('Run this integration check after preparing AIME')
    jobs=prepare()
    assert len({b+i for q,s,p,m,n,b,r in jobs for i in range(n)})==1728
