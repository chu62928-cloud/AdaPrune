"""Pure CPU checks for the online policy, no model or API calls."""
import itertools
import math
import random
import pytest
from scripts.phase4_counted import choose, entropy, locked_vote, read_metrics
from dp.answers import vote

def test_top_five_is_numeric_not_insertion_order():
    v = dict(zip('abcdef',map(math.log,[.005,.1,.2,.25,.1,.1])))
    assert entropy(v)==entropy({k:v[k] for k in 'bcdef'})
    with pytest.raises(ValueError):entropy({'a':-1})
    with pytest.raises(ValueError):entropy(dict.fromkeys(range(5),0))

def test_identical_prefix_different_suffix():
    first=[[.2]*128+[1.5]*128, [.1]*128+[1.2]*128,[.4]*128+[0]*128,[.3]*128+[0]*128]
    ids=list(range(4))
    for h in (first,[x[:128] for x in first]):
        keep,keys=choose('temporal',ids,h,128,4,random.Random(0))
        assert keep==[0,1] and keys[0][1]==.2

def test_trigger_priority_and_short_prefix():
    h=[[.1]*32+[.2]*32+[.3]*32,[.8]*57,[.5]*128,[.9]*128]
    keep,key=choose('temporal',list(range(4)),h,128,4,random.Random(0))
    assert keep==[1,2] and key[0][0] and not key[1][0]

def test_adaptive_ceiling_floor():
    for path,want in [([.15]*256,(24,12)),([.1]*32+[.3]*32+[.4]*192,(8,4))]:
        hs=[path for _ in range(32)]
        ids=list(range(32))
        for cp,k in zip((128,256),want):
            ids,_=choose('adaptive',ids,hs,cp,32,random.Random(1))
            assert len(ids)==k

def test_random_independent_of_entropy():
    a,b=[[.1]*256]*32,[[.7]*256]*32
    assert choose('random',list(range(32)),a,128,32,random.Random(3))[0]==choose('random',list(range(32)),b,128,32,random.Random(3))[0]

def test_consensus_safe_with_invalid_and_ties():
    assert locked_vote(['11']*5,3)
    assert not locked_vote(['11']*4,4)
    assert not locked_vote([],0)
    for fixed in itertools.product([None,'1','2','3'],repeat=5):
        if locked_vote(fixed,2):
            for future in itertools.product([None,'1','2','3'],repeat=2):
                assert vote(fixed)[0]==vote(future+fixed)[0]

def test_capacity_without_model_tag():
    v='vllm:cache_config_info{engine="0",kv_cache_size_tokens="34560"} 1\n'
    for key in ('generation_tokens_total','kv_cache_usage_perc','num_requests_running','num_requests_waiting','num_preemptions_total','prompt_tokens_total'):
        v+=f'vllm:{key}{{model_name="qwen3-8b"}} 0\n'
    for end in ('stop','length','abort','error'):
        v+=f'vllm:request_success_total{{model_name="qwen3-8b",finished_reason="{end}"}} 0\n'
    assert read_metrics(v)['capacity']==34560

def test_audit_digest_supports_paths_and_strings():
    from pathlib import Path
    from scripts.phase4_reconcile import sha
    assert sha(__file__)==sha(Path(__file__))

def test_audit_aggregates_throughput_and_speedup():
    from scripts.phase4_reconcile import summarize,LABELS
    rows=[]
    for method in LABELS:
        for n in [1,2,3]:
            rows.append(dict(method=method,correct=(n!=3),tokens=10*n,elapsed_s=n*(2 if method=='static32' else 1),
                client_cancels=0,early_stop=0,preempt=0,abort=0,length=0,stop=1,error=0,positions=n*10,
                peak_engine_mib=1,peak_used_mib=1,peak_running=1,peak_kv=.2,peak_competing_mib=0))
    result=summarize(rows)
    assert result['static32']['tps']==5 and result['temporal']['tps']==10
    assert result['temporal']['speedup']==2 and result['static8']['correct']==2
