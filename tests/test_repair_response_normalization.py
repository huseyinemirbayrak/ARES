"""Response/prompt regressions: scripted clients only, no code or model execution."""
import copy
import json

import pytest

from test_repair_feedback import BAD, GOOD, Model, Referee, problem, response, suite
from ares.agents.defender import DefenderAgent
from ares.agents.repair_debugging import normalize_analysis, compact_trace, fit_prompt
from ares.agents.llm_client import LocalLLMClient


ANALYSIS = {"input": "f(-1)", "expected": 0, "actual": 1, "error": "Expected 0, got 1"}


def run(reply, ref=None):
    p=problem();client=Model([reply]);ref=ref or Referee()
    out,result=DefenderAgent(llm_client=client).repair_candidates(p,BAD,suite(BAD,p.test_cases),ref,[],budget=1)
    return out,result,ref,client


def test_structured_analysis_normalized_and_raw_audited():
    reply=response(GOOD);reply['failure_analysis']=copy.deepcopy(ANALYSIS)
    original=copy.deepcopy(reply)
    out,_,ref,_=run(reply)
    record=out.repair_attempts[0]
    assert record['raw_response']==original==reply
    assert isinstance(record['failure_analysis'],str)
    assert 'expected: 0' in record['failure_analysis'] and 'actual: 1' in record['failure_analysis']
    assert record['status']=='accepted' and ref.calls==[GOOD]


@pytest.mark.parametrize('analysis',[None,'','   ',{},[],{'unrelated':'hello world'},
    {'analysis':''},{'explanation':'my favorite food today'},'bananas are delicious',
    {'input':'f(0)','expected':0,'actual':1}, {'error':{}}, {'explanation':'The branch returns wrong value','actual':float('nan')}])
def test_invalid_analysis_rejected(analysis):
    assert normalize_analysis(analysis) is None
    reply=response(GOOD);reply['failure_analysis']=analysis
    out,_,ref,_=run(reply)
    assert out.repair_attempts[0]['reason']=='invalid_failure_analysis'
    assert not ref.calls


def test_unchanged_reason_precedes_format_and_hypothesis_errors():
    reply=response(BAD+'# unchanged\n');reply['failure_analysis']={};reply.pop('root_cause_hypothesis')
    out,_,ref,_=run(reply)
    record=out.repair_attempts[0]
    assert record['reason']=='unchanged_patch'
    assert record['feedback']['response_format_errors']==['invalid_failure_analysis','missing_root_cause_hypothesis']
    assert not ref.calls


def test_structured_analysis_no_longer_masks_unchanged_patch():
    reply=response(BAD);reply['failure_analysis']=ANALYSIS
    out,_,ref,_=run(reply)
    r=out.repair_attempts[0]
    assert r['reason']=='unchanged_patch' and r['feedback']['response_format_errors']==[]
    assert r['feedback']['normalized_failure_analysis']==r['failure_analysis']
    assert not ref.calls


def test_redundant_reason_precedes_format_error():
    reply=response('def f(x):\n    if x == 0 or x == 0: return 0\n    return x\n')
    reply['failure_analysis']=None
    out,_,ref,_=run(reply)
    assert out.repair_attempts[0]['reason']=='syntactically_redundant_boolean_term'
    assert not ref.calls


def test_hypothesis_remains_mandatory():
    reply=response(GOOD);reply['root_cause_hypothesis']=' '
    out,_,ref,_=run(reply)
    assert out.repair_attempts[0]['reason']=='missing_root_cause_hypothesis'
    assert not ref.calls


def test_full_trace_and_retry_fit_context_without_private_data():
    trace={'status':'ok','actual':1,'truncated':False,'test_id':'T0','events':[
        {'event':'line','line':2,'locals':{'x':-1,'arr':list(range(8)),'i':i}} for i in range(30)]}
    trace['events'] += [{'event':'branch','line':2,'taken':False},
                        {'event':'return','line':2,'locals':{'x':-1,'i':29}}]
    class TraceRef(Referee):
        def trace_failing_test(self,*args):return trace
    client=Model([response(BAD),response(GOOD)]);client.num_ctx=4096
    p=problem();p.candidate_mutations=[]
    out,_=DefenderAgent(llm_client=client).repair_candidates(p,BAD,suite(BAD,p.test_cases),TraceRef(),['PRIVATE_DEFENDER_LESSON'*2000])
    rendered=compact_trace(trace)
    assert all(rendered in user for _,user in client.prompts)
    assert rendered.count('L2 ')==30 and 'B2 false' in rendered and 'R2 ' in rendered
    assert all('SECRET_REFERENCE' not in user and GOOD not in user for _,user in client.prompts)
    assert 'faulty path' in client.prompts[0][0] and 'HOW' in client.prompts[0][0]
    for attempt in out.repair_attempts:
        budget=attempt['prompt_budget']
        assert budget['input_token_upper_bound']+budget['reserved_output_tokens']<=4096
        assert budget['memory_lessons_omitted']==1 and budget['trace_complete_in_prompt']


def test_required_evidence_too_large_fails_explicitly():
    with pytest.raises(ValueError,match='repair_prompt_exceeds_context'):
        fit_prompt('system','full trace '+('x'*5000),[],4096)


def test_output_reserve_reaches_ollama_request(monkeypatch):
    requests=[]
    class Reply:
        status_code=200
        def raise_for_status(self):pass
        def json(self):return {'message':{'content':'{"ok":true}'}}
    def post(*args,**kwargs):requests.append(kwargs['json']);return Reply()
    monkeypatch.setattr('ares.agents.llm_client.httpx.post',post)
    client=LocalLLMClient(mode='ollama',model_name='qwen2.5-coder:3b',num_ctx=4096)
    client._server_reachable=True
    assert client.generate_json('system','user',max_output_tokens=768)=={'ok':True}
    assert requests[0]['options']['num_predict']==768
    assert requests[0]['options']['num_ctx']==4096
