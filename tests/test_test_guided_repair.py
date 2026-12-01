"""No-execution unit checks; explicitly opted-in Docker checks use authored snippets only."""
import json
import os
import subprocess

import pytest

from test_repair_feedback import BAD, GOOD, Model, Referee, problem, response, suite
from ares.agents.defender import DefenderAgent
from ares.agents.repair_debugging import stagnation_reason
from ares.models import AttackerOutput, canonical_prediction
from ares.referee import execution_trace
from ares.referee.deterministic_referee import DeterministicReferee


def test_unchanged_comments_and_repeated_ast():
    assert stagnation_reason(BAD + '# comment\n', [BAD]) == 'unchanged_patch'
    assert stagnation_reason(GOOD, [BAD]) is None


def test_redundant_boolean_without_rewriting():
    code = 'def f(x):\n    if x == 0 or x == 1 or x == 0: return 1\n    return x\n'
    assert stagnation_reason(code, [BAD]) == 'syntactically_redundant_boolean_term'
    # Repeated calls may have side effects and are not claimed redundant.
    assert stagnation_reason('def f(x):\n    return g() or g()\n', [BAD]) is None


def test_failed_hypothesis_feedback_and_no_reference_leak():
    p = problem()
    ineffective = BAD.replace('max(1, x)', 'max(1, x) + 0')
    client = Model([response(ineffective), response(GOOD)])
    ref = Referee()
    out, final = DefenderAgent(llm_client=client).repair_candidates(p, BAD, suite(BAD,p.test_cases), ref, [])
    first = out.repair_attempts[0]
    assert first['feedback']['hypothesis_contradicted']
    assert first['feedback']['root_cause_verified'] is False
    assert first['feedback']['unchanged_visible_test_observations']
    assert out.repair_attempts[1]['feedback_received'] == first['feedback']
    assert 'PREVIOUS HYPOTHESIS' in client.prompts[1][1]
    assert 'OBSERVED INITIAL FAILURE' in client.prompts[0][1]
    assert 'SECRET_REFERENCE' not in str(client.prompts)
    assert GOOD not in client.prompts[0][1]
    assert final.passed_count == 5 and len(ref.calls) == 2


def test_missing_hypothesis_consumes_budget_without_execution():
    reply=response(GOOD);reply.pop('root_cause_hypothesis')
    p=problem();ref=Referee()
    out,final=DefenderAgent(llm_client=Model([reply]*3)).repair_candidates(p,BAD,suite(BAD,p.test_cases),ref,[])
    assert not ref.calls and len(out.repair_attempts)==3 and final.failed_count==2
    assert out.repaired_code == BAD and not out.repair_protocol['final_success']


def test_repeated_failed_hypothesis_requires_revision():
    p=problem();ref=Referee()
    first=response(BAD.replace('max(1, x)','max(1, x) + 0'))
    second=response(GOOD);second['root_cause_hypothesis']=first['root_cause_hypothesis']
    out,_=DefenderAgent(llm_client=Model([first,second])).repair_candidates(
        p,BAD,suite(BAD,p.test_cases),ref,[],budget=2)
    assert out.repair_attempts[1]['reason']=='repeated_failed_hypothesis'
    assert len(ref.calls)==1 and not out.repair_protocol['final_success']
    assert out.repaired_code == first['repaired_code']


def test_unknown_classification_round_memory_and_report(tmp_path):
    from test_repair_feedback import orchestrator
    reply=response(GOOD);reply['predicted_defect_type']='Logic Error'
    orch,memory,_=orchestrator(tmp_path,Model([reply]))
    try:
        result=orch.run_self_play(1,0,False)
        assert result['defender_wins']==1
        assert result['test_guided_repair_metrics_v4']['unknown_classifications']==1
        assert result['repair_feedback_metrics_v3']['classification_matches_reference_label']==0
        assert orch.checkpoint.document['completed_turns'][0]['defender_output']['raw_predicted_defect_type']=='Logic Error'
    finally:
        memory.close()


def test_unknown_classification_is_not_a_match_and_keeps_raw_label():
    reply=response(GOOD);reply['predicted_defect_type']='Logic Error'
    p=problem();ref=Referee()
    out,final=DefenderAgent(llm_client=Model([reply])).repair_candidates(p,BAD,suite(BAD,p.test_cases),ref,[])
    assert canonical_prediction('Logic Error') == canonical_prediction(None) == 'unknown'
    assert out.predicted_defect_type == 'unknown' and out.raw_predicted_defect_type == 'Logic Error'
    attack=AttackerOutput(mutated_code=BAD,injected_defect_type='off_by_one_boundary',
        targeted_edge_case='test',attack_strategy='PRIVATE',explanation='test')
    verdict=ref.evaluate_turn(1,p,attack,out,attacker_suite=suite(BAD,p.test_cases),defender_suite=final)
    assert verdict.defense_repaired_all_tests and not verdict.classification_correct
    assert verdict.ground_truth_source == 'attacker_claim'


def test_trace_payload_uses_only_bug_and_visible_call(monkeypatch):
    calls=[]
    def fake(runner,payload,timeout,backend):
        calls.append((runner,json.loads(payload),timeout,backend))
        return subprocess.CompletedProcess([],0,'__ARES_TRACE__'+json.dumps({'status':'ok','events':[]}),'')
    monkeypatch.setattr(execution_trace,'run_python',fake)
    p=problem()
    execution_trace.trace_test(BAD,p.test_cases[0],3,'docker')
    _,payload,timeout,backend=calls[0]
    assert payload == {'code':BAD,'call':p.test_cases[0].call_expr,'setup':''}
    assert 'SECRET_REFERENCE' not in str(calls) and timeout == 3 and backend == 'docker'


def test_trace_timeout_and_blocked_program(monkeypatch):
    def timeout(*args): raise subprocess.TimeoutExpired('docker',3)
    monkeypatch.setattr(execution_trace,'run_python',timeout)
    assert execution_trace.trace_test(BAD,problem().test_cases[0],3,'docker')['status']=='timeout'
    assert execution_trace.trace_test('import os\n'+BAD,problem().test_cases[0],3,'docker')['status']=='blocked'


trusted=pytest.mark.skipif(os.environ.get('ARES_TEST_DOCKER')!='1',reason='Trusted Docker checks opt in')


@trusted
def test_trusted_docker_trace_is_bounded_and_has_branch_values():
    ref=DeterministicReferee(timeout_seconds=3,execution_backend='docker')
    code='def f(x):\n    y = x\n    if y < 0:\n        y = 1\n    return y\n'
    trace=ref.trace_failing_test(code,problem().test_cases[0])
    assert trace['actual']==1 and trace['status']=='ok'
    assert any(e['event']=='branch' and e['taken'] for e in trace['events'])
    assert any(e.get('locals',{}).get('x')==-1 for e in trace['events'])
    assert len(trace['events'])<=64 and len(json.dumps(trace))<6200
    loop='def f(x):\n    for i in range(200):\n        x = i\n    return x\n'
    bounded=ref.trace_failing_test(loop,problem().test_cases[0])
    assert bounded['truncated'] and len(bounded['events'])<=64
    ref.timeout_seconds=0.3
    assert ref.trace_failing_test('def f(x):\n    while True: pass\n',problem().test_cases[0])['status']=='timeout'


@trusted
def test_trusted_docker_repair_validation():
    p=problem();ref=DeterministicReferee(execution_backend='docker')
    initial=ref.execute_test_suite(BAD,p.test_cases)
    out,final=DefenderAgent(llm_client=Model([response(GOOD)])).repair_candidates(p,BAD,initial,ref,[])
    assert final.passed_count==5 and out.repair_attempts[0]['docker_evaluated']
    assert out.repair_attempts[0]['trace_evidence']['status']=='ok'
    assert out.repair_protocol['first_attempt_success']
