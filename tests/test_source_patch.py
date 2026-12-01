"""Exact edit and orchestration checks; only marked authored snippets use Docker."""
import copy
import json
import os

import pytest

from test_repair_feedback import BAD, GOOD, Model, Referee, problem, response, suite, orchestrator
from ares.agents.defender import DefenderAgent
from ares.agents.source_patch import apply_source_patch, numbered_source, readable_trace
from ares.referee.deterministic_referee import DeterministicReferee


def patch(replacement='    return max(0, x)', original='    return max(1, x)', start=2,end=2):
    return dict(start_line=start,end_line=end,original=original,replacement=replacement)


def reply(edit=None):
    value=response(GOOD);value.pop('repaired_code')
    value['patch']=patch() if edit is None else edit
    value['evidence']='Source line 2 returns 1 for input -1 instead of 0'
    return value


def generate(replies,ref=None,budget=3,mode='structured'):
    p=problem();ref=ref or Referee();client=Model(replies);client.num_ctx=4096
    out,final=DefenderAgent(llm_client=client,repair_patch_mode=mode).repair_candidates(
        p,BAD,suite(BAD,p.test_cases),ref,[],budget=budget)
    return out,final,ref,client


def test_exact_patch_application_does_not_mutate_model_edit():
    edit=patch();before=copy.deepcopy(edit)
    result=apply_source_patch(BAD,edit)
    assert result['structured_patch_valid'] and result['patch_applied']
    assert result['code']==GOOD and edit==before


def test_multiline_and_crlf_outside_span_preserved():
    code='def f(x):\r\n    y = x\r\n    return y\r\n'
    edit=patch('    y = x + 1\r\n    return y','    y = x\r\n    return y',2,3)
    assert apply_source_patch(code,edit)['code']=='def f(x):\r\n    y = x + 1\r\n    return y\r\n'


@pytest.mark.parametrize('edit,reason',[
    (patch(start=0),'nonexistent_source_span'),(patch(start=99,end=99),'nonexistent_source_span'),
    (patch(start=2,end=1),'nonexistent_source_span'),(patch(start=True),'invalid_patch_schema'),
    (patch(original='    return nonexistent'),'original_text_mismatch'),
    (patch(original='return max(1, x)'),'original_text_mismatch'),
    (patch(original='0002 |     return max(1, x)'),'original_text_mismatch'),
    ({'start_line':2},'invalid_patch_schema')])
def test_bad_anchor_rejected_without_application(edit,reason):
    result=apply_source_patch(BAD,edit)
    assert result['reason']==reason and not result['structured_patch_valid'] and not result['patch_applied']


def test_noop_patch_distinguishes_anchor_validity_from_application():
    out,_,ref,_=generate([reply(patch('    return max(1, x)'))],budget=1)
    a=out.repair_attempts[0]
    assert a['reason']=='unchanged_patch' and a['structured_patch_valid'] and not a['patch_applied']
    assert not a['docker_evaluated'] and not a['verified_successful_repair'] and not ref.calls


def test_ast_equivalent_patch_is_not_a_repair():
    out,_,ref,_=generate([reply(patch('    return (max(1, x))'))],budget=1)
    a=out.repair_attempts[0]
    assert a['reason']=='unchanged_patch' and a['patch_applied'] and not ref.calls


def test_invalid_syntax_after_application_and_retry():
    bad=reply(patch('    return ('));bad['root_cause_hypothesis']='The return expression fails for boundary input'
    out,final,ref,_=generate([bad,reply()])
    first=out.repair_attempts[0]
    assert first['reason']=='invalid_syntax_or_missing_function' and first['patch_applied']
    assert not first['docker_evaluated'] and final.passed_count==5 and len(ref.calls)==1


def test_structured_statuses_are_separate_and_legacy_code_cannot_override():
    value=reply();value['repaired_code']='MUST_NOT_EXECUTE_OR_OVERRIDE_PATCH'
    original=copy.deepcopy(value)
    out,final,ref,_=generate([value])
    a=out.repair_attempts[0]
    assert all(a[k] for k in ('structured_patch_valid','patch_applied','referee_evaluated','docker_evaluated','verified_successful_repair'))
    assert a['raw_response']==original and a['structured_patch']==original['patch']
    assert a['repaired_code']==GOOD and ref.calls==[GOOD] and final.passed_count==5


def test_full_function_only_is_rejected_in_strict_mode():
    out,_,ref,_=generate([response(GOOD)]*3)
    assert len(out.repair_attempts)==3 and not ref.calls
    assert all(a['reason']=='missing_structured_patch' for a in out.repair_attempts)
    assert all(a['patch_mode']=='structured' for a in out.repair_attempts)


def test_legacy_mode_explicitly_labeled_and_auto_detects_structured_patch():
    legacy,_,_,_=generate([response(GOOD)],mode='legacy_full_function')
    assert legacy.repair_attempts[0]['patch_mode']=='legacy_full_function'
    auto,_,_,_=generate([reply()],mode='auto')
    assert auto.repair_attempts[0]['patch_mode']=='structured'


def test_patch_evidence_is_mandatory():
    value=reply();value.pop('evidence')
    out,_,ref,_=generate([value],budget=1)
    assert out.repair_attempts[0]['reason']=='missing_patch_evidence' and not ref.calls


@pytest.mark.parametrize('replacement,reason',[
    ('    return max(1, x)\n\nunused = 2','irrelevant_patch'),
    ('    return max(0, x)\n\nunused = 2','outside_target_function')])
def test_unrelated_module_changes_are_not_tested(replacement,reason):
    out,_,ref,_=generate([reply(patch(replacement))],budget=1)
    a=out.repair_attempts[0]
    assert a['structured_patch_valid'] and a['patch_applied'] and a['reason']==reason
    assert not a['docker_evaluated'] and not ref.calls


def test_referee_security_rejection_is_not_labeled_docker_tested(monkeypatch):
    class StaticReferee(DeterministicReferee):
        def trace_failing_test(self,*args):return {'status':'unit_test_double','events':[]}
    def forbidden(*args,**kwargs):pytest.fail('Security-rejected code must not execute')
    monkeypatch.setattr('ares.referee.deterministic_referee.run_python',forbidden)
    out,final,_,_=generate([reply(patch('    import os\n    return max(0, x)'))],StaticReferee(),budget=1)
    a=out.repair_attempts[0]
    assert a['referee_evaluated'] and not a['docker_evaluated'] and not a['verified_successful_repair']
    assert not final.syntax_valid and 'SecurityPolicyViolation' in final.syntax_or_runtime_error


def test_ineffective_applied_patch_has_no_verified_success():
    first=reply(patch('    return max(1, x) + 0'))
    first['root_cause_hypothesis']='The return arithmetic causes the observed boundary failure'
    out,final,ref,_=generate([first,reply()])
    a=out.repair_attempts[0]
    assert a['structured_patch_valid'] and a['patch_applied'] and a['docker_evaluated']
    assert a['reason']=='ineffective_patch' and not a['verified_successful_repair']
    assert out.repair_attempts[1]['feedback_received']['hypothesis_contradicted']
    assert final.passed_count==5 and len(ref.calls)==2


def test_numbered_source_and_readonly_trace_not_private_data():
    trace={'status':'ok','actual':1,'events':[{'event':'line','line':2,'locals':{'x':-1}},
           {'event':'branch','line':2,'taken':True},{'event':'return','line':2,'locals':{'x':-1}}], 'truncated':False}
    class Traced(Referee):
        def trace_failing_test(self,*args):return trace
    out,_,_,client=generate([reply()],Traced())
    system,user=client.prompts[0]
    assert numbered_source(BAD) in user and 'BEGIN EDITABLE SOURCE' in user
    assert readable_trace(trace) in user and 'READ-ONLY OBSERVATIONS' in user
    assert 'Line 2 condition true.' in user and 'L2 {' not in user
    assert 'SECRET_REFERENCE' not in user and 'PRIVATE_ATTACK_STRATEGY' not in user and GOOD not in user
    assert 'evidence' in system and 'exact original' in system
    b=out.repair_attempts[0]['prompt_budget'];assert b['input_token_upper_bound']+b['reserved_output_tokens']<=4096


def test_metrics_memory_and_completed_resume(tmp_path):
    orch,memory,ref=orchestrator(tmp_path,Model([reply()]))
    orch.defender.repair_patch_mode='structured'
    result=orch.run_self_play(1,0,False)
    assert result['source_patch_metrics_v5']==dict(schema='source-anchored-repair-v1',valid_structured_patches=1,
        applied_patches=1,docker_tested_proposals=1,verified_successful_repairs=1,accepted_rounds=1)
    assert memory._build_bundle_dict(role='attacker')['defender_repair_lessons']==[]
    memory.close()
    again,memory,ref=orchestrator(tmp_path,Model([]),True);again.defender.repair_patch_mode='structured'
    assert again.run_self_play(1,0,False)['defender_wins']==1 and not ref.calls
    memory.close()


def test_structured_interruption_retries_only_incomplete_task(tmp_path):
    invalid=reply(patch(original='nonexistent text'))
    orch,memory,_=orchestrator(tmp_path,Model([invalid,RuntimeError('interrupted')]))
    orch.defender.repair_patch_mode='structured'
    with pytest.raises(RuntimeError,match='interrupted'):orch.run_self_play(1,0,False)
    doc=json.loads((tmp_path/'cp.json').read_text(encoding='utf-8'))
    assert doc['state']['turn_id']==0 and doc['incomplete_turn']['repair_proposals'][0]['structured_patch']==invalid['patch']
    memory.close()
    resumed,memory,_=orchestrator(tmp_path,Model([reply()]),True);resumed.defender.repair_patch_mode='structured'
    try:
        assert resumed.run_self_play(1,0,False)['defender_wins']==1
        assert len(resumed.checkpoint.document['interrupted_attempts'])==1
        assert len(memory.defender_repair_lessons)==1
    finally:memory.close()


def test_patch_mode_resume_mismatch_rejected(tmp_path):
    orch,memory,_=orchestrator(tmp_path,Model([reply()]));orch.defender.repair_patch_mode='structured'
    orch.run_self_play(1,0,False);memory.close()
    resumed,memory,_=orchestrator(tmp_path,Model([]),True)
    try:
        with pytest.raises(ValueError,match='fingerprint mismatch'):resumed.run_self_play(1,0,False)
    finally:memory.close()


trusted=pytest.mark.skipif(os.environ.get('ARES_TEST_DOCKER')!='1',reason='Trusted authored Docker snippets only')


@trusted
def test_trusted_docker_structured_repair_and_ineffective_edit():
    p=problem();ref=DeterministicReferee(execution_backend='docker')
    initial=ref.execute_test_suite(BAD,p.test_cases)
    first=reply(patch('    return max(1, x) + 0'))
    first['root_cause_hypothesis']='The return arithmetic causes boundary failure'
    out,final=DefenderAgent(llm_client=Model([first,reply()]),repair_patch_mode='structured').repair_candidates(
        p,BAD,initial,ref,[])
    assert [a['suite']['passed_count'] for a in out.repair_attempts]==[3,5]
    assert all(a['docker_evaluated'] for a in out.repair_attempts)
    assert not out.repair_protocol['first_attempt_success'] and out.repair_protocol['final_success']
    assert final.passed_count==5
