"""Retry-context regressions: archived JSON and scripted clients; no model/container calls."""
import json
from pathlib import Path

import pytest

from test_repair_feedback import BAD, GOOD, Model, Referee, problem, suite
from test_source_patch import reply, patch
from ares.agents.defender import DefenderAgent
from ares.agents import repair_generation
from ares.agents.repair_debugging import fit_prompt
from ares.agents.source_patch import numbered_source, readable_trace
from ares.datasets.external_suites import load_quixbugs_suite
from ares.models import SuiteExecutionResult


ARCHIVE = Path(__file__).resolve().parents[1] / 'experiment_runs/quixbugs1_3b_20261201T120249Z_f0e25e18/outputs/self_play_turns.jsonl'


def test_archived_three_requests_fit_without_removing_evidence(monkeypatch):
    if not ARCHIVE.is_file():
        pytest.skip('Local archived pilot required for exact historical regression')
    record=json.loads(ARCHIVE.read_text(encoding='utf-8').strip())
    archived=record['defender_output']['repair_attempts']
    trace=archived[0]['trace_evidence']
    code=record['attacker_output']['mutated_code']
    p=next(p for p in load_quixbugs_suite() if p.problem_id=='QUIX-003')
    public_spec=p.description
    # Sentinel proves the reference field is not used in any request.
    p.clean_code='CLEAN_REFERENCE_MUST_NOT_LEAK'
    class RecordedReferee(Referee):
        def trace_failing_test(self,*args):return trace
        def execute_test_suite(self,*args):pytest.fail('Archived proposals must not execute code')
    client=Model([a['raw_response'] for a in archived]);client.num_ctx=4096
    observed=[]
    def guard(system,user,memories,num_ctx,**kwargs):
        # Call the unchanged real guard. No increased context or stub allowance.
        assert num_ctx==4096 and kwargs['output_tokens']==512
        result=fit_prompt(system,user,memories,num_ctx,**kwargs)
        observed.append(result[1]['input_token_upper_bound']+result[1]['reserved_output_tokens'])
        return result
    monkeypatch.setattr(repair_generation,'fit_prompt',guard)
    out,final=DefenderAgent(llm_client=client,repair_patch_mode='structured').repair_candidates(
        p,code,SuiteExecutionResult.model_validate(record['verdict']['attacker_suite_result']),RecordedReferee(),[])
    assert len(client.prompts)==3 and observed[0]==3646
    assert all(value<=4096 for value in observed) and observed[1]<4324
    print('ARCHIVED_CONTEXT_BEFORE',[3646,4324,3764])
    print('ARCHIVED_CONTEXT_AFTER',observed)
    assert [a['raw_response'] for a in out.repair_attempts]==[a['raw_response'] for a in archived]
    assert [a['reason'] for a in out.repair_attempts]==['original_text_mismatch','missing_structured_patch','missing_structured_patch']
    for system,user in client.prompts:
        assert numbered_source(code) in user and public_spec in user
        assert readable_trace(trace) in user
        assert 'BEGIN EDITABLE SOURCE' in user and 'READ-ONLY OBSERVATIONS' in user
        assert 'patch:{start_line:int,end_line:int,original:string,replacement:string}' in system
        assert 'find_first_in_sorted([3, 4, 5, 5, 5, 5, 6], 5)' in user
        assert '"expected":2,"actual":-1' in user
        assert 'CLEAN_REFERENCE_MUST_NOT_LEAK' not in user and 'PRIVATE_ATTACKER_MEMORY' not in user
        assert 'elif x <= arr[mid]:' not in user
    anchor=out.repair_attempts[0]['feedback']['anchor_mismatch']
    assert anchor['expected_original']=='        if x == arr[mid] and (mid == 0 or x != arr[mid - 1]):'
    assert anchor['final_newline']=='\n'
    retry=client.prompts[1][1]
    assert json.dumps(anchor,separators=(',',':')) in retry
    assert 'Selected span 6..6' in retry and 'original_text_mismatch' in retry
    assert 'YOUR PREVIOUS PATCH' not in retry and 'PREVIOUS HYPOTHESIS' not in retry
    assert 'missing_structured_patch' in client.prompts[2][1]
    assert not any(a['patch_applied'] or a['docker_evaluated'] for a in out.repair_attempts)
    assert final.failed_count==1 and not out.repair_protocol['final_success']
    # Larger inputs still fail; successfully fitting this archive is not a bypass.
    with pytest.raises(ValueError,match='repair_prompt_exceeds_context'):
        fit_prompt(client.prompts[0][0],client.prompts[0][1]+'x'*4096,[],4096,output_tokens=512)


def test_unapplied_rejection_summary_and_exact_anchor_are_portable():
    first=reply(patch(original='return max(1, x)'))
    corrected=reply()
    first['root_cause_hypothesis']=corrected['root_cause_hypothesis']
    client=Model([first,corrected]);client.num_ctx=4096
    p=problem();ref=Referee()
    out,final=DefenderAgent(llm_client=client,repair_patch_mode='structured').repair_candidates(
        p,BAD,suite(BAD,p.test_cases),ref,[])
    retry=client.prompts[1][1]
    assert 'PREVIOUS PROPOSAL 1: no applied patch. Selected span 2..2.' in retry
    assert '"expected_original":"    return max(1, x)"' in retry
    assert out.repair_attempts[0]['structured_patch']==first['patch']
    assert final.passed_count==5 and ref.calls==[GOOD]


def test_applied_failed_patch_keeps_code_hypothesis_and_new_failure():
    first=reply(patch('    return max(1, x) + 0'))
    first['root_cause_hypothesis']='The return arithmetic causes the observed boundary failure'
    client=Model([first,reply()]);client.num_ctx=4096
    p=problem();ref=Referee()
    out,_=DefenderAgent(llm_client=client,repair_patch_mode='structured').repair_candidates(
        p,BAD,suite(BAD,p.test_cases),ref,[])
    retry=client.prompts[1][1]
    assert 'YOUR PREVIOUS PATCH' in retry and 'PREVIOUS HYPOTHESIS' in retry
    assert first['root_cause_hypothesis'] in retry
    assert json.dumps(first['patch'],separators=(',',':')) in retry
    assert out.repair_attempts[0]['feedback']['failures']
    assert out.repair_attempts[1]['feedback_received']==out.repair_attempts[0]['feedback']


def test_context_failure_still_occurs_before_generation():
    client=Model([]);client.num_ctx=4096
    p=problem();p.description='An intentionally excessive specification. '*200
    with pytest.raises(ValueError,match='repair_prompt_exceeds_context'):
        DefenderAgent(llm_client=client,repair_patch_mode='structured').repair_candidates(
            p,BAD,suite(BAD,p.test_cases),Referee(),[])
    assert not client.prompts
