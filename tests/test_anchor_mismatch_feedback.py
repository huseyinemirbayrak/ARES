"""Exact anchor-feedback regressions; scripted clients/referees, no code execution."""
import copy
import json

import pytest

from test_repair_feedback import BAD, GOOD, Model, Referee, problem, suite
from test_source_patch import reply, patch
from ares.agents.defender import DefenderAgent
from ares.agents.source_patch import apply_source_patch


def test_exact_source_text_and_strict_mismatch():
    edit=patch(original='return max(1, x)')
    before=copy.deepcopy(edit)
    result=apply_source_patch(BAD,edit)
    assert result['reason']=='original_text_mismatch'
    assert result['expected_original']=='    return max(1, x)'
    assert result['source_span_final_newline']=='\n'
    assert not result['patch_applied'] and result['code'] is None and edit==before


@pytest.mark.parametrize('ending',['\n','\r\n',''])
def test_indentation_punctuation_and_final_line_ending_preserved(ending):
    source='def f(x):'+(ending or '\n')+'\tif x == 0:'+ending
    result=apply_source_patch(source,patch(original='if x == 0',replacement='unchanged choice'))
    assert result['expected_original']=='\tif x == 0:'
    assert result['source_span_final_newline']==ending


def test_multiline_feedback_preserves_internal_crlf_and_spaces():
    source='def f(x):\r\n    y = x\r\n    return y\r\n'
    result=apply_source_patch(source,patch(original='wrong',start=2,end=3))
    assert result['expected_original']=='    y = x\r\n    return y'
    assert result['expected_original']+result['source_span_final_newline']==''.join(source.splitlines(keepends=True)[1:3])


@pytest.mark.parametrize('start,end',[(0,1),(-1,1),(3,3),(2,1),(True,2)])
def test_invalid_source_numbers_never_echo_or_select_another_span(start,end):
    result=apply_source_patch(BAD,patch(original='wrong',start=start,end=end))
    assert result['reason'] in ('nonexistent_source_span','invalid_patch_schema')
    assert 'expected_original' not in result and 'source_span_final_newline' not in result
    assert not result['patch_applied']


def test_next_feedback_contains_selected_buggy_span_only():
    p=problem();p.description='Clamp negative inputs to zero'
    first=reply(patch(original='return max(1, x)'))
    second=reply()
    # Only formatting was rejected; retaining the hypothesis must remain possible.
    first['root_cause_hypothesis']=second['root_cause_hypothesis']
    client=Model([first,second]);ref=Referee()
    out,final=DefenderAgent(llm_client=client,repair_patch_mode='structured').repair_candidates(
        p,BAD,suite(BAD,p.test_cases),ref,[],budget=3)
    a=out.repair_attempts[0]
    anchor=a['feedback']['anchor_mismatch']
    assert anchor['expected_original']=='    return max(1, x)' and anchor['final_newline']=='\n'
    assert 'keep the selected span' in anchor['message']
    assert a['feedback']['hypothesis_status']=='not_evaluated_anchor_mismatch'
    assert out.repair_attempts[1]['feedback_received']==a['feedback']
    user=client.prompts[1][1]
    assert json.dumps(anchor,separators=(',',':')) in user
    assert 'SECRET_REFERENCE' not in user and 'PRIVATE_ATTACK_STRATEGY' not in user and GOOD not in user
    assert first['patch']==a['structured_patch'] and not a['patch_applied']
    assert ref.calls==[GOOD] and final.passed_count==5
    assert out.repair_protocol['budget']==3 and len(out.repair_attempts)==2


def test_exact_feedback_does_not_relax_applicator():
    bad=patch(original='return max(1, x)')
    result=apply_source_patch(BAD,bad)
    assert apply_source_patch(BAD,bad)['reason']=='original_text_mismatch'
    corrected={**bad,'original':result['expected_original']}
    applied=apply_source_patch(BAD,corrected)
    assert applied['patch_applied'] and applied['code']==GOOD
    assert bad['original']=='return max(1, x)'
