"""Scripted response/referee doubles only: no LLM or artifact execution."""
import json
import pytest

from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.agents.candidate_generation import derive_candidates
from ares.agents.candidate_quality import assess
from ares.datasets.external_suites import load_quixbugs_suite
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.models import CodeProblem, UnitTestCase, SuiteExecutionResult, SingleTestExecution, AttackerOutput
from ares.orchestrator.checkpoint import TurnCheckpoint
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee

BAD="def f(x):\n    return max(1, x)\n"
GOOD="def f(x):\n    return max(0, x)\n"


def problem():
    return CodeProblem(problem_id="P",title="training",mlcq_category="training",function_name="f",
        description="Clamp negative inputs to zero",clean_code="SECRET_REFERENCE_NEVER_SHARE",
        test_cases=[UnitTestCase(test_id=f"T{i}",description="training",call_expr=f"f({x})",expected_output=max(0,x))
                    for i,x in enumerate([-1,0,1,2,3])])


def suite(code,tests):
    n=0 if code==GOOD else 2
    return SuiteExecutionResult(syntax_valid=True,total_tests=5,passed_count=5-n,failed_count=n,
        failed_test_ids=[t.test_id for t in tests[:n]],passed_test_ids=[t.test_id for t in tests[n:]],
        test_details=[SingleTestExecution(test_id=t.test_id,description=t.description,call_expr=t.call_expr,
             expected_output=t.expected_output,actual_output=t.expected_output if i>=n else 1,passed=i>=n,
             is_edge_case=False,error_message=None if i>=n else "Expected 0, got 1") for i,t in enumerate(tests)])


class Referee(DeterministicReferee):
    def __init__(self):
        super().__init__();self.calls=[]
    def execute_test_suite(self,code,tests):
        self.calls.append(code)
        return suite(code,tests)
    def trace_failing_test(self,code,test):
        return {"status":"unit_test_double", "events":[]}


class Model(LocalLLMClient):
    def __init__(self,replies):
        super().__init__(mode="ollama",model_name="qwen2.5-coder:3b",temperature=0.1,seed=42)
        self.replies=iter(replies);self.prompts=[]
    def is_live_llm_available(self):return True
    def generate_json(self,system,user,**kwargs):
        self.prompts.append((system,user))
        value=next(self.replies)
        if isinstance(value,Exception):raise value
        return value


def response(code,defective=True):
    return {"is_defective":defective,"predicted_defect_type":"off_by_one_boundary" if defective else "clean",
        "defect_location_line":2,
        "failure_analysis":"Observed 1 instead of 0 for negative input",
        "root_cause_hypothesis":"The lower bound must be zero" if code==GOOD else "The existing boundary needs a different guard",
        "diagnosis":"boundary defect" if defective else "already clean","defense_strategy":"my patch", "repaired_code":code}


def test_false_clean_revised_after_feedback_without_oracle():
    p=problem();client=Model([response(BAD,False),response(GOOD)])
    agent=DefenderAgent(llm_client=client,strict_llm=True,hide_test_results=True);ref=Referee()
    out,final=agent.repair_candidates(p,BAD,suite(BAD,p.test_cases),ref,["DEFENDER_OWN_EXPERIENCE"])
    assert len(ref.calls)==1 and final.passed_count==5 and out.repaired_code==GOOD
    assert out.repair_protocol['initial_diagnosis']['is_defective'] is False
    assert not out.repair_protocol['first_attempt_success'] and out.repair_protocol['final_success']
    assert out.repair_attempts[0]['repaired_code']==BAD  # not silently fixed
    assert out.repair_attempts[1]['feedback_received']['passed']==3
    assert 'REFEREE FEEDBACK' in client.prompts[1][1]
    assert all('SECRET_REFERENCE' not in str(p) and 'AST edit catalog' not in str(p) for p in client.prompts)
    assert GOOD not in client.prompts[0][1]


@pytest.mark.parametrize('replies,expected_calls,success',[
    ([response(GOOD)],1,True),([response(BAD,False)]*3,0,False),([None,response(GOOD)],1,True)])
def test_early_stop_exhaustion_and_invalid_schema(replies,expected_calls,success):
    p=problem();ref=Referee();client=Model(replies)
    out,final=DefenderAgent(llm_client=client,strict_llm=True).repair_candidates(p,BAD,suite(BAD,p.test_cases),ref,[])
    assert len(ref.calls)==expected_calls
    assert out.repair_protocol['final_success']==success
    assert (final.passed_count==5)==success
    if not success:assert out.repaired_code==BAD and not out.is_defective


def test_blind_feedback_contains_no_test_answers():
    p=problem();client=Model([response(BAD),response(GOOD)])
    out,_=DefenderAgent(llm_client=client,blind_mode=True).repair_candidates(p,BAD,suite(BAD,p.test_cases),Referee(),[])
    fb=out.repair_attempts[1]['feedback_received']
    assert 'failures' not in fb and 'expected' not in json.dumps(fb)
    assert 'f(-1)' not in client.prompts[1][1]


class Attack:
    blind_mode=False;hide_test_results=True;candidate_budget=3
    llm_client=LocalLLMClient(mode='ollama')
    def attack_candidates(self,problem,memory,referee,memories,**kwargs):
        return AttackerOutput(mutated_code=BAD,injected_defect_type='off_by_one_boundary',targeted_edge_case='private',
            attack_strategy='PRIVATE_ATTACK_STRATEGY',explanation='private',used_llm=False,
            candidate_generation={'accepted':True}),suite(BAD,problem.test_cases)


def orchestrator(root,client,resume=False):
    memory=CogneeMemoryManager(store_dir=root/('m2' if resume else 'm1'),backend='local_graph')
    ref=Referee()
    agent=DefenderAgent(llm_client=client,strict_llm=True,hide_test_results=True)
    orch=ARESLangGraphOrchestrator(problems=[problem()],exam_problems=[],attacker=Attack(),defender=agent,
         referee=ref,memory=memory,output_dir=root/'out',checkpoint=TurnCheckpoint(root/'cp.json',{},resume))
    return orch,memory,ref


def test_round_metrics_memory_isolation_and_cached_evaluation(tmp_path):
    client=Model([response(BAD,False),response(GOOD)])
    orch,memory,ref=orchestrator(tmp_path,client)
    result=orch.run_self_play(1,0,False)
    assert len(ref.calls)==1  # unchanged proposal is rejected without execution
    metrics=result['repair_feedback_metrics_v3']
    assert metrics['first_attempt_repairs']==0 and metrics['final_repairs']==1
    assert metrics['initial_diagnosis_correct']==0 and metrics['final_diagnosis_correct']==1
    assert len(memory.defender_repair_lessons)==2
    assert [x['successful'] for x in memory.defender_repair_lessons]==[False,True]
    assert memory._build_bundle_dict(role='attacker')['defender_repair_lessons']==[]
    assert all('DEFENDER VERIFIED REPAIR' not in s for s in memory.retrieve_attacker_memories(problem()))
    assert all('PRIVATE_ATTACK_STRATEGY' not in s for s in memory.retrieve_defender_memories(problem(),BAD))
    assert all('PRIVATE_ATTACK_STRATEGY' not in str(p) for p in client.prompts)
    memory.close()


def test_repair_interruption_and_completed_resume(tmp_path):
    orch,memory,_=orchestrator(tmp_path,Model([response(BAD),RuntimeError('interrupted')]))
    with pytest.raises(RuntimeError,match='interrupted'):orch.run_self_play(1,0,False)
    doc=json.loads((tmp_path/'cp.json').read_text())
    assert doc['state']['turn_id']==0 and len(doc['incomplete_turn']['repair_proposals'])==2
    memory.close()
    resumed,memory,_=orchestrator(tmp_path,Model([response(GOOD)]),True)
    assert resumed.run_self_play(1,0,False)['defender_wins']==1
    assert len(resumed.checkpoint.document['interrupted_attempts'])==1
    assert len(memory.defender_repair_lessons)==1
    memory.close()
    completed,memory,ref=orchestrator(tmp_path,Model([]),True)
    assert completed.run_self_play(1,0,False)['defender_wins']==1 and not ref.calls
    memory.close()


def test_static_screens_and_conditional_ranking():
    problems=load_quixbugs_suite()[:3]
    audits=[];pool=derive_candidates(problems[0],audits)
    assert any(x['quality_reason']=='identity_bitwise_update_non_progress' and not x['eligible'] for x in audits)
    assert any(x['quality_reason']=='neutral_zero_update' and not x['eligible'] for x in audits)
    audit=[];pool=derive_candidates(problems[2],audit)
    assert pool[0].mutation_id=='AST_MUT_002_CMP'
    assert any(x['quality_reason']=='indexed_loop_exhausted_boundary_risk' and not x['eligible'] for x in audit)
    assert any(x['quality_reason']=='loop_update_dropped_progress_offset' and not x['eligible'] for x in audit)
