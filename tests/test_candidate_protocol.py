"""Bounded protocol unit tests. Scripted selections/results never execute Python artifacts."""
import json

import pytest

from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.agents.candidate_generation import derive_candidates, integrity
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.models import CodeProblem, UnitTestCase, SingleTestExecution, SuiteExecutionResult, DefenderOutput
from ares.orchestrator.checkpoint import TurnCheckpoint
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee


def problem():
    return CodeProblem(problem_id="LOCAL", title="local", mlcq_category="local", function_name="f",
        description="Return x+1 for nonnegative x, otherwise zero.",
        clean_code="def f(x):\n    if x >= 0:\n        return x + 1\n    return 0\n",
        test_cases=[UnitTestCase(test_id=f"T{i}", description="test", call_expr=f"f({i-2})", expected_output=max(0,i-1)) for i in range(1,6)])


class SelectLLM(LocalLLMClient):
    def __init__(self):
        super().__init__(mode="ollama", model_name="qwen2.5-coder:3b", temperature=0.1, seed=42)
        self.users = []

    def is_live_llm_available(self):
        return True

    def generate_json(self, system, user):
        self.users.append(user)
        catalog = json.JSONDecoder().raw_decode(user.split("AST edit catalog:\n")[1])[0]
        return {"candidate_id": catalog[0]["candidate_id"]}


class Results(DeterministicReferee):
    def __init__(self, broken):
        super().__init__()
        self.broken = iter(broken)
        self.calls = 0

    def execute_test_suite(self, code, tests):
        self.calls += 1
        count = next(self.broken)
        return SuiteExecutionResult(syntax_valid=True, total_tests=5, passed_count=5-count, failed_count=count,
            failed_test_ids=[t.test_id for t in tests[:count]], passed_test_ids=[t.test_id for t in tests[count:]],
            test_details=[SingleTestExecution(test_id=t.test_id,description=t.description,call_expr=t.call_expr,
                expected_output=t.expected_output,passed=i>=count,is_edge_case=False) for i,t in enumerate(tests)])


@pytest.mark.parametrize("counts,reasons", [([1],["accepted_1_or_2_of_5"]),
    ([2],["accepted_1_or_2_of_5"]),
    ([0,3,1],["ineffective_0_of_5","too_destructive_3_to_5_of_5","accepted_1_or_2_of_5"]),
    ([0,4,5],["ineffective_0_of_5","too_destructive_3_to_5_of_5","too_destructive_3_to_5_of_5"])])
def test_candidate_feedback_and_budget(counts,reasons,tmp_path):
    client=SelectLLM(); agent=AttackerAgent(llm_client=client,strict_llm=True)
    referee=Results(counts); memory=CogneeMemoryManager(store_dir=tmp_path,backend="local_graph")
    out,suite=agent.attack_candidates(problem(),memory,referee,[],budget=3)
    assert [a["reason"] for a in out.candidate_attempts] == reasons
    assert referee.calls == len(counts) == len(client.users)
    assert out.candidate_generation["accepted"] == reasons[-1].startswith("accepted")
    if len(counts)>1:
        assert reasons[0] in client.users[1]
    assert len({a["candidate_id"] for a in out.candidate_attempts})==len(counts)
    assert all(integrity(problem(),a["mutated_code"])[0] for a in out.candidate_attempts)
    memory.close()


def test_integrity_rejects_broad_rewrites_and_interface_changes():
    p=problem()
    assert not integrity(p,p.clean_code)[0]
    assert not integrity(p,"def f(x,y): return 1")[0]
    assert not integrity(p,"def f(x): return 123")[0]
    assert derive_candidates(p)


class Repair:
    blind_mode=False
    hide_test_results=True
    llm_client=LocalLLMClient(mode="adaptive_local")

    def __init__(self,p):
        self.clean=p.clean_code
        self.calls=0

    def defend(self,problem,mutated_code,memories,**kwargs):
        self.calls+=1
        assert problem.clean_code==mutated_code and not problem.candidate_mutations
        prompts=DefenderAgent(hide_test_results=True).build_prompts(problem,mutated_code,None,memories)
        assert "ATTACKER NEGATIVE" not in str(prompts)
        assert "AST edit catalog" not in str(prompts)
        return DefenderOutput(is_defective=True,predicted_defect_type="off_by_one_boundary",
            diagnosis="boundary",defense_strategy="restore boundary",repaired_code=self.clean)


def test_accepted_round_memory_namespaces_metrics_and_resume(tmp_path):
    p=problem(); mem=CogneeMemoryManager(store_dir=tmp_path/'m1',backend="local_graph")
    agent=AttackerAgent(llm_client=SelectLLM(),strict_llm=True); defender=Repair(p)
    ck=TurnCheckpoint(tmp_path/'checkpoint.json',{"protocol":"v1"})
    orch=ARESLangGraphOrchestrator(problems=[p],exam_problems=[],attacker=agent,defender=defender,
        referee=Results([0,4,1,0]),memory=mem,output_dir=tmp_path/'out',checkpoint=ck)
    summary=orch.run_self_play(1,0,False)
    stats=summary['adversarial_repair_metrics_v2']
    assert stats['attack_candidates_evaluated']==3 and stats['accepted_self_play_rounds']==1
    assert stats['successful_defender_repairs']==stats['diagnosis_correct_rounds']==1
    assert len(mem.attacker_candidate_lessons)==3
    assert any(x['accepted'] for x in mem.attacker_candidate_lessons)
    assert any('ATTACKER ACCEPTED' in t for t in mem.retrieve_attacker_memories(p))
    assert all('ATTACKER' not in t and 'Numeric boundary' not in t for t in mem.retrieve_defender_memories(p,p.clean_code))
    private_export=mem._build_bundle_dict(role='defender')
    assert private_export['attacker_candidate_lessons']==[]
    assert all('attacker_lesson' not in e and 'attack_strategy' not in e for e in private_export['episodes'])
    mem.close()
    restored=CogneeMemoryManager(store_dir=tmp_path/'m2',backend="local_graph")
    resumed=ARESLangGraphOrchestrator(problems=[p],exam_problems=[],attacker=agent,defender=defender,
        referee=Results([]),memory=restored,output_dir=tmp_path/'out',
        checkpoint=TurnCheckpoint(tmp_path/'checkpoint.json',{"protocol":"v1"},resume=True))
    again=resumed.run_self_play(1,0,False)
    assert defender.calls==1 and len(restored.attacker_candidate_lessons)==3
    assert again['adversarial_repair_metrics_v2']['attack_candidates_evaluated']==3
    restored.close()


def test_exhaustion_advances_task_without_defender(tmp_path):
    p=problem();mem=CogneeMemoryManager(store_dir=tmp_path/'m',backend="local_graph");defender=Repair(p)
    orch=ARESLangGraphOrchestrator(problems=[p,p.model_copy(update={"problem_id":"NEXT"})],exam_problems=[],
        attacker=AttackerAgent(llm_client=SelectLLM(),strict_llm=True),defender=defender,
        referee=Results([0,4,5,0,4,5]),memory=mem,output_dir=tmp_path/'out')
    result=orch.run_self_play(2,0,False)['adversarial_repair_metrics_v2']
    assert result['attacker_tasks_attempted']==result['attacker_tasks_exhausted']==2
    assert result['attack_candidates_evaluated']==6 and result['accepted_self_play_rounds']==0
    assert defender.calls==0 and len(mem.attacker_candidate_lessons)==6
    assert mem.retrieve_defender_memories(p,p.clean_code)==[]
    mem.close()


def test_interrupted_candidate_audit_is_preserved_on_retry(tmp_path):
    p=problem()
    class Interrupt(SelectLLM):
        def generate_json(self, system, user):
            if self.users:
                raise RuntimeError("request interrupted")
            return super().generate_json(system,user)
    memory=CogneeMemoryManager(store_dir=tmp_path/'m1',backend='local_graph')
    orch=ARESLangGraphOrchestrator(problems=[p],exam_problems=[],
        attacker=AttackerAgent(llm_client=Interrupt(),strict_llm=True),defender=Repair(p),referee=Results([0]),
        memory=memory,output_dir=tmp_path/'out',checkpoint=TurnCheckpoint(tmp_path/'cp.json',{}))
    with pytest.raises(RuntimeError,match='request interrupted'):
        orch.run_self_play(1,0,False)
    doc=json.loads((tmp_path/'cp.json').read_text())
    assert len(doc['completed_turns'])==0
    assert [a['status'] for a in doc['incomplete_turn']['candidates']]==['rejected','started']
    memory.close()

    memory=CogneeMemoryManager(store_dir=tmp_path/'m2',backend='local_graph')
    resumed=ARESLangGraphOrchestrator(problems=[p],exam_problems=[],
        attacker=AttackerAgent(llm_client=SelectLLM(),strict_llm=True),defender=Repair(p),referee=Results([1,0]),
        memory=memory,output_dir=tmp_path/'out',checkpoint=TurnCheckpoint(tmp_path/'cp.json',{},True))
    result=resumed.run_self_play(1,0,False)
    assert len(resumed.checkpoint.document['interrupted_attempts'])==1
    assert len(memory.attacker_candidate_lessons)==1
    assert result['adversarial_repair_metrics_v2']['attack_candidates_evaluated']==1
    memory.close()


def test_malformed_model_outputs_spend_budget_without_execution(tmp_path):
    class Empty(SelectLLM):
        def generate_json(self, system, user):
            self.users.append(user)
            return None
    llm=Empty(); ref=Results([]);memory=CogneeMemoryManager(store_dir=tmp_path,backend='local_graph')
    out,_=AttackerAgent(llm_client=llm,strict_llm=True).attack_candidates(problem(),memory,ref,[])
    assert len(out.candidate_attempts)==len(llm.users)==3
    assert not out.candidate_generation['accepted'] and out.llm_no_output
    assert ref.calls==0 and all(not x['docker_evaluated'] for x in out.candidate_attempts)
    memory.close()
