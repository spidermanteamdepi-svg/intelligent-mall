"""Exercise the local Gemini Interactions function-call orchestration without network calls."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mall_system.api import _gemini_reply

class FakeInteractions:
    def __init__(self): self.calls=[]
    def create(self,**kwargs):
        self.calls.append(kwargs)
        if len(self.calls)==1:
            step=SimpleNamespace(type="function_call",name="get_mall_overview",arguments={},id="call-1")
            return SimpleNamespace(id="interaction-1",steps=[step],output_text="")
        step=SimpleNamespace(type="model_output")
        return SimpleNamespace(id="interaction-2",steps=[step],output_text="No prediction runs are currently recorded.")

class AgentToolTests(unittest.TestCase):
    def test_runs_only_allowlisted_read_tool_then_returns_model_text(self):
        fake=SimpleNamespace(interactions=FakeInteractions())
        with patch.dict(os.environ,{"GEMINI_API_KEY":"local-test-key","GEMINI_MODEL":"gemini-3.8-flash"}), \
             patch("google.genai.Client",return_value=fake), \
             patch("mall_system.api._tool_call",return_value={"total_runs":0}) as tool:
            reply,interaction_id,sources=_gemini_reply("current status?",None)
        self.assertEqual(interaction_id,"interaction-2")
        self.assertIn("No prediction runs",reply)
        self.assertEqual(sources,[])
        tool.assert_called_once_with("get_mall_overview",{})
        self.assertEqual(len(fake.interactions.calls),2)
        self.assertEqual(fake.interactions.calls[1]["previous_interaction_id"],"interaction-1")
        self.assertEqual(fake.interactions.calls[1]["input"][0]["type"],"function_result")

    def test_can_call_rag_and_live_database_tools_in_one_turn(self):
        fake=SimpleNamespace(interactions=FakeInteractions())
        def tool_result(name,args):
            if name=="search_knowledge_base":
                return {"results":[{"text":"Parking V2 classifies a single space crop as Free or Busy."}],"sources":[{"file":"smart_parking_readme.md","section":"Model"}]}
            return {"runs":[{"model_key":"smart_parking","result":{"status":"Busy"}}]}
        fake.interactions=SimpleNamespace(calls=[])
        def create(**kwargs):
            fake.interactions.calls.append(kwargs)
            if len(fake.interactions.calls)==1:
                calls=[SimpleNamespace(type="function_call",name="search_knowledge_base",arguments={"query":"Smart Parking V2"},id="rag-1"),SimpleNamespace(type="function_call",name="get_prediction_history",arguments={"model_key":"smart_parking"},id="db-1")]
                return SimpleNamespace(id="interaction-1",steps=calls,output_text="")
            return SimpleNamespace(id="interaction-2",steps=[SimpleNamespace(type="model_output")],output_text="Parking V2 reports Free or Busy; latest saved result is Busy.")
        fake.interactions.create=create
        with patch.dict(os.environ,{"GEMINI_API_KEY":"local-test-key"}), \
             patch("google.genai.Client",return_value=fake), \
             patch("mall_system.api._tool_call",side_effect=tool_result) as tool:
            reply,interaction_id,sources=_gemini_reply("Explain the model and latest result",None)
        self.assertEqual(interaction_id,"interaction-2")
        self.assertIn("latest saved result",reply)
        self.assertEqual([call.args[0] for call in tool.call_args_list],["search_knowledge_base","get_prediction_history"])
        self.assertEqual(sources,[{"file":"smart_parking_readme.md","section":"Model"}])

if __name__=="__main__": unittest.main(verbosity=2)
