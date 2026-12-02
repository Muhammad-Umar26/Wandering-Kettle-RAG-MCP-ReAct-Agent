"""
Unit tests for the ReAct loop. A scripted fake LLM stands in for Ollama and a
fake function stands in for MCP, so these run without Ollama or ChromaDB.
"""
import asyncio
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("agent", Path(__file__).parent.parent / "steps" / "05_react_agent.py")
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

TOOLS = {
    "search": {"schema": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                          "required": ["query"]}, "description": ""},
}


def scripted(*decisions):
    """A fake LLM that returns the given decisions in order, then repeats the last."""
    it = iter(decisions)
    last = {}

    def ask(messages):
        nonlocal last
        last = next(it, last)
        return {"thought": "t", "content": last.get("content", ""), "tool_calls": last.get("calls", [])}
    return ask


async def fake_tool(name, args):
    return f"result for {args}"


def run(llm, max_steps=5, tool=fake_tool):
    return asyncio.run(agent.run_agent("q", llm, tool, TOOLS, max_steps, verbose=False))


def test_multiple_tool_calls_then_final_answer():
    llm = scripted({"calls": [("search", {"query": "a"})]}, {"calls": [("search", {"query": "b"})]}, {"content": "done"})
    answer, trace = run(llm)
    assert answer == "done"
    assert [t.get("tool") for t in trace[:2]] == ["search", "search"]
    assert trace[-1]["action"] == "final_answer"


def test_max_steps_returns_safe_stop():
    llm = scripted(*[{"calls": [("search", {"query": str(i)})]} for i in range(20)])
    answer, trace = run(llm, max_steps=3)
    assert answer == agent.SAFE_STOP_MESSAGE
    assert trace[-1]["action"] == "max_steps_reached"


def test_unknown_tool_becomes_error_observation():
    text, ok = asyncio.run(agent.safe_execute("nope", {}, TOOLS, fake_tool, set()))
    assert not ok and "unknown tool" in text and "search" in text


def test_malformed_arguments():
    for bad in ('{"query": ', {"top_k": 3}, {"query": 5}, 42):
        text, ok = asyncio.run(agent.safe_execute("search", bad, TOOLS, fake_tool, set()))
        assert not ok and text.startswith("ERROR"), bad


def test_json_string_arguments_are_accepted():
    text, ok = asyncio.run(agent.safe_execute("search", '{"query": "x"}', TOOLS, fake_tool, set()))
    assert ok


def test_tool_exception_is_caught():
    async def boom(name, args):
        raise RuntimeError("db down")
    text, ok = asyncio.run(agent.safe_execute("search", {"query": "x"}, TOOLS, boom, set()))
    assert not ok and "db down" in text


def test_duplicate_call_is_blocked():
    seen = set()
    asyncio.run(agent.safe_execute("search", {"query": "x"}, TOOLS, fake_tool, seen))
    text, ok = asyncio.run(agent.safe_execute("search", {"query": "x"}, TOOLS, fake_tool, seen))
    assert not ok and "already called" in text


def test_answer_without_evidence_is_sent_back_once():
    llm = scripted({"content": "guess"}, {"calls": [("search", {"query": "a"})]}, {"content": "grounded"})
    answer, trace = run(llm)
    assert answer == "grounded"
    assert trace[0]["action"] == "rejected_answer_without_evidence"


def test_history_is_passed_to_llm_each_step():
    seen_lengths = []

    def llm(messages):
        seen_lengths.append(len(messages))
        return {"thought": "", "content": "", "tool_calls": [("search", {"query": str(len(messages))})]} \
            if len(seen_lengths) < 3 else {"thought": "", "content": "ok", "tool_calls": []}
    run(llm)
    assert seen_lengths == sorted(seen_lengths) and seen_lengths[-1] > seen_lengths[0]
