"""
Step 5 (Part D): an iterative ReAct agent, written out by hand.

    python steps/05_react_agent.py                      # the challenge request
    python steps/05_react_agent.py "What time do you open on Saturday?"
    python steps/05_react_agent.py --max-steps 1        # show the safe stop
    python steps/05_react_agent.py --inject-bad-calls   # show error handling

No agent framework is used. The loop is plain Python:

    REASON   ask_llm()             the LLM looks at the history and decides
    ACT      safe_execute()        THIS APPLICATION runs the chosen MCP tool
    OBSERVE  messages.append(tool) the result goes back into the history

and round again, until the LLM answers instead of asking for a tool, or
MAX_STEPS is reached.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import jsonschema

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
MAX_STEPS = 8

CHALLENGE = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should "
    "know about?"
)

SYSTEM_PROMPT = """You are the assistant for a cafe called The Wandering Kettle.
You can only know about the cafe through your tools. You have no other knowledge of it.

How to work:
1. Break the user's question into its separate parts.
2. Use the tools to find evidence for EACH part. One search per topic is better than one vague search. Do not repeat a call you already made.
3. Read each tool result. If a part is still unanswered or unclear, call another tool (a different query, or get_document for a full file).
4. Stop calling tools only when every part is either confirmed by a result or confirmed to be missing.

Rules for the final answer:
- Never invent policies, prices, menu items or opening hours. Use only what the tool results say.
- If the documents do not say something (for example they mention dogs but not cats), say so plainly. Do not guess.
- Only list something as CONFIRMED if a tool result states it. Do not generalise: "dogs are welcome" does NOT confirm anything about cats or other animals.
- The SUMMARY must agree with the two lists above it. For anything under NOT FOUND, say it is not confirmed and suggest asking the cafe. Never write "you can ..." for something that is not confirmed.
- Use exactly this layout:

CONFIRMED (from the documents):
- <fact> [source: <file name>]

NOT FOUND IN THE DOCUMENTS:
- <what the documents do not say>

SUMMARY: <one or two sentences for the customer>
"""

SAFE_STOP_MESSAGE = (
    "I could not finish within the step limit, so I am stopping rather than guessing. "
    "Please ask a narrower question or contact the cafe directly."
)


# =============================================================================
# ACT: the application executes the tool, never the LLM
# =============================================================================

def parse_arguments(raw) -> dict:
    """Arguments should be a dict. Some models send a JSON string instead."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"arguments are not valid JSON ({e})")
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"arguments must be a JSON object, got {type(raw).__name__}")


async def safe_execute(name, raw_args, tools: dict, call_tool, seen: set) -> tuple[str, bool]:
    """
    Validate and run one tool call. Never raises: every failure becomes a
    text observation, so the LLM can read the error and correct itself.

    Returns (observation_text, ok).
    """
    # 1. Unknown tool name
    if name not in tools:
        return f"ERROR: unknown tool '{name}'. Available tools: {sorted(tools)}", False

    # 2. Malformed arguments, checked against the tool's own inputSchema
    try:
        args = parse_arguments(raw_args)
        jsonschema.validate(args, tools[name]["schema"])
    except ValueError as e:
        return f"ERROR: bad arguments for '{name}': {e}. Expected schema: {json.dumps(tools[name]['schema'])}", False
    except jsonschema.ValidationError as e:
        return f"ERROR: bad arguments for '{name}': {e.message}. Expected schema: {json.dumps(tools[name]['schema'])}", False

    # 3. Exact repeat of an earlier call: do not run it again
    key = (name, json.dumps(args, sort_keys=True))
    if key in seen:
        return (f"NOTICE: you already called {name} with these exact arguments. "
                "The result is earlier in the conversation. Use a different query/tool, or give the final answer."), False
    seen.add(key)

    # 4. The tool itself fails
    try:
        text = await call_tool(name, args)
    except Exception as e:
        return f"ERROR: tool '{name}' failed: {type(e).__name__}: {e}", False
    return text, True


# =============================================================================
# The ReAct loop
# =============================================================================

async def run_agent(question, ask_llm, call_tool, tools: dict, max_steps=MAX_STEPS, verbose=True):
    """
    ask_llm(messages) -> {"thought": str, "content": str, "tool_calls": [(name, args), ...]}
    call_tool(name, args) -> str           (async; runs the MCP tool)
    Returns (final_answer, trace).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        # Restate the task so it is not lost as tool results pile up
        {"role": "user", "content": "Reminder: the question above has several parts. Search for evidence for each part "
                                    "separately, then answer ALL parts in the required layout."},
    ]
    trace, seen, nudged, reflected = [], set(), False, False

    for step in range(1, max_steps + 1):
        # ---- REASON: the LLM decides what to do next -----------------------
        decision = await asyncio.to_thread(ask_llm, messages)
        calls = decision["tool_calls"]

        if verbose:
            print(f"\n{'=' * 72}\nSTEP {step}\n{'=' * 72}")
            if decision["thought"]:
                print(f"THOUGHT : {decision['thought'].strip()[:600]}")

        # ---- FINAL ANSWER: the LLM chose not to call a tool ----------------
        if not calls:
            # Guard: an answer with zero evidence is a guess. Push back once.
            if not trace and not nudged:
                nudged = True
                messages.append({"role": "assistant", "content": decision["content"]})
                messages.append({"role": "user", "content": "You have not used any tool yet. Use the tools to find evidence before answering."})
                trace.append({"step": step, "action": "rejected_answer_without_evidence"})
                if verbose:
                    print("ACTION  : (tried to answer with no evidence -> sent back)")
                continue
            # Completeness gate (stopping criterion): the FIRST time the model tries to
            # finish, make it check every part of the question against its evidence.
            if not reflected:
                reflected = True
                messages.append({"role": "assistant", "content": decision["content"]})
                messages.append({"role": "user", "content": (
                    "Before you finish: list each part of my original question and the tool result that covers it. "
                    "If any part has NO supporting tool result yet, call a tool for it now instead of answering. "
                    "Only say something is 'not found' after you actually searched for it. "
                    "If every part is covered, give the final answer in the required layout.")})
                trace.append({"step": step, "action": "completeness_check_requested"})
                if verbose:
                    print("ACTION  : (tried to answer -> completeness check: are all parts covered?)")
                continue
            trace.append({"step": step, "action": "final_answer"})
            if verbose:
                print("ACTION  : FINAL ANSWER")
            return decision["content"].strip(), trace

        # ReAct = ONE action per iteration: act, observe, then decide again.
        # If the model batches several calls, run only the first; it will
        # re-decide the rest after seeing the observation.
        if len(calls) > 1 and verbose:
            print(f"NOTE    : model asked for {len(calls)} calls at once; executing only the first")
        calls = calls[:1]

        # Keep the assistant's decision in the history
        messages.append({
            "role": "assistant",
            "content": decision["content"],
            "tool_calls": [{"function": {"name": n, "arguments": a if isinstance(a, dict) else {}}} for n, a in calls],
        })

        # ---- ACT + OBSERVE: run each requested tool, feed results back -----
        for name, args in calls:
            observation, ok = await safe_execute(name, args, tools, call_tool, seen)
            if verbose:
                print(f"ACTION  : {name}({json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else repr(args)})")
                print(f"RESULT  : {'ok' if ok else 'PROBLEM'} | {observation[:300].replace(chr(10), ' ')}{'...' if len(observation) > 300 else ''}")
            messages.append({"role": "tool", "tool_name": name, "content": observation})
            trace.append({
                "step": step, "tool": name,
                "arguments": args if isinstance(args, dict) else repr(args),
                "ok": ok, "result_preview": observation[:400],
            })

    # Loop ended without a final answer
    trace.append({"step": max_steps, "action": "max_steps_reached"})
    if verbose:
        print(f"\nReached MAX_STEPS={max_steps} -> safe stop")
    return SAFE_STOP_MESSAGE, trace


# =============================================================================
# Real LLM (Ollama) and real tools (MCP over stdio)
# =============================================================================

def make_ollama_llm(tools_for_ollama, bad_calls_first=False):
    import ollama
    bad_calls = [("search_the_web", {"q": "cats"}),      # unknown tool name
                 ("search", {"top_k": "many"}),          # missing 'query', wrong type
                 ("search", '{"query": ')]               # malformed JSON string

    def ask_llm(messages):
        if bad_calls_first and bad_calls:
            # Debug mode: one broken call per iteration, to show each safeguard.
            return {"thought": "(injected) trying a broken call on purpose", "content": "",
                    "tool_calls": [bad_calls.pop(0)]}
        resp = ollama.chat(model=MODEL, messages=messages, tools=tools_for_ollama, think=True)
        m = resp.message
        calls = [(c.function.name, c.function.arguments) for c in (m.tool_calls or [])]
        return {"thought": m.thinking or "", "content": m.content or "", "tool_calls": calls}

    return ask_llm


async def main_async(question, max_steps, inject):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
    with open(os.devnull, "w") as devnull:
        async with stdio_client(server, errlog=devnull) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                mcp_tools = (await session.list_tools()).tools
                tools = {t.name: {"schema": t.input_schema, "description": t.description} for t in mcp_tools}
                ollama_tools = [{"type": "function", "function": {
                    "name": t.name, "description": t.description, "parameters": t.input_schema}} for t in mcp_tools]

                async def call_tool(name, args):
                    result = await session.call_tool(name, args)
                    text = "\n".join(c.text for c in result.content if hasattr(c, "text"))
                    if result.is_error:
                        raise RuntimeError(text)
                    return text

                print(f"Model: {MODEL} | tools: {sorted(tools)} | max steps: {max_steps}")
                print(f"QUESTION: {question}")
                ask_llm = make_ollama_llm(ollama_tools, bad_calls_first=inject)
                answer, trace = await run_agent(question, ask_llm, call_tool, tools, max_steps)

    print(f"\n{'=' * 72}\nFINAL ANSWER\n{'=' * 72}\n{answer}")

    out = Path(__file__).parent.parent / "traces"
    out.mkdir(exist_ok=True)
    path = out / f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"question": question, "model": MODEL, "trace": trace, "answer": answer},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n(trace saved to {path})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=CHALLENGE)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--inject-bad-calls", action="store_true")
    a = ap.parse_args()
    asyncio.run(main_async(a.question, a.max_steps, a.inject_bad_calls))
