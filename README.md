# The Wandering Kettle: knowledge assistant (RAG, MCP and a ReAct agent)

A question-answering assistant for a fictional cafe, "The Wandering Kettle". It answers questions about the cafe's
menu, prices, allergens, opening hours, accessibility, FAQ and staff policies from seven text files in
`data/documents/`. The work covers four parts:

- **A. RAG pipeline:** documents are embedded (multilingual-e5-small) and stored in ChromaDB, then searched by meaning.
- **B. MCP:** the search is exposed as an MCP server with three tools (`search`, `list_documents`, `get_document`),
  first studied as raw JSON-RPC over stdio and then with the official Python SDK.
- **C. LLM + RAG:** a local LLM (qwen3:8b via Ollama) asks for the tool, the script calls it over MCP, and the model
  answers from the retrieved text, with a safeguard for questions the documents cannot answer.
- **D. ReAct agent:** a hand-written loop (no agent framework) in which the model repeatedly chooses a tool, the
  application runs it, and the result goes back to the model until it can answer.

It runs natively on Windows (or any OS with Python 3.11+). **Docker is not used.**

## Quick start

Full instructions are in **[SETUP.md](SETUP.md)**. In short:

```powershell
python -m pip install uv
python -m uv sync                      # creates .venv
ollama pull qwen3:8b                   # Ollama must be installed and running
.\.venv\Scripts\Activate.ps1
python -m server.indexer               # builds the vector index (first run downloads ~470 MB model)
python steps/05_react_agent.py         # runs the challenge request through the ReAct agent
```

## Where things are

| Part | File | What it does |
|------|------|--------------|
| A | `steps/01_chromadb.py` | Vector database example (starter step, run as is) |
| A | `experiments/part_a_eval.py` | 8 test questions, and whole-file vs chunked comparison (my addition) |
| A | `src/server/chunking.py`, `src/server/indexer.py` | Chunking + metadata, and the `chunks` collection (my addition) |
| B | `steps/02_mcp_raw.py` | Raw JSON-RPC over stdio (modified to run without `uv`, and to call a second tool) |
| B | `steps/03_mcp_sdk.py` | MCP SDK client (modified: calls all three tools) |
| B | `src/server/main.py` | MCP server; `search` now queries the chunk collection and reports the section |
| C | `steps/04_rag.py` | LLM + RAG (modified: question from the command line, grounded prompt, `--no-guard` switch, optional distance gate) |
| D | `steps/05_react_agent.py` | The ReAct agent (written from scratch) |
| D | `tests/test_react_agent.py` | 9 unit tests for the agent loop; they use a fake LLM, so Ollama is not needed |
| - | `traces/` | Saved terminal output from my runs (agent traces, raw JSON-RPC, SDK run) |
| - | `SETUP.md` | Setup and run commands for each part |

`tests/conftest.py` was changed so the test run also rebuilds the `chunks` collection.

## Findings, briefly

- **Retrieval:** with one document per file, the right file ranked first for 7 of 8 questions. With chunks + metadata
  it was 8 of 8, and the top result shrank from about 1,430 to about 190 characters.
- **Missing information:** with a plain prompt the model invented answers (for example, treating "alcohol is not
  mentioned" as "no alcohol"). A grounding instruction fixed that. A distance threshold did not separate missing
  topics from real hits, so it is off by default.
- **Agent:** it separates confirmed facts from missing ones and does not invent a cat policy, but tool selection and
  stopping depend on the small local model and vary from run to run. This is the limitation described in the report.

## Credit

Started from the walkthrough [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
(steps 1 to 4, the cafe documents, the MCP server and the setup). The chunking, the evaluation, the safeguards in
step 4, the ReAct agent, the extra tests and the Windows changes are my own work for this assignment.
