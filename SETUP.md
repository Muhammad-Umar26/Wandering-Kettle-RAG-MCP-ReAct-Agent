# Setup and run (Windows, no Docker)

The starter repo uses Docker only as a convenience. Everything here runs natively.

## 1. Prerequisites
- Python 3.11+ (3.13/3.14 tested) and Git
- [Ollama for Windows](https://ollama.com) running locally, with a model pulled:
  `ollama pull qwen3:8b`

## 2. Install
```powershell
python -m pip install uv
python -m uv sync            # creates .venv with chromadb, mcp, ollama, sentence-transformers, torch (CPU)
```

## 3. Environment (PowerShell)
```powershell
$env:PYTHONUTF8 = "1"                       # avoids Windows cp1252 errors over stdio
$env:OLLAMA_MODEL = "qwen3:8b"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
```
`uv` is not required on PATH: every script launches the MCP server with the
current interpreter (`sys.executable -m server.main`).

## 3b. Activate the virtual environment (once per terminal window)
```powershell
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
After this, plain `python` below means the project's Python (`.venv`).

## 4. Build the vector index (once; also rebuilt by `pytest`)
```powershell
python -m server.indexer
```
Creates two ChromaDB collections: `documents` (one per file, the starter's design)
and `chunks` (one per topic block with `source`/`section` metadata, my Part A improvement).
The first run downloads the ~470 MB embedding model `intfloat/multilingual-e5-small`.

## 5. Run each part
| Part | Command |
|------|---------|
| A: vector DB example (points 1-2) | `python steps/01_chromadb.py` |
| A: 8-question test + improvement comparison (3-5) | `python experiments/part_a_eval.py` |
| B: raw JSON-RPC (6-7) | `python steps/02_mcp_raw.py` |
| B: MCP SDK (8-11) | `python steps/03_mcp_sdk.py` |
| C: LLM + RAG (12-15) | `python steps/04_rag.py "Do you have oat milk?"` |
| C: same, safeguards OFF | `... steps/04_rag.py --no-guard "<question>"` |
| D: ReAct agent, challenge request | `python steps/05_react_agent.py` |
| D: other question / step limit / error injection | `... 05_react_agent.py "<q>"`, `--max-steps 1`, `--inject-bad-calls` |
| Agent unit tests (no Ollama needed) | `python -m pytest tests/test_react_agent.py -p no:cacheprovider` |

Saved outputs from my runs are in `traces/` and `experiments/part_a_results.txt`.

## Known environment notes
- Running the *whole* pytest suite takes ~4 minutes. `tests/test_integration.py` spawns the `uv`
  command (not on PATH here) and two `tests/test_indexer.py` tests hit Windows temp-file locks.
  These are starter tests failing for Windows reasons, not in the files I changed.
- `tests/conftest.py` wipes the shared ChromaDB before tests; I changed it to rebuild
  the `chunks` collection too.
