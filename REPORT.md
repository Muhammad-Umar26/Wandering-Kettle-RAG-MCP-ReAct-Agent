# The Wandering Kettle Knowledge Assistant: RAG, MCP and a ReAct Agent

Environment: Windows 11, native Python (no Docker), ChromaDB (persistent), `intfloat/multilingual-e5-small` embeddings, Ollama `qwen3:8b`, MCP Python SDK over stdio. Run instructions: `SETUP.md`. Raw outputs: `traces/`, `experiments/part_a_results.txt`.

## 1. Architecture

```
data/documents/*.txt ──► indexer ──► ChromaDB  (collections: documents = 1 per file, chunks = 1 per topic block)
                       (e5 embeddings)      ▲
                                            │ query
                        MCP server (server.main): tools search / list_documents / get_document
                                            ▲  JSON-RPC 2.0 over stdio  (initialize, tools/list, tools/call)
                        MCP client (ClientSession)  ◄──── application code ────► Ollama LLM (qwen3:8b)
                                                     step 4: one-shot RAG     step 5: ReAct loop
```
The LLM never touches the database or the tools. It only returns text or a tool-call request. The application executes calls through the MCP client.

## 2. Part A: RAG pipeline

**Pipeline (`steps/01_chromadb.py`, `src/server/indexer.py`).** *Load*: every `.txt` file is read (`load_text_files`). *Embed*: each text gets the E5 `passage: ` prefix and is turned into a 384-dimensional vector by the embedding function. *Store*: `collection.add(ids, documents, metadatas)` in a `chromadb.PersistentClient`. *Search*: the query gets a `query: ` prefix, is embedded, and `collection.query(n_results=k)` returns the k nearest documents with cosine distance (smaller is closer; I verified ChromaDB's number against a manual numpy computation, 0.194215 for both).

**Concepts.** The *embedding model* maps text to vectors so that similar meaning gives nearby vectors. The *vector database* stores the vectors and finds nearest neighbours quickly. *Similarity search* ranks stored items by distance to the query vector. *Top-K* is how many results are returned: small K risks missing the answer, large K adds noise and long context. **Semantic vs keyword:** for "I want something warm because it is freezing", keyword matching on "warm"/"freezing" finds **nothing** in any document, but semantic search returns `menu_drinks.txt` (distance 0.194).

**Relevance test (8 questions, whole-file collection, top-3).** Top-1 file was correct for 7/8:

| Question | Top-1 (distance) | Relevant? |
|---|---|---|
| Can I bring my dog? | menu_drinks.txt (0.213) | **No**: `faq.txt` was only rank 2 |
| What time do you close on Friday? | hours_access.txt (0.199) | Yes |
| Do you have oat milk? | allergens.txt (0.194) | Yes |
| Anything vegan to eat? | allergens.txt (0.180) | Yes |
| How much is a ham sandwich? | menu_food.txt (0.183) | Yes |
| Where can I park my car? | hours_access.txt (0.202) | Yes |
| Wifi password situation? | faq.txt (0.217) | Yes |
| Something warm, it is freezing | menu_drinks.txt (0.194) | Yes |

**Improvement: chunking + metadata** (`src/server/chunking.py`). Each file is split at blank lines into 56 topic chunks, each stored with `{source, section}` metadata. Same 8 questions:

| Metric | Whole files | Chunks + metadata |
|---|---|---|
| Right file at rank 1 | 7/8 | **8/8** |
| Answer text at rank 1 | 7/8 | 7/8 (the miss is my strict keyword check; the chunk returned was still on-topic) |
| Avg. characters returned in top-1 | 1428 | **188** |
| Dog question | wrong file first | `faq.txt / ANIMALS` first (0.181) |

Chunking made results more precise and about 7x shorter, which matters later: the agent's context stays small. Effect of K on chunks: k=1 finds the answer for 7/8 questions, k=3 and k=5 for 8/8. The search tool now uses the chunk collection.

## 3. Part B: MCP

**Raw JSON-RPC (`steps/02_mcp_raw.py`).** Transport is stdio: the server runs as a child process and each message is one line of JSON. Handshake: (1) client sends `initialize` (id 1) with `protocolVersion "2025-06-18"`, `capabilities`, `clientInfo`; (2) server replies with its own `capabilities`, agreed version and `serverInfo.name = "rag-search-server"`; (3) client sends the notification `notifications/initialized`, which has **no id** and gets no reply. **`tools/list`** lets the client discover the tools and their `inputSchema` (JSON Schema), which is what gets handed to an LLM. **`tools/call`** invokes one tool by name with an `arguments` object and returns a `content` array (+ `isError`).

**SDK version (`steps/03_mcp_sdk.py`).** *Server*: `server.main` (`MCPServer("rag-search-server")`). *Client*: `ClientSession` over `stdio_client`. *Tools*: `search(query, top_k)`, `list_documents()`, `get_document(name)`. The step now calls all three.

**One call traced (sanitized, long text cut):**
```
client → server  {"jsonrpc":"2.0","id":3,"method":"tools/call",
                  "params":{"name":"search","arguments":{"query":"can I bring a dog","top_k":1}}}
server runs: embed query → ChromaDB nearest chunk → format text
server → client  {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text",
                  "text":"[1] source: faq.txt, section: ANIMALS (distance: 0.17)\npassage: Animals. Dogs are welcome on the small terrace ... "}],"isError":false}}
```
**MCP vs the tool.** MCP standardizes *how a client discovers and invokes a tool*: message format, handshake, schemas, transport, result shape. It does not search anything. The searching (embedding the query, querying ChromaDB) is ordinary Python inside the `search` function. Replace ChromaDB with another store and the MCP messages stay identical; call `search()` directly and no MCP is needed.

## 4. Part C: LLM + RAG (`steps/04_rag.py`)

**Sequence** (logged as `[1]..[4]` in the output): user question → [2] LLM receives question + tool definitions and replies with a tool request (e.g. `search({'query': 'opening hours', 'top_k': 5})`) → [3] the *script* sends `tools/call` over MCP → retrieved passages come back → [4] second LLM call with the passages as context → answer. Tested on menu, hours, allergens, access, FAQ topics (e.g. "What time do you open on Saturday?" → "9:00", citing `hours_access.txt`).

**Missing information.** Question: *"Do you serve alcohol, and do you take table reservations for 20 people?"*
- **Guard OFF (plain prompt): fabricated.** "The café does not serve alcohol, as it is not mentioned... they cannot accommodate a reservation for 20 people." It treated absence of text as a "no", and the second claim contradicts the FAQ (groups of 5+ message the day before).
- **Guard ON** (system instruction "use ONLY the reference material; if absent reply exactly *I don't have that information in the cafe documents*"): returns that refusal. "Do you sell gift cards?" also gives the refusal. A downside I observed: for the mixed question it refused both parts, losing the answerable reservation part.
- I also tried an application-level **distance threshold** (`RAG_MAX_DISTANCE`): it does not separate cases well here, since missing-topic queries scored 0.18-0.19, overlapping real hits (0.16-0.20). Prompt grounding worked; a threshold would need calibration or a reranker.
- Off-topic ("capital of France"): the model declined without calling a tool.

## 5. Part D: ReAct agent (`steps/05_react_agent.py`)

Plain Python loop, no framework. Each iteration: **REASON** (`ollama.chat` with history + MCP tool schemas) → **ACT** (`safe_execute` → `session.call_tool`, run by the application, one action per iteration) → **OBSERVE** (result appended as a `role:"tool"` message) → repeat until the model answers or `MAX_STEPS=8`, then a safe stop message.

Safeguards: unknown tool name → error observation listing valid tools; arguments parsed and validated against the tool's `inputSchema` (bad type / missing field / malformed JSON → error observation with the schema); tool exceptions and `isError` caught; exact repeated calls blocked; an answer with zero evidence is sent back once; a **completeness check** forces the model, the first time it tries to finish, to match each part of the question to evidence. The system prompt requires a `CONFIRMED [source] / NOT FOUND / SUMMARY` layout and forbids generalising (dogs ≠ cats). Unit tests (`tests/test_react_agent.py`, 9 passing, fake LLM) cover multi-step flow, step limit, unknown tool, bad args, tool errors, duplicates and history growth.

**Trace of the challenge request** (`traces/1_challenge_run.txt`, 5 iterations):

| Step | LLM decision | Arguments | Observation (abridged) | Next decision |
|---|---|---|---|---|
| 1 | call `search` | `{"query":"outdoor seating","top_k":5}` | faq.txt chunks (Children, Power outlets, ...) | model had asked for 3 calls at once; only the 1st executed; re-decides |
| 2 | call `search` | `{"query":"food options","top_k":5}` | faq.txt Takeaway, menu_food.txt Sandwiches, ... | try to answer |
| 3 | tried final answer → completeness check | — | app asks: is every part covered? | model realises cats were never searched |
| 4 | call `search` | `{"query":"cats","top_k":5}` | faq.txt / ANIMALS: "Dogs are welcome on the small terrace... Assistance animals welcome anywhere" | answer |
| 5 | **final answer** | — | — | CONFIRMED: dogs on terrace, food items+prices, egg/nut notes. NOT FOUND: cat policy → "ask the café" |

The agent did **not** invent a cat policy. It distinguished what the documents confirm (dogs on the terrace) from what they do not say (cats).

**Other demos:** simple question (`2_simple_question.txt`): 1 search, then answer (9:00 to 22:00 Saturday). Error handling (`3_error_handling.txt`): injected `search_the_web` → unknown-tool error; `{"top_k":"many"}` → "'query' is a required property"; `'{"query": '` → not valid JSON; the agent then recovers with a correct search. Step limit (`4_step_limit.txt`, `--max-steps 1`) → safe stop message, no guessing.

**One-shot vs ReAct.** In Part C the flow is fixed: decide once, call one tool, answer; if the first query is poor, the answer is poor. In ReAct the model sees each observation and chooses again, so it can notice a gap (step 3 to 4: cats never searched) and issue a dependent follow-up. Reasoning/decision = the `ollama.chat` call (the `THOUGHT` printed from the model's thinking); action = `safe_execute` → MCP `tools/call`; observation = the `role:"tool"` message appended to the history.

**Limitation (observed).** Stopping and tool selection are unreliable with a small local model. Before the completeness check, runs often answered after 1-2 searches and wrongly declared the menu "not found"; the model also batches several calls at once, and answers can still be thin (in the trace above the allergy section only mentions eggs and nuts, because no allergy-specific query was issued). Results vary run to run. Fixes: a stronger model, a structured checklist of sub-questions extracted up front and ticked off by the application, summarising/truncating old observations as context grows, and lowering temperature.
