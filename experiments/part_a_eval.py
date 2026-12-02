"""
Part A: relevance test (>=5 questions) + improvement (chunking + metadata).

    python experiments/part_a_eval.py

Baseline : one document per file            (the starter's design)
Improved : one chunk per topic block, each carrying metadata
           {source, section}                 (built in memory here)

For every question we know which file SHOULD answer it and which keyword the
correct passage must contain, so relevance can be checked automatically.
"""
import os
import re
import time
import sys
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DOCS = Path(__file__).parent.parent / "data" / "documents"
EF = SentenceTransformerEmbeddingFunction(model_name="intfloat/multilingual-e5-small")

# (question, expected source file, keyword the right passage must contain)
QUESTIONS = [
    ("Can I bring my dog to the cafe?",              "faq.txt",           "terrace"),
    ("What time do you close on Friday?",            "hours_access.txt",  "22:00"),
    ("Do you have oat milk?",                        "allergens.txt",     "oat milk"),
    ("Is there anything vegan to eat?",              "allergens.txt",     "plant based"),
    ("How much is a ham sandwich?",                  "menu_food.txt",     "5.80"),
    ("Where can I park my car?",                     "hours_access.txt",  "coin lot"),
    ("What is the wifi password situation?",         "faq.txt",           "kettle-guest"),
    ("I want something warm because it is freezing", "menu_drinks.txt",   "hot"),
]


def build_whole():
    c = chromadb.Client().create_collection("whole", embedding_function=EF)
    files = sorted(DOCS.glob("*.txt"))
    c.add(ids=[f.name for f in files],
          documents=["passage: " + f.read_text(encoding="utf-8") for f in files],
          metadatas=[{"source": f.name, "section": "(whole file)"} for f in files])
    return c


def chunk_file(path: Path):
    """Split on blank lines. An ALL-CAPS heading line is glued to the block after it."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if b.strip()]
    chunks, heading = [], None
    for b in blocks[1:]:                       # blocks[0] is the file title
        if b.isupper() and "\n" not in b:      # a section heading
            heading = b
            continue
        chunks.append((heading or "intro", b))
        # a heading applies to the paragraphs that follow it until the next heading
    return chunks


def build_chunks():
    c = chromadb.Client().create_collection("chunks", embedding_function=EF)
    ids, docs, metas = [], [], []
    for f in sorted(DOCS.glob("*.txt")):
        for i, (section, text) in enumerate(chunk_file(f)):
            ids.append(f"{f.name}#{i}")
            docs.append(f"passage: {section.title()}. {text}")
            metas.append({"source": f.name, "section": section})
    c.add(ids=ids, documents=docs, metadatas=metas)
    return c


def query_with_retry(collection, question, k, tries=8):
    """An in-memory index can occasionally answer with an empty result right after
    the data was added. Retry briefly instead of crashing."""
    for attempt in range(tries):
        r = collection.query(query_texts=["query: " + question], n_results=k)
        if r["ids"] and r["ids"][0]:
            return r
        time.sleep(1)
    raise RuntimeError(f"no results for {question!r} after {tries} tries")


def run(collection, k):
    rows = []
    for q, src, kw in QUESTIONS:
        r = query_with_retry(collection, q, k)
        metas, docs, dists = r["metadatas"][0], r["documents"][0], r["distances"][0]
        src_rank = next((i + 1 for i, m in enumerate(metas) if m["source"] == src), None)
        kw_rank = next((i + 1 for i, d in enumerate(docs) if kw.lower() in d.lower()), None)
        rows.append(dict(q=q, top=f"{metas[0]['source']} / {metas[0]['section']}", dist=dists[0],
                         src_rank=src_rank, kw_rank=kw_rank, chars=len(docs[0]) - 9))
    return rows


def main():
    whole, chunks = build_whole(), build_chunks()
    print(f"Whole-file collection: {whole.count()} docs | chunk collection: {chunks.count()} chunks\n")

    for name, col in (("BASELINE (whole files)", whole), ("IMPROVED (chunks + metadata)", chunks)):
        print("=" * 100, f"\n{name}  (top_k=3)\n" + "=" * 100)
        rows = run(col, 3)
        for r in rows:
            ok = "YES" if r["src_rank"] == 1 else ("rank %s" % r["src_rank"] if r["src_rank"] else "NO")
            kw = "yes" if r["kw_rank"] == 1 else ("rank %s" % r["kw_rank"] if r["kw_rank"] else "no")
            print(f"Q: {r['q']}\n   top-1: {r['top']}  dist={r['dist']:.3f}  chars={r['chars']}  "
                  f"right-file@1={ok}  answer-text@1={kw}")
        n = len(rows)
        print(f"\n  right file at rank 1 : {sum(r['src_rank'] == 1 for r in rows)}/{n}")
        print(f"  answer text at rank 1: {sum(r['kw_rank'] == 1 for r in rows)}/{n}")
        print(f"  answer text in top 3 : {sum(r['kw_rank'] is not None for r in rows)}/{n}")
        print(f"  avg characters in top-1 result: {sum(r['chars'] for r in rows) / n:.0f}\n")

    print("=" * 100, "\ntop_k effect on the chunk collection (answer text found within top k)\n" + "=" * 100)
    for k in (1, 3, 5):
        rows = run(chunks, k)
        print(f"  k={k}: {sum(r['kw_rank'] is not None for r in rows)}/{len(rows)} questions have the answer in the results")

    print("\n" + "=" * 100, "\nSemantic vs keyword\n" + "=" * 100)
    q = "I want something warm because it is freezing"
    words = [w for w in re.findall(r"[a-z]+", q.lower()) if len(w) > 3]
    hits = [f.name for f in DOCS.glob("*.txt") if any(w in f.read_text(encoding="utf-8").lower() for w in ("warm", "freezing"))]
    print(f"  keyword match on 'warm'/'freezing' finds: {hits or 'NOTHING'}")
    r = query_with_retry(whole, q, 1)
    print(f"  semantic search finds: {r['ids'][0][0]} (distance {r['distances'][0][0]:.3f})")


if __name__ == "__main__":
    main()
