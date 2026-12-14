"""Core RAG logic: chunking, embeddings, retrieval, generation, verification.

RAG in one sentence: instead of asking the LLM from memory, we first FIND the
policy passages most related to the question, then give ONLY those passages
to the LLM and ask it to answer from them.
"""
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import math
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

POLICY_DIR = ROOT / "docs" / "policies"  # ONLY policy files are indexed
CACHE_FILE = ROOT / ".cache" / "embeddings.json"

EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
TOP_K = 6                  # how many chunks we hand to the LLM
SCORE_THRESHOLD = 0.64     # best similarity below this -> refuse without calling the LLM
API_TIMEOUT_MS = 18_000    # keep requests well inside the 60-second contract limit

REFUSAL_TEXT = "The policy documents do not contain information about this."

_client = None


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=API_TIMEOUT_MS),
        )
    return _client


# --------------------------------------------------------------------------
# Step 1: chunking. One chunk = one "## N. Title" section of one policy file.
# We keep the filename (doc_id) and section number so citations are accurate.
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    doc_id: str      # filename without .md
    doc_title: str   # e.g. "Annual Leave Policy"
    section: str     # top-level section number, e.g. "5"
    heading: str     # e.g. "Carrying over leave"
    text: str        # section body

    def embed_text(self) -> str:
        # Prefixing titles gives the embedding useful context.
        return f"{self.doc_title} - {self.heading}\n{self.text}"


def load_chunks(policy_dir: Path = POLICY_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        title_m = re.search(r"^# (.+)$", raw, re.M)
        title = title_m.group(1).strip() if title_m else path.stem
        parts = re.split(r"^## (\d+)\.\s*(.+)$", raw, flags=re.M)
        # parts = [preamble, num, heading, body, num, heading, body, ...]
        for i in range(1, len(parts), 3):
            chunks.append(Chunk(path.stem, title, parts[i], parts[i + 1].strip(), parts[i + 2].strip()))
    return chunks


# --------------------------------------------------------------------------
# Step 2: embeddings = turn text into a list of numbers where similar
# meanings give similar numbers. Cached on disk to save free-tier quota.
# --------------------------------------------------------------------------
def _with_retry(fn, attempts=3):
    for n in range(attempts):
        try:
            return fn()
        except Exception as e:  # rate limit / temporary overload
            msg = str(e)
            retryable = any(c in msg for c in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if n == attempts - 1 or not retryable:
                raise
            time.sleep(2 * (n + 1))


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    vecs = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        res = _with_retry(lambda: client().models.embed_content(
            model=EMBED_MODEL, contents=batch,
            config=types.EmbedContentConfig(task_type=task_type)))
        vecs.extend(_unit(e.values) for e in res.embeddings)  # unit length -> dot product = cosine
    return vecs


class Index:
    """Simple in-memory vector store: a list of chunks + a list of unit vectors."""

    def __init__(self):
        self.chunks = load_chunks()
        cache = {}
        if CACHE_FILE.exists():
            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        keys = [hashlib.sha256((EMBED_MODEL + c.embed_text()).encode()).hexdigest() for c in self.chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            new = _embed([self.chunks[i].embed_text() for i in missing], "RETRIEVAL_DOCUMENT")
            for i, v in zip(missing, new):
                cache[keys[i]] = v
            CACHE_FILE.parent.mkdir(exist_ok=True)
            CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
        self.vectors = [cache[k] for k in keys]

    def search(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q = _embed([question], "RETRIEVAL_QUERY")[0]
        scores = [sum(a * b for a, b in zip(v, q)) for v in self.vectors]
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], scores[i]) for i in top]


# --------------------------------------------------------------------------
# Step 3: generation. The LLM must answer in JSON using only the context.
# --------------------------------------------------------------------------
PROMPT = """You are a company policy assistant for Kestrel Nova Ltd.
Answer the employee's question using ONLY the policy excerpts below.

Rules:
- If the excerpts do not contain the answer, set "answerable" to false, leave "citations" empty,
  and do NOT guess or use outside knowledge. Do not answer a related but different question.
- If the answer needs several excerpts (even from different documents), combine them and cite each one used.
- Do the arithmetic/comparisons the question needs and state the resulting numbers explicitly (e.g. work out a percentage of an amount, or compare an amount with a limit).
- Preserve conditions and qualifiers accurately (e.g. if a rule only applies under a specific condition or exception, state that condition rather than treating it as unconditional).
- Every fact in your answer must be backed by a citation. Cite only excerpts you actually rely on.
- Each citation "quote" must be copied EXACTLY, word for word, from the excerpt (a sentence or bullet is ideal).
- "doc_id" must be the excerpt's doc_id and "section" only its section number (e.g. "4"), nothing else.
- Keep the answer short and in plain language.

Excerpts:
{context}

Question: {question}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "section": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["doc_id", "section", "quote"],
            },
        },
    },
    "required": ["answerable", "answer", "citations"],
}


def _norm(s: str) -> str:
    """Ignore markdown symbols and extra spaces, as the grader does."""
    s = re.sub(r"[*#`_]", "", s)
    s = re.sub(r"(?m)^\s*-\s+", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def ask_llm(question: str, retrieved: list[tuple[Chunk, float]]) -> dict:
    context = "\n\n".join(
        f"--- EXCERPT ---\ndoc_id: {c.doc_id}\nsection: {c.section}\ntitle: {c.heading}\ntext:\n{c.text}" for c, _ in retrieved)
    res = _with_retry(lambda: client().models.generate_content(
        model=LLM_MODEL,
        contents=PROMPT.format(context=context, question=question),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=SCHEMA, temperature=0)))
    return json.loads(res.text)


def verify_citations(citations: list[dict], retrieved: list[tuple[Chunk, float]]) -> list[dict]:
    """Keep only citations whose doc+section were actually retrieved AND whose
    quote appears word-for-word in that chunk. Never trust the LLM blindly."""
    by_key = {(c.doc_id, c.section): c for c, _ in retrieved}
    good, seen = [], set()
    for cit in citations:
        sec = re.match(r"\s*(\d+)", str(cit.get("section", "")))  # tolerate "1 | Annual budget"
        chunk = by_key.get((str(cit.get("doc_id", "")).strip().removesuffix(".md"), sec.group(1) if sec else ""))
        quote = cit.get("quote", "")
        if chunk and quote.strip() and _norm(quote) in _norm(chunk.text):
            key = (chunk.doc_id, chunk.section, _norm(quote))
            if key not in seen:
                seen.add(key)
                good.append({"doc_id": chunk.doc_id, "section": chunk.section, "quote": quote.strip()})
    return good


def answer_question(index: Index, question: str) -> dict:
    retrieved = index.search(question)
    refusal = {"question": question, "answered": False, "answer": REFUSAL_TEXT, "citations": []}
    # Guard 1: nothing even remotely related -> refuse before spending an LLM call
    if retrieved[0][1] < SCORE_THRESHOLD:
        return refusal
    out = ask_llm(question, retrieved)
    if not out.get("answerable"):
        return refusal
    # Guard 2: check the LLM's citations against what we really retrieved
    citations = verify_citations(out.get("citations", []), retrieved)
    if not citations:
        return refusal  # an answer with no verifiable source is not trusted
    return {"question": question, "answered": True, "answer": out["answer"].strip(), "citations": citations}
