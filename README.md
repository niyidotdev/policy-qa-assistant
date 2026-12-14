# Company Policy Q&A Assistant (RAG with citations)

Answers employee questions about the fictional Kestrel Nova Ltd using **only** the
policy files in `docs/policies/`. Every answer cites the document, section and an exact
quote. If the policies don't contain the answer, it says so instead of guessing.

## Setup and run

Requires Python 3.10+ and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in .env (GEMINI_API_KEY=...)
python -m app.main              # listens on PORT env var (default 8000)
```

You can also run with a custom port directly, e.g. `PORT=8080 python -m app.main`
(or `uvicorn app.main:app --port "${PORT:-8000}"`).

Try it:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How much paternity leave do I get?"}'
```

Run the evaluation (service must be running) – writes `results.csv`:

```bash
python evaluate.py
```

The first start embeds the policy chunks (one API call) and caches them in `.cache/`.
API keys are read from the environment / `.env` only; `.env` is git-ignored.

## How it works

1. **Chunking** (`app/rag.py`): each policy is split at its `## N. Title` headings, so one
   chunk = one numbered section (48 chunks in total). Each chunk keeps `doc_id`
   (filename without `.md`), section number and heading as metadata. *Why:* the API contract
   requires citing the top-level section number, and sections are short, self-contained
   topics, so there is no need for overlapping windows. Only `docs/policies/` is indexed.
2. **Embeddings**: `gemini-embedding-001` (documents and queries use the matching task types).
   The document title and section heading are prepended to the text that is embedded, which
   helps short sections such as "Entitlement" to be found.
3. **Vector store**: a plain Python list of unit-length vectors held in memory; retrieval is
   cosine similarity (a dot product). No database, no numpy.
4. **Retrieval**: top **6** chunks. *Why:* some questions need two policies (e.g. hotel limit
   in travel + approvals in expenses); 6 of 48 chunks is enough to catch both while keeping
   the prompt small.
5. **Refusal, two layers**
   - *Similarity threshold* (0.64): if the best chunk scores below it, we refuse without calling
     the LLM. On the 15 test questions, answerable ones had a best score of 0.74–0.79 while
     clearly off-topic questions (pension %, stock options) scored 0.60–0.61. Setting the cutoff
     at 0.64 leaves headroom for shorter or indirectly phrased in-scope questions (e.g.
     *"Can I install Spotify on my laptop?"* scores ~0.65) while still blocking clearly unrelated
     queries before spending an LLM call.
   - *LLM judgement*: any borderline out-of-scope question that crosses the threshold (such as
     *"Can I bring my dog to the office?"* at ~0.66) is still caught by the prompt, which instructs
     the model to return `answerable: false` when the excerpts do not contain the answer.
6. **Generation**: `gemini-3.5-flash-lite` (temperature 0) returns JSON
   `{answerable, answer, citations:[{doc_id, section, quote}]}`.
7. **Verification in code**: a citation is kept only if its `doc_id`+section was among the
   retrieved chunks **and** its quote appears word for word in that chunk (ignoring Markdown
   symbols, case and extra spaces). If no valid citation remains, the answer is turned into a
   refusal, so unsourced answers are never returned.
8. **API**: `GET /health`, `POST /ask` as in `API_CONTRACT.md`; bad input returns 422 and
   `{"error": ...}`, provider failures return 500 (never a fake refusal).

## Models used

| Purpose | Model |
|---|---|
| Embeddings | `gemini-embedding-001` |
| Answer generation | `gemini-3.5-flash-lite` (override with env var `LLM_MODEL`) |

(`gemini-2.5-flash` was my first choice but it is no longer available to new API keys.)

## Evaluation

`evaluate.py` calls the running service for the 15 questions in `test_questions.csv`.
`expected_answers.json` (written by hand from the policy files) says which questions are
answerable and which key facts and documents a correct answer needs; the script uses it to
assign the `outcome` column. I also read every answer in `results.csv` myself.

### Summary counts


Latest run (`results.csv`, 15 questions):

| Result | Count |
|---|---|
| Correct answers | **12 / 12** answerable questions |
| Correct refusals | **3 / 3** (pension %, dog in office, stock-option vesting) |
| Failures | **0** |

Please read these numbers with care:

- **Results vary between runs.** The LLM is not perfectly repeatable even at temperature 0.
  Earlier runs during development showed real failures, which I fixed:
  1. Run 1 gave 6/12 correct: the model wrote the citation section as `"1 | Annual budget"`
     instead of `"1"`, so my verifier discarded valid answers and turned them into wrong refusals.
     Fix: a clearer excerpt format and a verifier that reads the leading section number.
  2. A later run answered Q12 with "repay 50% of the cost" without stating NGN 150,000
     (graded `partially_correct`). I made the prompt ask for explicit calculated numbers
     (using a generic example, not the test numbers); the following run was fully correct.
- The prompt, threshold (0.64) and `expected_answers.json` were tuned/written while looking
  at these same 15 questions (plus a small set of synthetic unseen checks), so 15/15 is likely
  optimistic for unseen questions.
- Q10 (gift of NGN 25,000) is answered as "declare it to Compliance within 5 working days;
  they decide whether you may keep it", which is what the policy says; it is not a plain yes/no.

## Known limitations

See [WRITEUP.md](WRITEUP.md) for a fuller 1–2 page write-up covering observed failures during development, known limitations, and planned improvements.

- The similarity threshold is a single number chosen empirically from a small set of questions. A
  vague in-scope question could still fall below it, and an out-of-scope question sharing policy
  vocabulary can pass it (relying on the LLM check and citation verification as the second line of
  defence).
- Citation verification proves the quote exists in the cited section, not that it fully supports
  the claim. A multi-fact answer may be only partially backed by its quotes.
- If the model returns "answerable" but every quote fails verification, we refuse; this is safe
  but could turn a good answer into a wrong refusal.
- Only English text policies in Markdown with `## N. Title` headings are supported.
- Free-tier rate limits apply; the code retries on 429/5xx a few times.
