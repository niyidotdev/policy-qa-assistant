# Company policy Q&A assistant: write-up

## Overview and evaluation summary

The service answers employee questions about Kestrel Nova Ltd from the 10 Markdown policy files in `docs/policies/`. Each file is split into numbered section chunks (48 chunks total), embedded with `gemini-embedding-001`, kept in an in-memory vector index, and answered by `gemini-3.5-flash-lite` with structured JSON output. Refusal happens in two stages: a cosine similarity cutoff (`0.64`) filters out unrelated queries before any LLM call, and the prompt asks the model to refuse if the retrieved excerpts do not cover the question. Before returning an answer, `verify_citations` checks every citation against both the retrieved chunks and the exact text of the source file.

In the latest evaluation run (`results.csv`) against the 15 questions in `test_questions.csv`, the service answered all 12 answerable questions correctly (including the two-document questions Q11 and Q12, with every quote verified word for word against `docs/policies/*.md`), refused all 3 unanswerable questions (pension contribution, bringing a dog to the office, and stock option vesting), and recorded 0 failures.

I tuned the prompt, threshold, and `expected_answers.json` while looking at those same 15 questions, so 15/15 is optimistic for unseen queries.

## Where the assistant failed

### Citation format mismatch causing false refusals (Run 1: 6/12 correct)

In the first full run, 5 of the 12 answerable questions (Q2, Q3, Q6, Q8, and Q11) came back as `wrong_refusal`, and Q12 was `partially_correct`, even though retrieval found the right chunks and the model drafted accurate answers.

Each excerpt header originally used the single-line format `[doc_id: 07_learning_and_development_policy | section: 1 | Annual budget]`. The model copied `"1 | Annual budget"` into `citations[].section` instead of `"1"`. Because `verify_citations` matched `(doc_id, section)` strictly, it dropped those citations and triggered the fail-safe that turns any answer with zero valid citations into a refusal. Putting one metadata field per line (`doc_id:`, `section:`, `title:`), telling the prompt to return only the section number, and parsing the leading digits defensively in `verify_citations` resolved all five false refusals.

### Missing arithmetic on a multi-step question (Q12)

Question 12 asks what an employee owes after resigning 8 months following a `NGN 300,000` certification. The policy requires repaying 50% when a course costs more than `NGN 200,000` and the employee leaves within 12 months. In one run, even with `temperature=0`, the model answered "you must repay 50% of the cost" without calculating `NGN 150,000`, which failed the check as `partially_correct`. Adding a general prompt instruction to work out arithmetic and state the resulting numbers explicitly fixed this in later runs.

### Dropped condition on a policy rule (Q7)

Question 7 asks: "I lost my work laptop. What should I do?" Section 2 of the IT policy says to report a lost or stolen device to IT Support within 24 hours, and to report theft to the police. In one run, the model answered "You must also report the theft to the police" unconditionally, treating a lost laptop as stolen. Adding a general instruction to preserve conditions and qualifiers fixed the wording; the latest run says "If the device was stolen, you must also report it to the police...".

### Threshold sensitivity and strictness on unseen questions

To see how the service behaved outside the 15 test questions, I tested more than 15 unseen in-scope and out-of-scope queries.

The initial similarity cutoff of `0.70` sat neatly between the 15 test questions (0.74 to 0.79 for answerable questions, 0.60 to 0.66 for unanswerable ones), but several valid unseen queries landed close to or below it. "What is the rule on core hours?" scored `0.715`, and "Can I install Spotify on my laptop?" scored `0.649`. Lowering the cutoff to `0.64` gave unseen in-scope questions more room while letting the LLM handle borderline out-of-scope questions that cross the threshold. Both "Can I bring my dog to the office?" (`0.657`) and "Does the company provide free parking at the Lagos office?" (`0.703`) passed `0.64` and were refused by the model.

Even after crossing `0.64` and retrieving the right section (`06_it_equipment_and_security_policy#5`, Software), the model still refused "Can I install Spotify on my laptop?" because "Spotify" does not appear in the text, instead of answering that only IT-approved software may be installed through the IT service portal. That behavior avoids guessing, though it can be too rigid when a user asks about a concrete instance of a general rule.

## Known limitations

A single cosine similarity cutoff is not well calibrated across different phrasings. A short or indirect in-scope question can still fall below `0.64`, while an out-of-scope question that reuses policy vocabulary like "Lagos office" or "salary" passes `0.64` and depends completely on the LLM check.

`verify_citations` confirms that every quote appears word for word in a retrieved chunk, which does not prove that every claim in `answer` logically follows from those quotes. An extra unsupported detail sitting next to a genuine quote would slip past the check.

Hosted models still show minor run-to-run variation even at `temperature=0`, as happened on Q7 and Q12.

If the model writes a factually correct answer but paraphrases every quote so none match verbatim, `verify_citations` discards them all and converts the response into `answered: false`.

The chunker assumes Markdown files with `## N. Title` headings and short, self-contained sections of around 1 KB each. It does not handle PDFs, tables, long cross-referenced policies, or large handbooks that would need sub-section splitting.

The evaluation script (`evaluate.py`) grades 15 questions using hand-written regexes, expected `doc_id`s, and verbatim quote checks. Regex checks can miss subtle errors such as Q7's dropped qualifier and do not replace manual review.

## What I would improve next

Combine dense embeddings with BM25 keyword search so exact terms like `Spendly`, `TOIL`, `NGN 50,000`, and `FIN-01` always surface near the top, then run a small cross-encoder reranker over the top ~15 candidates. Reranker scores are better calibrated than raw cosine similarity and would make the pre-LLM refusal cutoff much more dependable.

Split compound questions into sub-queries before retrieval. Pulling `TOP_K = 6` chunks out of 48 is enough to cover both documents in Q11 and Q12 right now, but on a larger corpus one half of a two-part question can crowd out the other.

Build a larger held-out test set of 50 to 100 questions covering paraphrases, concrete examples of general rules (like the Spotify question), partially answerable questions, and near-miss refusals. Running each question several times would measure variance, and adding claim-level checks against the cited quotes would catch unsupported inferences.

Add a quote recovery step before forcing a refusal. When a quote fails exact matching only because of minor punctuation or truncation, aligning it back to the matching sentence in the retrieved chunk (or retrying generation once) would avoid turning good answers into false refusals.

For production use, I would add structured request logging (latency, top retrieval scores, and which refusal stage fired), validate `GEMINI_API_KEY` at startup, add a `pytest` suite with mocked Gemini calls for CI, and move from the in-memory list to a persistent vector store like pgvector with incremental re-indexing once the policy library grows past a few hundred files.
