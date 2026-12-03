# sec-rag

## The story

### 1. A very big book.

![A huge annual report with one small fact hidden in it](docs/panel-1-book.svg)

Every year, big companies have to publish a long report about how they are
doing. For Apple it runs to hundreds of pages. It says what they sell, how much
money they made, how many people work there, and what could go wrong. Everything
is in there. But nobody wants to read all of it just to find one number.

### 2. Meet the librarian.

![A friendly librarian robot who only answers from one book](docs/panel-2-librarian.svg)

The librarian's job is to answer questions about the book, and only about the
book. Ask "how many people work at Apple?" and the librarian finds the right
page and tells you. Here is how.

### 3. First, the book gets cut into cards.

![The book is cut into 271 small index cards](docs/panel-3-cards.svg)

The librarian cuts the report into 271 small index cards, one short passage each.
Every card is labelled with the company, the year, and which part of the report
it came from. Nobody can search a whole book at once, but they can search a
stack of cards.

### 4. Two searchers look through the cards.

![Two searchers look through the cards: one for meaning, one for exact words](docs/panel-4-searchers.svg)

One searcher understands meaning. Ask about "what Apple makes" and they find
cards about iPhones and Macs, even though your words never appear. The other
searcher only matches exact words. Ask about "$34,550" and they find the card
with that exact number, which the first searcher might miss. Each has a blind
spot, so the librarian sends both and pools what they bring back.

### 5. A strict editor picks the best ten.

![An editor keeps only the best ten cards](docs/panel-5-editor.svg)

The pile from the two searchers is messy. An editor reads every card next to the
question and keeps only the ten most useful ones. This matters because the
writer in the next step only ever sees these ten.

### 6. The writer answers, and only from the cards.

![The writer answers only from the cards, or says it does not know](docs/panel-6-writer.svg)

The writer is Claude, an AI. It gets the ten cards and one firm rule: use
nothing that is not written on them. If the answer is not on the cards, the
writer must say "I don't have enough information" instead of guessing. A
librarian who admits they don't know is more useful than one who makes
something up.

### 7. Chapter summaries for big questions.

![Cards sorted into three topic piles, each with a summary card](docs/panel-7-summaries.svg)

Some questions are broad, like "what are the main risks?" The answer is spread
over many cards. So the librarian sorts the cards into piles by topic and writes
a short summary card for each pile. For this report there turned out to be three
topics. A card can sit in two piles if it covers two topics. The summaries go
back into the stack next to the originals.

### 8. A helper who can use a calculator.

![A helper looks up two numbers and divides them with a calculator](docs/panel-8-calculator.svg)

Some questions need more than one lookup. "What share of Apple's revenue went to
research?" needs two numbers and some division. So there is a second helper who
can ask the librarian several questions in a row and then punch the numbers into
a calculator. The calculator only does plain maths, so it can't be tricked into
doing anything else.

### 9. A front desk for other programs.

![Other programs ask questions through an MCP server front desk](docs/panel-9-desk.svg)

Other software can walk up to the librarian's desk and ask questions too. That
desk is called an MCP server, and it means an AI app can use the librarian
without knowing anything about how the cards work.

### 10. The librarian sits an exam.

![The librarian scores 20/20 and the calculator helper 5/5](docs/panel-10-exam.svg)

How do we know any of this works? There is a 20-question exam. Half the
questions are written the way real people type ("apple revenue"). Half are
formal. Two can't be answered from the book at all, like the CEO's exact salary,
and the librarian is supposed to say so. Another AI marks each answer by
meaning, not exact wording. The librarian scores 20 out of 20. The calculator
helper scores 5 out of 5 on questions that need several steps.

### 11. Each helper earned its seat.

![Score rising from 17 to 24 out of 24 as each stage was added](docs/panel-11-stages.svg)

The exam was run again every time something was added. On an earlier, slightly
bigger version of the exam, the meaning searcher alone got 17 of 24. Adding the
editor made it 20. Adding the exact-word searcher made it 23. Then a bug fix
made it 24. The bug: the exact-word searcher wrote the cards in one style
("Research") but listened to questions in another ("research"), so the two never
matched. Same words, no match. Once both used the same spelling rules, the
missing card jumped from 27th place to 1st.

That's the whole idea. Everything below is how it actually works.

<details>
<summary><strong>Peek at the grown-up version</strong> - what each part of the story is in the code</summary>

| In the story | In the code |
|---|---|
| The big book | Apple's fiscal 2025 10-K, pulled from SEC EDGAR with `edgartools` |
| Cutting into cards | `ingest.py`: split by section and paragraph, recursive character splitter for oversized blocks. 271 chunks with metadata |
| The meaning searcher | `all-MiniLM-L6-v2` embeddings in a persistent Chroma collection |
| The exact-word searcher | BM25 index over the same chunks (`embed.py`) |
| The editor | Cross-encoder `ms-marco-MiniLM-L-6-v2`, keeps `rerank_top_n` = 10 (`retrieve.py`) |
| The writer | Claude Haiku with a grounding system prompt (`generate.py`) |
| Chapter summaries | RAPTOR layer: PCA to 10 dims, Gaussian mixture, BIC picks cluster count, Haiku summarises (`raptor.py`) |
| The calculator helper | `SecRag.run_agent`: tool-use loop with `search_filings` and `calculator` (`core.py`) |
| The front desk | `server.py`, a `fastmcp` server exposing `search_filings` |
| The exam | `evaluate.py`: 20-question `eval_set`, Haiku as judge, plus a 5-question `agent_eval` |
| The bug write-up | `FINDINGS.md` |

</details>

## How it actually works

**Ingest.** `edgartools` pulls the latest Apple 10-K and parses it into sections
(Item 1, Item 1A, and so on). Each section is split on its own paragraph breaks
first, and only oversized blocks (dense tables, long paragraphs) fall through to
a recursive character splitter. Every chunk carries its company, form, period,
and source item as metadata.

**Index.** Chunks are embedded with `all-MiniLM-L6-v2` and written to a
persistent Chroma collection. A BM25 keyword index is built over the same pool in
memory. The two are kept deliberately separate, they have opposite strengths.

**Retrieve.** A query runs against both indexes. Vector search matches on
meaning; BM25 matches on exact tokens and catches the literal figures ("166,000",
"$34,550") that a dense embedding tends to smooth over. The two result sets are
merged and de-duplicated on chunk text.

**Rerank.** A cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores every merged
candidate against the query and keeps the top `rerank_top_n` (default 10). This
is the cutoff that decides what the model actually sees.

**Generate.** The surviving chunks are formatted into a labelled context block
and sent to Claude Haiku with a system prompt that forbids any fact not present
in the excerpts. If the answer isn't in the context, the model is told to reply
"I don't have enough information" rather than reach for outside knowledge.

**RAPTOR layer.** The leaf chunks are clustered and each cluster is summarised,
so a broad question can retrieve one topic-level passage instead of hoping the
right handful of leaves surface. The chunk embeddings are reduced to 10
dimensions with PCA, a Gaussian mixture model is fit for each cluster count from
2 to 14, and the count with the lowest BIC wins (3, on this filing). Membership
is soft: a chunk joins every cluster it scores at least 0.10 in, so a passage
that straddles two topics lands in both. Each bucket is summarised by Haiku, and
the summaries are embedded and added back into the same Chroma collection with
ids `summary_0..N` and `type: "summary"` metadata. Re-running is a no-op unless
called with `force=True`.

**Agent.** `SecRag.run_agent` is a short tool-use loop with two tools —
`search_filings` (the RAG pipeline above, with a terser prompt) and a
`calculator`. It handles questions that need more than one lookup plus
arithmetic, like R&D as a percentage of revenue.

**MCP server.** `server.py` exposes `search_filings` as an MCP tool via
`fastmcp`, so the pipeline can be called from an MCP client. All setup happens
once in `SecRag.__init__`; the server, the notebook, and the agent all share
that one object.

## Layout

```
src/sec_rag/
  ingest.py     chunker, process_filing
  embed.py      shared tokenizer, embedding, BM25 index
  retrieve.py   hybrid retrieve, rerank
  generate.py   grounding prompt, build_context, generate, answer_question
  raptor.py     summarize_cluster, build_raptor_summaries
  evaluate.py   judge prompts, eval_set, run_eval, agent_eval, run_agent_eval
  core.py       SecRag - builds everything once, wraps the pipeline functions
server.py       MCP server
notebooks/
  explore.ipynb driver: builds a SecRag, runs search, eval, agent, RAPTOR
FINDINGS.md     root-cause log for retrieval and eval bugs
```

The modules hold the logic. `core.py` wires it together and calls those
functions, it doesn't reimplement them. The notebook is a consumer, not the
container.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync
cp .env.example .env      # then add ANTHROPIC_API_KEY and SEC_IDENTITY
```

`uv sync` creates `.venv` from the lockfile and installs the package in editable
mode. `requirements.txt` is kept in step with `pyproject.toml` for anyone using
plain pip instead.

The Chroma store under `vectorStore/` is a build artifact and is not committed —
it is regenerated from the filing. Build it once from the bootstrap cell in
`notebooks/explore.ipynb` (the one marked "one-time bootstrap"), which embeds
every chunk and writes the collection to disk. `SecRag()` loads that store on
startup and does not re-embed.

## Running it

```python
from sec_rag.core import SecRag

rag = SecRag()
rag.search("what does apple even make")
rag.run_agent("What was Apple's R&D spending as a percentage of revenue in 2025?")
rag.build_raptor_summaries()          # force=True to rebuild
```

MCP server:

```
uv run python server.py
```

Eval:

```python
from sec_rag.evaluate import eval_set, run_eval, judge_rules
from sec_rag.evaluate import agent_eval, run_agent_eval, judge_rules_agent

run_eval(eval_set, rag.vectorestore, rag.bm25, rag.fixed_chunks,
         rag.reranker, rag.client, rag.rules, judge_rules)
run_agent_eval(agent_eval, rag, judge_rules_agent)
```

## Eval

`eval_set` is 20 questions: 10 phrased the way a person actually types ("apple
revenue", "how much on r&d", "how many people work at apple") and 10 phrased
formally, including two that the filing genuinely can't answer and the system is
expected to refuse (the CEO's exact salary, 2019 net sales). A Haiku judge scores
each answer against a reference on meaning, not wording, and checks that refusals
line up on both sides.

The full pipeline currently scores 20/20. The agent eval, five questions that
each need two or more lookups and a calculation, scores 5/5.

## What the measurements showed

**Each retrieval stage earned its place.** Measured one change at a time on the
eval set as it stood at the time (24 questions then; later consolidated to the
20 above):

| Stage | Score |
|-|-|
| Vector search only | 17 / 24 |
| + reranking | 20 / 24 |
| + hybrid BM25 search | 23 / 24 |
| + consistent BM25 tokenization | 24 / 24 |

The last row was a bug, not a feature. BM25 matches tokens by exact string
equality, and the corpus was tokenized one way (`.split()`, case kept,
punctuation glued on) while the query was tokenized another (`\w+`, lowercased).
"Research" never matched "research"; "development$34,550" never matched
"development". The failing chunk sat at rank 27 instead of rank 0. One shared
`tokenize()` function fixed it. Full write-up in `FINDINGS.md`.

**RAPTOR summaries and the reranker pull against each other.** A cluster summary
is broad by construction, so the cross-encoder scores it below a leaf chunk that
contains the exact phrasing of the question. At a top-5 cutoff the summaries were
getting squeezed out before they reached the model. Raising `rerank_top_n` to 10
leaves room for them to survive alongside the pinpoint chunks. It is a real
trade-off, a wider context window in exchange for keeping the topic-level
passage in play, not a free win.

**The agent takes the long way sometimes.** All five multi-step questions pass,
but the tool path isn't always minimal: the agent will occasionally make an
extra `search_filings` call for a figure it already retrieved before moving on to
the `calculator`. Runs land between three and five steps and roughly 3,000 to
4,500 tokens per question. Good enough for the eval; worth watching if step count
starts to matter.

## Notes

The agent's `calculator` tool evaluates expressions produced by the model. It
does this through a whitelisted AST walk in `core.py`, numbers, the five
arithmetic operators, and parentheses, nothing else, not the builtin `eval`.

EDGAR asks every caller to identify itself with a name and email. Set
`SEC_IDENTITY` in `.env` ("Your Name you@example.com"). If it's unset the code
falls back to a placeholder, which EDGAR may rate-limit.
