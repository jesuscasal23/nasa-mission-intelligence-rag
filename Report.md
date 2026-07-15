# NASA Mission Intelligence — Project Report

## 1. Purpose and system overview

This project implements a RAG system that answers questions about three NASA missions (Apollo 11, Apollo 13, and Challenger) using only NASA's own documents.

The reason we use RAG instead of simply asking an LLM to answer from its training knowledge is that we want to restrict the answers to ones based on NASA's own documents. We still use a popular model (GPT-3.5), but we force it to answer from retrieved document passages instead of from what it memorized during training. This way we decrease the risk of made-up or outdated facts. It also makes it much easier to corroborate if the answer we are getting is correct, since we can check the source. Another advantage is that since this process has multiple steps, we can investigate and optimize each of them.

The system consists of five components:

- **Embedding pipeline** (`embedding_pipeline.py`) — CLI batch job: reads the raw text files, chunks them, embeds each chunk, and stores everything in a vector database. We then have an embedding for each chunk.
- **RAG client** (`rag_client.py`) — per-question retrieval: semantic search over the database, with optional mission filtering, and formatting of results into an LLM-ready context string.
- **LLM client** (`llm_client.py`) — per-question generation: system prompt, conversation history, context injection, OpenAI chat completion. We pass all of the relevant context to the LLM.
- **RAGAS evaluator** (`ragas_evaluator.py`) — per-answer scoring: faithfulness and response relevancy via LLM-as-judge. Evaluates the quality of the response.
- **Chat application** (`chat.py`) — Streamlit web UI integrating all of the above.

There is also a standalone batch evaluator (`batch_evaluation.py`) that runs a fixed test set (`evaluation_dataset.txt`) through the full pipeline.

The way the data flows through these components when using the UI is the following: user question → embedded by the same model as the documents → nearest-neighbor search in ChromaDB → retrieved chunks formatted → passed with the question and conversation history to GPT → answer displayed → (question, contexts, answer) triple scored by RAGAS → scores displayed alongside the answer in the UI.

## 2. The data

Twelve plain-text files totaling ~6.2 MB, organized by mission folder:

| Mission | Files | Content |
|---|---|---|
| Apollo 11 | 6 | PAO, technical, and command-module transcripts; flight plan; two NASA archive reports |
| Apollo 13 | 3 | PAO, technical, and command-module transcripts |
| Challenger | 3 | STS-51L mission audio transcripts |

Most of the files are OCR output (extracted with Amazon Textract), so the text contains some noise such as broken tables and page numbers.

## 3. Embedding pipeline

### 3.1 Chunking strategy

I picked a chunk size of 1000 characters with an overlap of 200 characters (both configurable at runtime via CLI flags). We don't want the size to be too small, since that breaks ideas and meaning across too many chunks and makes it harder to retrieve relevant entries. On the other hand, making the chunks too big makes the embeddings less meaningful, since the entire meaning of the chunk is "averaged out."

The overlap exists because chunks are cut roughly every 1000 characters, and a fact sitting exactly on a cut would be split in half — half a sentence in one chunk, half in the next, and retrievable from neither. Repeating 200 characters between consecutive chunks guarantees that every fact appears whole in at least one chunk, at the cost of ~20% more storage and embedding calls. The chunker also prefers to cut at sentence boundaries when possible, and never produces a chunk larger than the configured size.

### 3.2 Embedding and storage

Each chunk is embedded with OpenAI's `text-embedding-3-small` (1536 dimensions) and stored in a persistent ChromaDB collection. Each chunk carries metadata: source filename, full file path, mission, document category, file size, and processing timestamp. The mission field is what makes mission filtering possible at retrieval time.

I also batched the embedding calls. The embeddings API accepts a list of inputs, so chunks are embedded ~50 per request instead of one at a time. This made the entire embedding process much faster (a few minutes instead of roughly an hour).

Document IDs are stable and content-addressed (`{mission}_{source}_chunk_{index:04d}`). Because IDs are deterministic rather than random, re-runs can detect existing chunks. This is what enables the pipeline's three update modes: `skip` (re-runs cost nothing), `update` (re-embed existing documents in place), and `replace` (delete a file's chunks and re-add them, which is needed after changing the chunk settings).

### 3.3 Production run results

The pipeline processed all 12 files into 8,806 chunks: 4,752 for Apollo 11, 3,569 for Apollo 13, and 485 for Challenger. A `--stats-only` flag reports the collection size and these breakdowns without reprocessing.

## 4. Retrieval and generation

To answer a question, the system embeds it with the same model used for the documents and asks ChromaDB for the top-k most similar chunks (k is a slider in the UI, default 3). If a mission filter other than "all" is selected, a metadata `where` clause restricts the search to that mission's chunks.

The retrieved chunks are formatted into a single context string with a clear separator and source attribution for each chunk (mission | document | category). Near-identical snippets are deduplicated (a real risk with overlapping chunks) and very long chunks are truncated, so the prompt cannot grow unbounded. The source headers also give the LLM the information it needs to cite its sources.

The request to OpenAI contains three parts: a system prompt, the last 3 exchanges of conversation history, and the current question with the retrieved context attached. The system prompt positions the model as a NASA mission expert, instructs it to answer only from the provided context, to cite the mission and document it used, and to say explicitly when the context is not sufficient instead of guessing. History is truncated to keep token costs bounded while still allowing follow-up questions, and the retrieved context is attached only to the current turn so stale chunks from earlier questions don't accumulate. Temperature is set low (0.3) because we want factual, repeatable answers rather than creative ones.

## 5. Evaluation

### 5.1 Real-time metrics

Every answer is scored with two reference-free RAGAS metrics. They were chosen because they don't need a "correct answer" to compare against, so they can run live in the chat:

- **Faithfulness**: an LLM judge breaks the answer into individual claims and checks each one against the retrieved context. The score is the fraction of supported claims. This is the hallucination detector — it punishes claims not found in the context, even if they happen to be true.
- **Response relevancy**: measures whether the answer is on-topic for the question. Importantly, it does *not* measure truth. We confirmed this with a test: a deliberately fabricated answer ("Apollo 13 was struck by a meteorite") scored 0.0 on faithfulness but almost the same relevancy (~0.63) as a correct answer (~0.68), because a confident lie about Apollo 13's problems is still *about* Apollo 13's problems. This is why both metrics are needed — neither is sufficient alone.

The evaluator validates its inputs: an empty question, answer, or context list returns a clear error message instead of crashing.

### 5.2 Batch evaluation and results

`evaluation_dataset.txt` contains six questions in JSON format, spanning six categories (overview, emergency, disaster analysis, crew, technical, timeline) and all three missions, each with an expected reference answer. `batch_evaluation.py` runs each question through the same retrieve → generate → evaluate path the chat app uses, and additionally computes BLEU and ROUGE against the expected answers.

| Category | Relevancy | Faithfulness | BLEU | ROUGE |
|---|---|---|---|---|
| Overview (A11 objective) | 1.000 | 1.000 | 0.238 | 0.338 |
| Emergency (A13 problems) | 0.970 | 0.667 | 0.032 | 0.280 |
| Disaster analysis (Challenger) | 0.707 | 1.000 | 0.021 | 0.128 |
| Crew (A11 roles) | 0.932 | 1.000 | 0.052 | 0.421 |
| Technical (A13 power) | 0.986 | 1.000 | 0.144 | 0.237 |
| Timeline (A11 dates) | 0.507 | 0.750 | 0.157 | 0.207 |
| **Mean** | **0.850** | **0.903** | **0.107** | **0.268** |

Interpretation:

- The mean faithfulness of 0.90 shows the system is well grounded — most answers contain only claims traceable to the retrieved context.
- The timeline question (relevancy 0.507) exposes a known weakness of purely semantic search: date questions match poorly against transcripts that express time as mission-elapsed timestamps rather than calendar dates.
- The emergency question (faithfulness 0.667) suggests the model added true-but-ungrounded Apollo 13 facts beyond the three retrieved chunks. Retrieving more chunks (k=5) would likely improve this.
- The low BLEU scores are expected, not a failure: BLEU counts exact word-sequence overlap with one specific reference phrasing, so a factually correct answer worded differently scores low by construction. This is exactly the argument for using LLM-judged metrics for RAG evaluation.
- All LLM-judged scores vary somewhat between runs, since the judge is itself an LLM.

## 6. Challenges faced and solutions

1. **Silent empty API key.** The embedding pipeline crashed with `ValueError: The CHROMA_OPENAI_API_KEY environment variable is not set`, three layers deep inside chromadb, even though the code set that variable. The real cause: `$OPENAI_API_KEY` was empty in a fresh terminal (exports don't persist across sessions), and the empty string passed through argparse's `required=True` check (which verifies the flag is present, not that its value is non-empty). The fix was to export the key permanently in `~/.zshrc` and to add a fail-fast guard at the pipeline's entry point that rejects an empty key with a clear message. Lesson: validate inputs where they enter the system, not where they finally explode.

2. **Transitive dependency breakage.** The RAGAS evaluator failed at import with `ModuleNotFoundError: langchain_community.chat_models.vertexai`. The project pinned its direct dependencies (`ragas==0.4.3`), but not ragas's own dependency `langchain-community`; pip resolved it to 0.4.2, which had removed a deprecated module that ragas 0.4.3 still imports. The failure was reproduced in a clean virtual environment, `langchain-community==0.4.1` was verified to fix it, and the pin was added to `requirements.txt` — without it, any fresh install (including a grader's) would hit the same crash. Lesson: a requirements file is only as reproducible as its unpinned transitive dependencies. For the same reason, `sacrebleu` and `rouge_score` (the backends for the BLEU/ROUGE metrics) were pinned when they were added.

## 7. Limitations and future work

- **Hybrid search**: purely semantic retrieval underperforms on dates and numbers (our weakest evaluation row). Combining keyword search (BM25) with vector search would target this directly.
- **Corpus imbalance**: Challenger is only ~5% of the collection and consists of launch audio rather than analysis. Adding the Rogers Commission report would substantially improve disaster-analysis answers.
- **Retrieval depth**: the emergency question's faithfulness dip suggests k=5 may beat k=3 for broad questions — a change the batch evaluator can measure.
- **No similarity threshold**: retrieval always returns k chunks even when nothing is truly relevant; a distance cutoff would let the system say "no supporting documents found" instead of answering from weak context.
