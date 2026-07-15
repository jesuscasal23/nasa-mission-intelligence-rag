#!/usr/bin/env python3
"""Batch evaluation of the NASA RAG system over evaluation_dataset.txt.

For each question: retrieve context, generate an answer, score it with
RAGAS (faithfulness, response relevancy) plus reference-based BLEU/ROUGE
against the expected answer. Prints per-question and aggregate results.
"""

import json
import os
import sys

import pandas as pd

import llm_client
import rag_client
from ragas_evaluator import evaluate_response_quality

from ragas import SingleTurnSample
from ragas.metrics import BleuScore, RougeScore

CHROMA_DIR = "./chroma_db_openai"
COLLECTION = "nasa_space_missions_text"
DATASET = "evaluation_dataset.txt"


def load_dataset(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["questions"]


def main():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        sys.exit("OPENAI_API_KEY is not set")
    os.environ["CHROMA_OPENAI_API_KEY"] = key

    questions = load_dataset(DATASET)
    print(f"Loaded {len(questions)} questions from {DATASET}")

    collection, ok, err = rag_client.initialize_rag_system(CHROMA_DIR, COLLECTION)
    if not ok:
        sys.exit(f"Could not connect to ChromaDB: {err}")

    bleu = BleuScore()
    rouge = RougeScore()

    rows = []
    for i, item in enumerate(questions, 1):
        q = item["question"]
        print(f"\n[{i}/{len(questions)}] ({item['category']}) {q}")

        # Full RAG pipeline, same path the chat app uses
        res = rag_client.retrieve_documents(collection, q, 3, item.get("mission"))
        docs = res["documents"][0]
        context = rag_client.format_context(docs, res["metadatas"][0])
        answer = llm_client.generate_response(key, q, context, [])
        print(f"  answer: {answer[:150]}...")

        # LLM-judged metrics (no reference needed)
        scores = evaluate_response_quality(q, answer, docs)

        # Reference-based metrics against the expected answer
        ref_sample = SingleTurnSample(
            user_input=q, response=answer, reference=item["expected_answer"]
        )
        try:
            scores["bleu"] = float(bleu.single_turn_score(ref_sample))
            scores["rouge"] = float(rouge.single_turn_score(ref_sample))
        except Exception as e:
            print(f"  reference metrics failed: {e}")

        row = {"category": item["category"], "question": q}
        row.update({k: v for k, v in scores.items() if isinstance(v, (int, float))})
        rows.append(row)
        for name, value in row.items():
            if isinstance(value, float):
                print(f"  {name}: {value:.3f}")

    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("PER-QUESTION SUMMARY")
    print(df.to_string(index=False, max_colwidth=45))
    print("\nAGGREGATE (mean per metric)")
    print(df.select_dtypes("number").mean().round(3).to_string())

    df.to_csv("batch_evaluation_results.csv", index=False)
    print("\nSaved batch_evaluation_results.csv")


if __name__ == "__main__":
    main()