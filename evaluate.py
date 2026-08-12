import json
import os
import sys
import pandas as pd
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, util

# Ensure UTF-8 output formatting on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from services.vector_db import VectorDB
from services.rag import RAGService
from services.memory import MemoryService


def run_retrieval_evaluation():
    print("=" * 70)
    print("[EVAL] Starting RAG Retrieval & Answer Correctness Evaluation (Level 3)...")
    print("=" * 70)

    # 1. Load Vector DB and RAG Chain
    db = VectorDB.load()
    chain = RAGService.create_chain(db)

    # 2. Load Evaluation Dataset
    dataset_path = os.path.join("evaluation", "test_dataset.json")
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Evaluation dataset not found at {dataset_path}")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 3. Load Sentence Transformer model for Answer Correctness Similarity
    eval_embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    results = []

    total_hits = 0
    total_precision = 0.0
    total_recall = 0.0
    total_correctness = 0.0

    for test in test_cases:
        qid = test["id"]
        question = test["question"]
        expected_answer = test["expected_answer"]
        keywords = test.get("keywords", [])

        print(f"\nEvaluating Q{qid}: '{question}'...")

        # Invoke RAG chain (with empty chat history for evaluation)
        response = chain.invoke({"input": question, "chat_history": []})
        generated_answer = response.get("answer", "")
        retrieved_docs = response.get("context", [])

        # --- Metric 1 & 2 & 3: Retrieval Hit Rate, Precision, Recall ---
        # Combine retrieved document texts
        retrieved_texts = [doc.page_content for doc in retrieved_docs]
        combined_retrieved_text = " ".join(retrieved_texts)

        # Keyword match evaluation
        matched_keywords = [kw for kw in keywords if kw.lower() in combined_retrieved_text.lower()]
        
        # Hit Rate (Accuracy): 1 if at least 1 keyword matched in retrieved text, else 0
        hit = 1 if len(matched_keywords) > 0 else 0
        total_hits += hit

        # Precision@3: fraction of retrieved documents containing relevant keywords
        relevant_docs = 0
        for doc in retrieved_docs:
            if any(kw.lower() in doc.page_content.lower() for kw in keywords):
                relevant_docs += 1
        precision = relevant_docs / max(len(retrieved_docs), 1)
        total_precision += precision

        # Recall@3: fraction of ground-truth keywords found in retrieved text
        recall = len(matched_keywords) / max(len(keywords), 1)
        total_recall += recall

        # --- Metric 4: Answer Correctness (Cosine Similarity) ---
        emb_gen = eval_embedding_model.encode(generated_answer, convert_to_tensor=True)
        emb_exp = eval_embedding_model.encode(expected_answer, convert_to_tensor=True)
        correctness_score = float(util.cos_sim(emb_gen, emb_exp)[0][0])
        total_correctness += correctness_score

        results.append({
            "QID": qid,
            "Question": question,
            "Expected Answer": expected_answer,
            "Generated Answer": generated_answer,
            "Hit Rate": hit,
            "Precision@3": round(precision, 4),
            "Recall@3": round(recall, 4),
            "Answer Correctness": round(correctness_score, 4)
        })

        print(f"   -> Hit: {hit} | Precision@3: {precision:.2f} | Recall@3: {recall:.2f} | Answer Correctness: {correctness_score:.4f}")

    num_samples = len(test_cases)
    avg_accuracy = (total_hits / num_samples) * 100
    avg_precision = (total_precision / num_samples) * 100
    avg_recall = (total_recall / num_samples) * 100
    avg_correctness = (total_correctness / num_samples) * 100

    print("\n" + "=" * 70)
    print("[METRICS] EVALUATION SUMMARY RESULTS")
    print("=" * 70)
    print(f"Total Questions Evaluated     : {num_samples}")
    print(f"Retrieval Accuracy (Hit Rate) : {avg_accuracy:.2f}%")
    print(f"Average Precision (@3)        : {avg_precision:.2f}%")
    print(f"Average Recall (@3)           : {avg_recall:.2f}%")
    print(f"Average Answer Correctness    : {avg_correctness:.2f}%")
    print("=" * 70)

    # Save detailed evaluation report
    output_dir = "evaluation"
    os.makedirs(output_dir, exist_ok=True)
    report_json_path = os.path.join(output_dir, "eval_results.json")
    report_csv_path = os.path.join(output_dir, "eval_results.csv")

    summary_dict = {
        "summary": {
            "total_questions": num_samples,
            "retrieval_accuracy_pct": round(avg_accuracy, 2),
            "precision_pct": round(avg_precision, 2),
            "recall_pct": round(avg_recall, 2),
            "answer_correctness_pct": round(avg_correctness, 2)
        },
        "details": results
    }

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    df = pd.DataFrame(results)
    df.to_csv(report_csv_path, index=False)

    print(f"\n[SUCCESS] Evaluation report saved to:\n - {report_json_path}\n - {report_csv_path}")


if __name__ == "__main__":
    run_retrieval_evaluation()
