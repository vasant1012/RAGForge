from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


# --- Semantic Similarity ---
def semantic_score(answer, reference):
    emb1 = model.encode([answer])
    emb2 = model.encode([reference])
    return cosine_similarity(emb1, emb2)[0][0]


# --- Precision@K ---
def precision_at_k(retrieved_docs, ground_truth, k=3):
    relevant = sum([1 for doc in retrieved_docs[:k] if ground_truth in doc])
    return relevant / k


# --- End-to-End Evaluation ---
def evaluate_pipeline(pipeline, dataset):
    results = []

    for item in dataset:
        answer, docs = pipeline.query(item["query"])

        sim_score = semantic_score(answer, item["ground_truth"])
        precision = precision_at_k(docs, item["ground_truth"])

        results.append(
            {
                "query": item["query"],
                "semantic_score": sim_score,
                "precision@k": precision,
            }
        )

    return results
