from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle


class VectorStore:
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.texts = []

    def build_index(self, texts):
        self.texts = texts
        embeddings = self.model.encode(texts)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def search(self, query, top_k=3):
        query_vec = self.model.encode([query])
        distances, indices = self.index.search(query_vec, top_k)

        return [self.texts[i] for i in indices[0]]

    # --- NEW: SAVE ---
    def save(self, path="data/faiss_index"):
        faiss.write_index(self.index, f"{path}.index")

        with open(f"{path}_texts.pkl", "wb") as f:
            pickle.dump(self.texts, f)

    # --- NEW: LOAD ---
    def load(self, path="data/faiss_index"):
        self.index = faiss.read_index(f"{path}.index")

        with open(f"{path}_texts.pkl", "rb") as f:
            self.texts = pickle.load(f)
