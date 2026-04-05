def retrieve_context(vector_store, query, top_k):
    return vector_store.search(query, top_k)
