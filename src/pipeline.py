from src.ingestion import load_documents, chunk_documents
from src.generator import generate_answer
from src.config import EMBEDDING_MODEL
from src.reranker import Reranker
from src.logger import logger
from src.embedding import VectorStore


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore(EMBEDDING_MODEL)
        self.reranker = Reranker()

    def build(self, file_path, save=True):

        text = load_documents(file_path)
        logger.info(
            f"Loaded document from {file_path} with length {len(text)} characters"  # NOQA E501
        )
        chunks = chunk_documents(text)
        logger.info(f"Chunked document into {len(chunks)} pieces")

        self.vector_store.build_index(chunks)
        logger.info(f"Built index for {len(chunks)} chunks")

        if save:
            self.vector_store.save()
            logger.info("Saved vector store to disk")

    def load(self):
        logger.info("Loading vector store from disk")
        self.vector_store.load()

    def query(self, question):
        logger.info(f"Received query: {question}")

        if self.vector_store.index is None:
            raise ValueError("Vector store not initialized")

        retrieved = self.vector_store.search(question, top_k=10)
        logger.info(f"Retrieved {len(retrieved)} candidates")

        reranked = self.reranker.rerank(question, retrieved, top_k=3)
        logger.info("Reranking completed")

        context = "\n".join(reranked)

        answer = generate_answer(question, context)
        logger.info("Generated answer")

        return answer, reranked
