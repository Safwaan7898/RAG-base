from typing import List, Optional, Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from pydantic import Field


class HybridRetrieverFactory:

    @staticmethod
    def create_hybrid_retriever(vector_db, top_k: int = 10) -> EnsembleRetriever:
        """
        Creates an EnsembleRetriever combining BM25 Keyword Search and Vector Search.
        Retrieves top_k candidate documents (default top 10).
        """
        # Fetch stored texts from Chroma vector store to initialize BM25
        chroma_data = vector_db.get()
        documents = []
        if chroma_data and chroma_data.get("documents"):
            for text, metadata in zip(chroma_data["documents"], chroma_data.get("metadatas", [])):
                documents.append(Document(page_content=text, metadata=metadata or {}))

        if not documents:
            # Fallback if vector db is empty
            documents = [Document(page_content="No documents available.")]

        # BM25 Keyword Retriever
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = top_k

        # Vector DB Dense Retriever
        vector_retriever = vector_db.as_retriever(
            search_kwargs={"k": top_k}
        )

        # Hybrid Ensemble Retriever (Sparse + Dense)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.5, 0.5]
        )

        return ensemble_retriever
