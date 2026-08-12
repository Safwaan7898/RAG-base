from typing import List, Optional, Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from sentence_transformers import CrossEncoder
from pydantic import Field


class CrossEncoderReranker:
    """
    Reranker using SentenceTransformers CrossEncoder model.
    Reranks candidate documents for a given query and returns top_n documents.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_n: int = 3):
        self.model_name = model_name
        self.top_n = top_n
        self._model = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []

        # Prepare (query, doc_text) pairs
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self.model.predict(pairs)

        # Attach scores to documents and sort in descending order
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Select top_n reranked documents
        top_docs = []
        for doc, score in scored_docs[:self.top_n]:
            doc.metadata["rerank_score"] = float(score)
            top_docs.append(doc)

        return top_docs


class HybridRerankRetriever(BaseRetriever):
    """
    LangChain Retriever that integrates:
    1. Hybrid Retriever (BM25 + Vector Search) -> Top 10 documents
    2. Reranker (CrossEncoder) -> Top 3 documents
    """

    hybrid_retriever: Any = Field(description="Base hybrid retriever (e.g. EnsembleRetriever)")
    reranker: Any = Field(description="Reranker instance (e.g. CrossEncoderReranker)")

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        # Step 1: Retrieve candidate documents (Top 10)
        candidate_docs = self.hybrid_retriever.invoke(query, config={"callbacks": run_manager.get_child() if run_manager else None})
        
        # Step 2: Rerank candidate documents to top 3
        reranked_docs = self.reranker.rerank(query, candidate_docs)
        
        return reranked_docs
