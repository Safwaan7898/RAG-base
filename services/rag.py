from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from prompts.prompt import RAG_PROMPT, CONTEXTUALIZE_QUESTION_PROMPT
from services.llm import LLM
from services.retriever import HybridRetrieverFactory
from services.reranker import CrossEncoderReranker, HybridRerankRetriever


class RAGService:

    @staticmethod
    def create_chain(vector_db):
        # 1. Create Hybrid Retriever (BM25 + Vector DB -> Top 10 candidate documents)
        hybrid_retriever = HybridRetrieverFactory.create_hybrid_retriever(vector_db, top_k=10)

        # 2. Create Reranker (Top 10 -> Top 3 documents)
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            top_n=3
        )

        # 3. Combine Hybrid Retriever and Reranker
        reranked_retriever = HybridRerankRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker
        )

        llm = LLM.load()

        # 4. History-Aware Retriever (Rewrites query using conversational memory)
        history_aware_retriever = create_history_aware_retriever(
            llm=llm,
            retriever=reranked_retriever,
            prompt=CONTEXTUALIZE_QUESTION_PROMPT
        )

        # 5. Document QA Chain
        document_chain = create_stuff_documents_chain(
            llm=llm,
            prompt=RAG_PROMPT
        )

        # 6. Complete RAG Chain
        retrieval_chain = create_retrieval_chain(
            history_aware_retriever,
            document_chain
        )

        return retrieval_chain