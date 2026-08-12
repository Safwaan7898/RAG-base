from typing import List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


class MemoryService:
    @staticmethod
    def format_chat_history(messages: List[Dict[str, Any]]) -> List[BaseMessage]:
        """
        Converts a list of streamlit session state message dicts:
        [{'role': 'user', 'content': '...'}, {'role': 'assistant', 'content': '...'}]
        into LangChain BaseMessage objects.
        """
        formatted_history: List[BaseMessage] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                formatted_history.append(HumanMessage(content=content))
            elif role == "assistant":
                formatted_history.append(AIMessage(content=content))
        return formatted_history
