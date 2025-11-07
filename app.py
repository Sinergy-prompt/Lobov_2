# app.py
import os
import uuid
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

# Импортируем агентов
import rag_agent
import web_search_agent



# Инициализация Summarizer агента

SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "gpt-4o")

summary_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Ты — аналитик Синергии. На основе ответов двух агентов — RAG и WebSearch — "
     "сделай развернутый, логичный и связный итоговый ответ. "
     "Добавь рассуждения, сравнение источников, краткие выводы, при необходимости — пункты рекомендаций."),
    MessagesPlaceholder("history"),
    ("user",
     "Пользовательский запрос:\n{user_query}\n\n"
     "Ответ RAG агента:\n{rag_answer}\n\n"
     "Ответ WebSearch агента:\n{web_answer}\n\n"
     "Сформулируй единый итоговый ответ.")
])

summary_chain = summary_prompt | ChatOpenAI(model=SUMMARY_MODEL, temperature=0.3) | StrOutputParser()



# Память сообщений

class SessionStore:
    def __init__(self):
        self.store: Dict[str, InMemoryChatMessageHistory] = {}

    def get(self, session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

SESSION_STORE = SessionStore()

summarizer_chain = RunnableWithMessageHistory(
    summary_chain,
    lambda session_id: SESSION_STORE.get(session_id),
    input_messages_key="user_query",
    history_messages_key="history",
)



# FastAPI app

app = FastAPI(title="Centra Multi-Agent Chat", version="1.0.0")


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(default=None)
    user_message: str


class ChatResponse(BaseModel):
    session_id: str
    rag_answer: str
    web_answer: str
    final_summary: str


# Основная функция общения

def run_agents(session_id: str, user_message: str) -> ChatResponse:
    # 1. Запуск RAG агента
    rag_chain = rag_agent.build_rag_chain()
    rag_result = rag_chain({"query": user_message})
    rag_answer = rag_result["result"]

    # 2. Запуск Web Search агента
    web_res = web_search_agent.chat(session_id, user_message)
    web_answer = web_res.answer_text

    # 3. Запуск Summarizer агента 
    config = {"configurable": {"session_id": session_id}}
    summary = summarizer_chain.invoke(
        {
            "user_query": user_message,
            "rag_answer": rag_answer,
            "web_answer": web_answer,
        },
        config=config,
    )

    return ChatResponse(
        session_id=session_id,
        rag_answer=rag_answer,
        web_answer=web_answer,
        final_summary=summary
    )


# POST /chat

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    sid = req.session_id or str(uuid.uuid4())
    result = run_agents(sid, req.user_message)
    return result



# Локальный запуск CLI

if __name__ == "__main__":
    import uvicorn
    print("Запуск Centra Multi-Agent Chat — http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
