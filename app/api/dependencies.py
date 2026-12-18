from fastapi import Request

from app.chat.service import ChatService
from app.ingestion.service import DocumentIndexer


def get_indexer(request: Request) -> DocumentIndexer:
    return request.app.state.indexer


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service
