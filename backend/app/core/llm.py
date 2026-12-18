"""
LLM clients. Provider configurable hai aur clients lazily bante hain,
taaki tests / EDA jaise features API keys ke bina bhi chal sakein.
"""

from functools import lru_cache

from app.core.config import get_settings


class LLMNotConfigured(RuntimeError):
    pass


@lru_cache
def get_groq_llm():
    from langchain_groq import ChatGroq

    settings = get_settings()
    if not settings.groq_api_key:
        raise LLMNotConfigured("GROQ_API_KEY is not set")

    return ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key.get_secret_value())


@lru_cache
def get_gemini_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    if not settings.google_api_key:
        raise LLMNotConfigured("GOOGLE_API_KEY is not set")

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model, api_key=settings.google_api_key.get_secret_value()
    )
