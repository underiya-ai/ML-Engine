"""
LLM clients and the JSON gateway used by every agent.

- The provider is configurable and clients are created lazily, so tests and features
  such as EDA work without API keys.
- complete_json() is the only way agents talk to an LLM: it retries transient errors
  (rate limits, timeouts, 5xx) with backoff, falls back to the other provider, validates
  the reply with a Pydantic model and asks once for a repair when the reply is invalid.
"""

import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.json_utils import llm_content_to_text, parse_llm_json


logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 60
TRANSIENT_RETRIES = 3          # extra attempts after a rate limit / timeout / server error
BACKOFF_SECONDS = (2, 5, 10)

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMNotConfigured(RuntimeError):
    pass


class LLMOutputInvalid(RuntimeError):
    """The LLM answered, but even after a repair attempt the answer did not match the schema."""


@lru_cache
def get_groq_llm():
    from langchain_groq import ChatGroq

    settings = get_settings()
    if not settings.groq_api_key:
        raise LLMNotConfigured("GROQ_API_KEY is not set")

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        request_timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,  # retries are handled here, with logging
    )


@lru_cache
def get_gemini_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    if not settings.google_api_key:
        raise LLMNotConfigured("GOOGLE_API_KEY is not set")

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.google_api_key.get_secret_value(),
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )


PROVIDERS: dict[str, Callable] = {"groq": get_groq_llm, "gemini": get_gemini_llm}


def _model_name(provider: str) -> str:
    settings = get_settings()
    return settings.groq_model if provider == "groq" else settings.gemini_model


def configured_providers(preferred: str = "groq") -> list[str]:
    settings = get_settings()
    available = {
        "groq": settings.groq_api_key is not None,
        "gemini": settings.google_api_key is not None,
    }
    order = [preferred] + [p for p in PROVIDERS if p != preferred]
    return [p for p in order if available.get(p)]


def is_transient(exc: Exception) -> bool:
    """Rate limits, timeouts, connection problems and 5xx are worth retrying; the rest are not."""

    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500

    name = type(exc).__name__
    return any(key in name for key in ("Timeout", "Connection", "RateLimit", "ServerError", "Unavailable"))


@dataclass
class LLMResult(Generic[ModelT]):
    data: ModelT
    provider: str
    model: str
    attempts: int   # 1 = valid on the first answer, 2 = valid after a repair request


def _invoke(provider: str, prompt: str, sleep: Callable[[float], None]) -> str:
    """One prompt -> raw text, with retries on transient errors."""

    llm = PROVIDERS[provider]()
    for attempt in range(TRANSIENT_RETRIES + 1):
        try:
            return llm_content_to_text(llm.invoke(prompt).content)
        except Exception as e:
            if attempt == TRANSIENT_RETRIES or not is_transient(e):
                raise
            delay = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
            logger.warning("%s call failed (%s), retrying in %ss", provider, type(e).__name__, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def _validate(text: str, model_cls: type[ModelT]) -> ModelT:
    return model_cls.model_validate(parse_llm_json(text))


REPAIR_PROMPT = """{prompt}

Your previous answer could not be used:
{error}

Reply again with ONLY the corrected JSON object. Follow the schema exactly."""


def complete_json(
    prompt: str,
    model_cls: type[ModelT],
    preferred: str = "groq",
    sleep: Callable[[float], None] = time.sleep,
) -> LLMResult[ModelT]:
    """
    Ask an LLM for JSON matching model_cls.

    Raises LLMNotConfigured when no provider has a key, LLMOutputInvalid when every answer
    was invalid, and the provider's own error when every provider failed.
    """

    providers = configured_providers(preferred)
    if not providers:
        raise LLMNotConfigured("No LLM provider is configured (GROQ_API_KEY / GOOGLE_API_KEY)")

    last_error: Exception | None = None
    for provider in providers:
        try:
            text = _invoke(provider, prompt, sleep)
        except LLMNotConfigured as e:
            last_error = e
            continue
        except Exception as e:
            logger.warning("Provider %s failed: %s", provider, e)
            last_error = e
            continue

        try:
            return LLMResult(_validate(text, model_cls), provider, _model_name(provider), attempts=1)
        except (ValueError, ValidationError) as first_error:
            error = str(first_error)[:2000]

        logger.info("Invalid %s output from %s, asking for a repair", model_cls.__name__, provider)
        try:
            repaired = _invoke(provider, REPAIR_PROMPT.format(prompt=prompt, error=error), sleep)
            return LLMResult(_validate(repaired, model_cls), provider, _model_name(provider), attempts=2)
        except (ValueError, ValidationError) as e:
            last_error = LLMOutputInvalid(f"{model_cls.__name__}: {str(e)[:500]}")
        except Exception as e:
            last_error = e

    assert last_error is not None
    raise last_error
