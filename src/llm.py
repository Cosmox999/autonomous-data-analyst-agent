"""LLM access: Groq (Llama 3.3 70B) primary, Gemini fallback, backoff built in."""
import os
import time

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import GROQ_MODEL, GEMINI_MODEL

HAS_GROQ = bool(os.environ.get("GROQ_API_KEY"))
HAS_GEMINI = bool(os.environ.get("GOOGLE_API_KEY"))

_llm_cache = {}


def _get_llm(provider: str):
    """Lazily construct and cache one client per provider."""
    if provider not in _llm_cache:
        if provider == "groq":
            from langchain_groq import ChatGroq
            _llm_cache[provider] = ChatGroq(model=GROQ_MODEL, temperature=0)
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI
            _llm_cache[provider] = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
    return _llm_cache[provider]


def call_llm(system: str, user: str, max_retries: int = 3) -> str:
    """Call Groq first, then Gemini; exponential backoff on transient errors.

    Raises RuntimeError only if every provider fails after all retries.
    """
    providers = [p for p, ok in (("groq", HAS_GROQ), ("gemini", HAS_GEMINI)) if ok]
    if not providers:
        raise RuntimeError("No API keys found: set GROQ_API_KEY / GOOGLE_API_KEY in .env")
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    last_err = None
    for provider in providers:
        for attempt in range(max_retries):
            try:
                return _get_llm(provider).invoke(messages).content
            except Exception as e:
                last_err = e
                wait = 2 ** (attempt + 1)
                print(f"  [{provider}] attempt {attempt + 1} failed "
                      f"({type(e).__name__}); retry in {wait}s")
                time.sleep(wait)
        print(f"  [{provider}] exhausted - falling back.")
    raise RuntimeError(f"All LLM providers failed. Last error: {last_err}")
