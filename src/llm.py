"""One place for all LLM calls.

GROQ_API_KEY set   -> Groq API (free online tier, for Streamlit Cloud or remote use)
GROQ_API_KEY unset -> Ollama running locally on this computer
"""
import os

import requests

from config.settings import GROQ_MODEL as DEFAULT_GROQ_MODEL
from config.settings import LLM_MODEL as DEFAULT_OLLAMA_MODEL
from config.settings import OLLAMA_URL as DEFAULT_OLLAMA_URL


class LLMError(RuntimeError):
    """A readable error that the app can show to the user."""


def _setting(name, default=""):
    """Read from environment variables first, then Streamlit secrets."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st

        return st.secrets.get(name, default) or default
    except Exception:  # no secrets file or outside Streamlit: normal for local CLI runs
        return default


def is_online():
    """True when a Groq API key is configured."""
    return bool(_setting("GROQ_API_KEY").strip())


def active_model():
    """Model name for whichever backend is active."""
    if is_online():
        return _setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return _setting("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def label():
    """Human-readable backend label for the UI."""
    backend = "Groq" if is_online() else "Ollama"
    return f"{active_model()} ({backend})"


def generate(prompt, model=None, system_prompt=None):
    """Generate a reply using Groq (if GROQ_API_KEY is set) or local Ollama."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    online = is_online()
    chosen_model = model or active_model()

    try:
        if online:
            api_key = _setting("GROQ_API_KEY").strip()
            body = {
                "model": chosen_model,
                "messages": messages,
                "temperature": 0,
                "max_completion_tokens": 1500,
            }
            if "gpt-oss" in chosen_model:
                body.update(reasoning_effort="low", include_reasoning=False)

            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
                timeout=60,
            )
            if response.status_code == 429:
                raise LLMError("The free Groq API rate limit was reached. Please try again in a moment.")
            if response.status_code == 401:
                raise LLMError("Invalid GROQ_API_KEY. Please check your environment variable or Streamlit secrets.")
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        else:
            ollama_url = _setting("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
            response = requests.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": chosen_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_ctx": 4096},
                },
                timeout=300,
            )
            response.raise_for_status()
            text = response.json()["message"]["content"]
    except LLMError:
        raise
    except requests.RequestException as e:
        if online:
            raise LLMError(f"Could not get a response from Groq model '{chosen_model}': {e}") from e
        raise LLMError(
            f"Could not get a response from Ollama model '{chosen_model}'. "
            f"Make sure Ollama is running and the model is pulled (ollama pull {chosen_model}), "
            f"or set GROQ_API_KEY to use the free online API. Original error: {e}"
        ) from e

    if not (text or "").strip():
        raise LLMError("The model returned an empty answer. Please try again.")
    return text.strip()
