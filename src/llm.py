import ollama

from config.settings import LLM_MODEL


def generate(prompt, model=LLM_MODEL):
    """Send a prompt to the local Ollama model and return its reply text."""
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1, "num_ctx": 4096},
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not get a response from Ollama model '{model}'. "
            f"Make sure Ollama is running and the model is installed "
            f"(ollama pull {model}). Original error: {e}"
        ) from e
    return response["message"]["content"].strip()
