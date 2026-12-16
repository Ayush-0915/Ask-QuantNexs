import re

NOT_FOUND_TOKEN = "NOT_FOUND"

REFUSAL_MESSAGE = (
    "I'm sorry, but I couldn't find information about this topic in the available "
    "QuantNexs documents. Please ask a question related to the information in my "
    "knowledge base."
)

PARTIAL_NOTE = "Note: part of this question is not covered by the available documents."

# Answers that open like "The context does not say ..." are really refusals
_NON_ANSWER = re.compile(
    r"^\W*(the\s+)?(provided\s+)?(context|documents?|text)\s+"
    r"(does\s+not|do\s+not|doesn't|don't|did\s+not)\s+"
    r"(say|mention|provide|contain|state|specify|include|give|have|cover)",
    re.IGNORECASE,
)


def build_prompt(question, chunks):
    """Build the grounded prompt. chunks are numbered [1], [2], ... in order."""
    context_parts = []
    for number, chunk in enumerate(chunks, start=1):
        header = f"[{number}] (source: {chunk['source']}, page {chunk['page']})"
        context_parts.append(header + "\n" + chunk["text"])
    context = "\n\n".join(context_parts)

    return (
        "You are Ask QuantNexs, a document-based AI assistant. "
        "Answer the question using ONLY the context below.\n\n"
        "Rules:\n"
        "- Use only facts stated in the context. Do not use outside knowledge and do not guess.\n"
        "- Some context chunks may be irrelevant. Ignore them.\n"
        "- The context must directly state the answer to the question as asked. Text that merely mentions "
        "the topic does not count. If the question asks what a general concept is (for example "
        "\"What is a database?\") and the context does not explicitly define that concept, that is "
        "NOT an answer.\n"
        "- If the context does not state the specific fact the question asks for, reply with "
        f"exactly one word: {NOT_FOUND_TOKEN}. Related text that does not actually answer the "
        "question does not count as an answer.\n"
        "- If the question has several parts and the context supports only some of them, give the "
        "supported facts FIRST, then add one sentence naming what the documents do not cover.\n"
        "- Otherwise answer in one to three complete sentences that include the key facts asked for. "
        "For a yes/no question, say yes or no and give the supporting detail.\n"
        "- Never mention topics the question did not ask about.\n"
        "- After each fact, cite the context chunk it came from in square brackets, like [1] or [2].\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def clean_answer(raw):
    """Safety net: remove a stray NOT_FOUND token from an otherwise useful answer."""
    raw = raw.strip()
    if raw.upper().startswith(NOT_FOUND_TOKEN) or NOT_FOUND_TOKEN not in raw:
        return raw
    cleaned = re.sub(r"\s*" + NOT_FOUND_TOKEN + r"\s*(\[\s*\d*\s*\])?\.?", "", raw).strip()
    return cleaned + "\n\n" + PARTIAL_NOTE


def is_refusal(raw):
    """True if the model said NOT_FOUND, or opened with 'The context does not say...'."""
    raw = raw.strip()
    return raw.upper().startswith(NOT_FOUND_TOKEN) or bool(_NON_ANSWER.match(raw))
