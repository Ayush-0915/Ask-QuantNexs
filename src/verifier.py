import re

from src.llm import generate


def build_verify_prompt(question, answer):
    return (
        "You are a strict checker for a document-based assistant. Decide whether the ANSWER "
        "actually responds to the QUESTION.\n\n"
        "Reply YES if the ANSWER states facts that respond to what the QUESTION asks. For a "
        "question with several parts, responding to at least one part is enough.\n"
        "Reply NO if the ANSWER is only about a related topic and does not give what the "
        "QUESTION asks for. For example, if the QUESTION asks what a general concept is and the "
        "ANSWER only describes something a company does, reply NO.\n\n"
        "Examples:\n"
        "QUESTION: What is blockchain?\n"
        "ANSWER: Our payment product processes transactions securely.\n"
        "REPLY: NO\n\n"
        "QUESTION: What is the support phone number?\n"
        "ANSWER: The support phone number is 555 0100.\n"
        "REPLY: YES\n\n"
        "QUESTION: Who founded the company, and where is it based?\n"
        "ANSWER: The company was founded by Jo Smith.\n"
        "REPLY: YES\n\n"
        f"QUESTION: {question}\n"
        f"ANSWER: {answer}\n"
        "REPLY (exactly one word, YES or NO):"
    )


def is_responsive(question, answer):
    """False only if the checker clearly says NO. Anything unclear keeps the answer."""
    plain = re.sub(r"\[[\d,\s]*\]", "", answer).strip()
    reply = generate(build_verify_prompt(question, plain))
    return not re.match(r"\W*no\b", reply.strip(), re.IGNORECASE)
