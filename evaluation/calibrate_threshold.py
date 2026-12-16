from src.retriever import Retriever

IN_SCOPE = [
    "What is the CIN of the company?",
    "What email address can I use to contact QuantNexs?",
    "What does ICAES stand for?",
    "What are the steps in the QuantNexs approach?",
    "Which languages does CareVoice AI analyse?",
    "How long does a technology learning path run?",
    "Which tracks can interns choose from?",
    "What types of collaboration does QuantNexs offer?",
    "What is the Udyam registration number of QuantNexs?",
    "What does the QuantNexs smart tea and coffee vending machine offer?",
    "How many live capstone products does QuantNexs have?",
    "What is the word limit for the motivation answer in the internship application?",
    "Which QuantNexs product helps students and visitors find buildings, departments and facilities on a campus?",
    "What is the office phone number of QuantNexs?",
    "Where is QuantNexs located, and can interns work remotely?",
    "Which QuantNexs product analyses hospital conversations, and what collaboration does QuantNexs offer to hospitals?",
    "What is the office phone number?",
    "What is the postal address of the company?",
    "How can I apply for an internship?",
    "What products does the company offer for hospitals?",
]

ON_TOPIC_BUT_ABSENT = [
    "How much stipend do interns receive?",
    "Who is the CEO of QuantNexs?",
    "What does CarePath AI cost?",
    "How many employees does QuantNexs have?",
    "What is the application deadline for the internship?",
]

OFF_TOPIC = [
    "How do I bake sourdough bread?",
    "Who won the 2018 football world cup?",
    "Explain quantum entanglement.",
    "What is the weather like in Delhi today?",
    "Write a poem about the ocean.",
    "What is the phone number of the White House?",
    "Where is the Eiffel Tower located?",
    "How do I apply for a passport?",
    "Which hospitals are the best in Chennai?",
    "What is artificial intelligence?",
]


if __name__ == "__main__":
    retriever = Retriever()
    groups = {
        "IN-SCOPE (valid questions)": IN_SCOPE,
        "ON-TOPIC BUT NOT IN DOCUMENTS (the LLM guard handles these)": ON_TOPIC_BUT_ABSENT,
        "OFF-TOPIC": OFF_TOPIC,
    }

    scores = {}
    for name, questions in groups.items():
        print(f"\n{name}")
        scores[name] = []
        for q in questions:
            top = retriever.retrieve(q, k=1)[0]["gate_score"]
            scores[name].append(top)
            print(f"  {top:.3f}  {q}")

    in_scores = scores["IN-SCOPE (valid questions)"]
    off_scores = scores["OFF-TOPIC"]
    print(f"\nLowest in-scope score:    {min(in_scores):.3f}")
    print(f"Highest off-topic score:  {max(off_scores):.3f}")

    print("\nWhat each threshold would do:")
    for t in (0.20, 0.25, 0.30, 0.35, 0.40):
        refused_valid = sum(s < t for s in in_scores)
        leaked = sum(s >= t for s in off_scores)
        print(f"  {t:.2f}: valid questions wrongly refused {refused_valid}/{len(in_scores)}"
              f" | off-topic questions reaching the LLM {leaked}/{len(off_scores)}")
