from src.llm import generate
from src.rag_pipeline import RAGPipeline

# "What is X?" questions about things the documents DO describe: these must still be answered
CASES = [
    ("What is CampusGuide?", "campus"),
    ("What is ICAES?", "attendance"),
    ("What is TaskPulse?", "project"),
    ("What is MachineGuide?", "manual"),
    ("What is QuantNexs Voice AI?", "transcription"),
    ("What is CarePath AI?", "follow-up"),
]

if __name__ == "__main__":
    pipeline = RAGPipeline()
    generate("Reply with the single word OK.")  # warm up the model

    ok = 0
    for question, keyword in CASES:
        r = pipeline.ask(question)
        passed = (not r["refused"]) and keyword in r["answer"].lower()
        ok += passed
        shown = f"(refused: {r['reason']})" if r["refused"] else r["answer"].replace("\n", " ")[:200]
        print(f"{'OK  ' if passed else 'FAIL'} {question}")
        print(f"       -> {shown}")

    print(f"\n{ok}/{len(CASES)} answered correctly")
