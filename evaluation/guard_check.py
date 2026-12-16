from evaluation.calibrate_threshold import OFF_TOPIC, ON_TOPIC_BUT_ABSENT
from src.llm import generate
from src.rag_pipeline import RAGPipeline

if __name__ == "__main__":
    pipeline = RAGPipeline()
    generate("Reply with the single word OK.")  # warm up the model so loading time is not counted

    cases = [("ABSENT", q) for q in ON_TOPIC_BUT_ABSENT] + [("OFF", q) for q in OFF_TOPIC]
    wrong = 0
    for label, question in cases:
        r = pipeline.ask(question)
        if r["refused"]:
            shown = f"refused ({r['reason']}, gate score {r['retrieved'][0]['gate_score']:.2f})"
        else:
            wrong += 1
            shown = "ANSWERED: " + r["answer"].replace("\n", " ")[:200]
        print(f"{'OK  ' if r['refused'] else 'FAIL'} [{label:6}] {question}")
        print(f"       -> {shown}")

    print(f"\n{len(cases) - wrong}/{len(cases)} correctly refused")
