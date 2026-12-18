"""Closed-book baseline (rung C0): the answer model with no corpus at all. On a public corpus it
measures how much the model already knows, which neither system should get credit for."""
from common.prompts import parse_answer
from common.records import AnswerRecord

SYSTEM = ("Answer the user's question from your own knowledge. Reply with JSON exactly in this form: "
          '{"answer": <answer>, "citations": []}. If you do not know, reply with exactly: '
          "INSUFFICIENT_EVIDENCE")


def build(cfg, rung, ledger):
    pass


def sync(changes, cfg, rung, ledger):
    pass


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    model = cfg["models"]["answer"]
    res = llm.converse(model, [{"role": "user", "content": [{"text": question.question}]}],
                       system=[{"text": SYSTEM}], purpose=f"closedbook:{question.id}")
    answer, _, abstained = parse_answer(res.text)
    return AnswerRecord(question_id=question.id, system="closedbook", rung=rung, split=question.split,
                        answer=answer, citations=[], abstained=abstained, llm_calls=1, tool_calls=0,
                        input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                        cost_usd=res.cost_usd, latency_s=res.latency_s, model=model,
                        cache_read_tokens=res.cache_read_tokens, cache_write_tokens=res.cache_write_tokens)
