import json
import re

from rag import huggingFaceHub


def _build_judge_prompt(query: str, context: str, answer: str, rubric: str) -> str:
    return f"""You are an impartial evaluator for a Jainism RAG chatbot.

Question:
{query}

Retrieved context:
{context}

Model answer:
{answer}

Rubric:
{rubric}

Score the answer from 1 to 5:
1 = completely wrong or ungrounded
2 = mostly wrong or ignores context
3 = partially correct but incomplete
4 = mostly correct and grounded in context
5 = fully correct, complete, and grounded in context

Respond with JSON only in this exact shape:
{{"score": <integer 1-5>, "reason": "<short explanation>"}}
"""


def _parse_judge_response(response: str) -> tuple[int, str]:
    try:
        payload = json.loads(response)
        score = int(payload["score"])
        reason = str(payload.get("reason", ""))
        if 1 <= score <= 5:
            return score, reason
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass

    match = re.search(r'"score"\s*:\s*([1-5])', response)
    if match:
        return int(match.group(1)), response.strip()

    raise ValueError(f"Could not parse LLM judge response: {response[:200]}")


def llm_judge_score(query: str, context: str, answer: str, rubric: str) -> tuple[int, str]:
    prompt = _build_judge_prompt(query, context, answer, rubric)
    response = huggingFaceHub(prompt)
    if not response:
        raise ValueError("LLM judge returned an empty response")
    return _parse_judge_response(response)
