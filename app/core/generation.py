"""Answer generation via local Ollama, structured as claim-level citations
(without per-claim citations, verification has nothing precise to check)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import requests


@dataclass
class Claim:
    text: str
    citations: list[str]


@dataclass
class GeneratedAnswer:
    claims: list[Claim]
    raw_model_output: str


SYSTEM_PROMPT = """You are a careful research assistant answering questions \
about academic papers. You will be given a question and numbered excerpts \
from papers. Answer using ONLY information in the excerpts.

Rules:
- Break your answer into individual factual claims (1 sentence each).
- Every claim must cite the chunk_id(s) of the excerpt(s) it is based on.
- If the excerpts don't contain enough information, say so as a claim with \
an empty citations list.
- Do not use outside knowledge. Do not invent chunk_ids that weren't provided.

Respond with ONLY valid JSON, no markdown fences, no commentary:
{"claims": [{"text": "<claim sentence>", "citations": ["<chunk_id>", ...]}]}
"""


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"[{c['chunk_id']}] (paper: {c['source']}, section: {c.get('section', 'N/A')})\n{c['text']}"
        )
    return "\n\n".join(blocks)


def _extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    if not cleaned.startswith("{"):
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
    return json.loads(cleaned)


def _clean_citations(value) -> list[str]:
    """Models sometimes return null or a bare string instead of a list, and
    sometimes repeat an id or keep the [brackets] used in the prompt."""
    if isinstance(value, str):
        value = [value]
    ids = [str(v).strip().strip("[]") for v in value or []]
    return list(dict.fromkeys(i for i in ids if i))


def generate_answer(
    question: str,
    context_chunks: list[dict],
    ollama_base_url: str,
    model: str,
    timeout_s: int,
) -> GeneratedAnswer:
    user_prompt = f"Question: {question}\n\nSource excerpts:\n\n{_format_context(context_chunks)}"

    response = requests.post(
        f"{ollama_base_url}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        },
        timeout=timeout_s,
    )
    response.raise_for_status()
    raw_content = response.json()["message"]["content"]

    try:
        parsed = _extract_json(raw_content)
        claims = [
            Claim(text=c["text"], citations=_clean_citations(c.get("citations")))
            for c in parsed.get("claims", [])
        ]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(
            f"Model did not return valid structured JSON: {e}\nRaw output:\n{raw_content}"
        ) from e

    return GeneratedAnswer(claims=claims, raw_model_output=raw_content)
