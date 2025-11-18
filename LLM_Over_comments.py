import math, json, requests, textwrap
from typing import List

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "llama3.1:8b-instruct"
TEMPERATURE = 0.05
MAX_TOKENS = 400

def call_ollama(prompt: str, model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, timeout=60):
    payload = {"model": model, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    # attempt to extract text safely:
    text = j.get("response") or j.get("text") or j.get("output")
    if not text:
        choices = j.get("choices") or j.get("responses")
        if choices and isinstance(choices, list):
            first = choices[0]
            if isinstance(first, dict):
                text = first.get("text") or first.get("content")
            else:
                text = str(first)
    if text is None:
        text = json.dumps(j)
    return text

def chunk_text(text: str, max_chars: int = 3000) -> List[str]:
    # naive chunker: split by paragraphs and join until max_chars
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = []
    cur_len = 0
    for p in paras:
        if cur_len + len(p) + 2 > max_chars:
            if cur:
                chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks

def make_chunk_prompt(pr_context: str, chunk_comments: str, chunk_id: int) -> str:
    return f"""You are a concise technical summarizer.

INPUT: PR/JIRA context:
{pr_context}

CHUNK_COMMENTS:
{chunk_comments}

TASK: From these comments, extract only the technically relevant points that help explain the problem, root cause, or solution.

Return ONLY JSON with fields:
{{
  "chunk_id": "chunk-{chunk_id}",
  "relevant": true|false,
  "reason": "one short sentence why",
  "comment_summary": "",
  "highlights": [],
  "snippets": []
}}
"""

def make_merge_prompt(pr_context: str, chunk_jsons: List[dict]) -> str:
    arr_text = "\n".join(json.dumps(c) for c in chunk_jsons)
    return f"""You are a concise technical summarizer.

INPUT: PR/JIRA context:
{pr_context}

CHUNK_SUMMARIES:
{arr_text}

TASK: Merge the chunk summaries into a single JSON object that captures commentary signal for problem/root cause/solution.

Return ONLY JSON:
{{
  "comment_summary": "",
  "highlights": [],
  "relevant_snippets": []
}}
"""

def robust_parse_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        s = text.find("{"); e = text.rfind("}")
        if s!=-1 and e!=-1 and e>s:
            try:
                return json.loads(text[s:e+1])
            except Exception:
                pass
    raise ValueError("Could not parse JSON from model output: " + text[:1000])

def summarize_comments_hierarchical(pr_context: str, all_comments_text: str, chunk_chars: int = 3000):
    # chunk
    chunks = chunk_text(all_comments_text, max_chars=chunk_chars)
    chunk_summaries = []
    for i, ch in enumerate(chunks):
        prompt = make_chunk_prompt(pr_context, ch, i)
        raw = call_ollama(prompt)
        parsed = robust_parse_json(raw)
        chunk_summaries.append(parsed)
    # filter only relevant chunk summaries
    relevant_chunks = [c for c in chunk_summaries if c.get("relevant") is True]
    # if none marked relevant, include top 2 chunk summaries anyway
    if not relevant_chunks:
        relevant_chunks = chunk_summaries[:2] if chunk_summaries else []
    # merge
    merge_prompt = make_merge_prompt(pr_context, relevant_chunks)
    raw_merge = call_ollama(merge_prompt, max_tokens=500)
    merged = robust_parse_json(raw_merge)
    # attach the snippets for traceability
    merged["source_chunks"] = relevant_chunks
    return merged

# Example usage:
if __name__ == "__main__":
    pr_ctx = "Checkout fails with 500 when coupon contains unicode; stacktrace shows decode error in CouponParser."
    concatenated_comments = """I think root cause is ASCII decode in parser. We should add unicode normalization.
Any update?
We added a fallback in PR that normalizes the coupon and adds tests. See commit abc123.
Reproducer: run with coupon '价格优惠' and you'll see the error.
LGTM
"""
    out = summarize_comments_hierarchical(pr_ctx, concatenated_comments)
    print(json.dumps(out, indent=2))
