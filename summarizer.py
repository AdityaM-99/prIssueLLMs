"""
Minimal summarizer wrapper that calls Ollama's HTTP API and validates JSON.
"""
import os
import requests
import json
from jsonschema import validate
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434/api/generate')
MODEL = os.getenv('OLLAMA_MODEL', 'llama3.1:8b-instruct')

SCHEMA = {
    "type": "object",
    "required": ["id","type","title","problem","root_cause","solution","keywords"],
    "properties": {
        "id": {"type":"string"},
        "type": {"type":"string"},
        "title": {"type":"string"},
        "problem": {"type":"string"},
        "root_cause": {"type":"string"},
        "solution": {"type":"string"},
        "keywords": {"type":"array"}
    },
    "additionalProperties": False
}

BASE_PROMPT = '''You are a concise, deterministic summarizer.

Your task: Convert the input (PR or JIRA text) into EXACTLY one valid JSON object.
Return ONLY the JSON object. No commentary.

The JSON must match this schema:
{id,type,title,problem,root_cause,solution,keywords}

Keywords: 3-6 lowercase single-word tokens.

INPUT:
{payload}
'''


def call_ollama(payload_text, model=MODEL, temperature=0.05, max_tokens=400, timeout=30):
    prompt = BASE_PROMPT.format(payload=payload_text)
    data = {"model": model, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    r = requests.post(OLLAMA_URL, json=data, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    # try common fields
    text = j.get('response') or j.get('text') or j.get('output')
    if not text:
        choices = j.get('choices') or j.get('responses')
        if choices:
            first = choices[0]
            if isinstance(first, dict):
                text = first.get('text') or first.get('content')
            else:
                text = str(first)
    if not text:
        text = json.dumps(j)
    return text


def extract_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        s = text.find('{')
        e = text.rfind('}')
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except Exception:
                pass
    raise ValueError('Could not parse JSON')


def summarize_payload(obj):
    # obj: dict produced by pr_extractor or jira payload
    combined = []
    for k in ['title','description','important_comments','important_diff_lines','commits']:
        v = obj.get(k)
        if isinstance(v, list):
            combined.append('\n'.join(v))
        elif v:
            combined.append(str(v))
    payload_text = '\n\n'.join(combined)
    raw = call_ollama(payload_text)
    j = extract_json(raw)
    validate(instance=j, schema=SCHEMA)
    return j


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: summarizer.py path/to/pr.json')
        sys.exit(1)
    path = sys.argv[1]
    with open(path) as f:
        obj = json.load(f)
    print(json.dumps(summarize_payload(obj), indent=2))