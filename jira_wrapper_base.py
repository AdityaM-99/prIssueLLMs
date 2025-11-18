import requests
import json
import time
from jsonschema import validate, ValidationError
from typing import Dict, Any, Optional

# Optional imports for embedding + faiss
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    import faiss
except Exception:
    SentenceTransformer = None
    faiss = None
    np = None

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"  # adjust if needed
MODEL = "llama3.1:8b-instruct"                       # change if you'd like

# Schema we'll enforce
SCHEMA = {
    "type": "object",
    "required": ["id", "type", "title", "problem", "root_cause", "solution", "keywords"],
    "properties": {
        "id": {"type": "string"},
        "type": {"type": "string"},
        "title": {"type": "string"},
        "problem": {"type": "string"},
        "root_cause": {"type": "string"},
        "solution": {"type": "string"},
        "keywords": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 0,
            "maxItems": 10
        }
    },
    "additionalProperties": False
}

# Core prompt builder (with optional few-shot example)
FEW_SHOT_EXAMPLE = """
Example:
INPUT:
ID: SAMPLE-1
TYPE: jira
Text: User cannot apply discount when product has unicode characters. Error shown in logs.

OUTPUT:
{
  "id": "SAMPLE-1",
  "type": "jira",
  "title": "Discount application fails with unicode",
  "problem": "Applying a discount with unicode characters throws an error.",
  "root_cause": "The discount parser does not support unicode input.",
  "solution": "Normalize discount strings and add unicode handling.",
  "keywords": ["discount", "unicode", "parser", "error"]
}
"""

BASE_PROMPT_TEMPLATE = """
You are a concise, deterministic summarizer.

Your task:
Convert the user's input (JIRA description + PR summary/diff/comments + user notes)
into EXACTLY one valid JSON object.

RULES:
- Output ONLY the JSON object.
- No explanations, no markdown, no code fences.
- Keep sentences short and factual.
- If any field is missing, return an empty string or empty list.

The JSON must match this exact schema:

{{
  "id": "",
  "type": "",
  "title": "",
  "problem": "",
  "root_cause": "",
  "solution": "",
  "keywords": []
}}

Field guidelines:
- "problem": 1–2 sentences.
- "root_cause": 1 sentence (best guess allowed).
- "solution": 1–3 sentences.
- "keywords": 3–6 lowercase single-word tokens.

Now return ONLY the JSON.

INPUT:
ID: {id_line}
TYPE: {type_line}
Text:
{text}
"""

def build_prompt(id_line: str, type_line: str, text: str, few_shot: bool = True) -> str:
    body = FEW_SHOT_EXAMPLE + "\n\n" + BASE_PROMPT_TEMPLATE if few_shot else BASE_PROMPT_TEMPLATE
    return body.format(id_line=id_line, type_line=type_line, text=text)

# Call Ollama HTTP API (simple wrapper)
def call_ollama(prompt: str, model: str = MODEL, temperature: float = 0.05, max_tokens: int = 512, timeout: int = 30) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    # try common response shapes
    text = None
    if isinstance(data, dict):
        text = data.get("response") or data.get("text") or data.get("output")
        if not text:
            choices = data.get("choices") or data.get("responses")
            if choices and isinstance(choices, list):
                maybe = choices[0]
                if isinstance(maybe, dict):
                    text = maybe.get("text") or maybe.get("content")
                else:
                    text = str(maybe)
    if not text:
        text = json.dumps(data)
    return text

# Robust JSON extraction (tries direct parse then first {...})
def extract_json_from_text(text: str) -> Dict[str, Any]:
    text = text.strip()
    # direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # find first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except Exception:
            pass
    raise ValueError("Could not parse JSON from model output. Raw output:\n" + text[:2000])

# Validate against schema
def validate_summary(obj: Dict[str, Any]) -> None:
    validate(instance=obj, schema=SCHEMA)

# Main summarizer: builds prompt, retries, validates
def summarise_jira_pr(id_line: str, type_line: str, text: str, few_shot: bool = True, retries: int = 3) -> Dict[str, Any]:
    prompt = build_prompt(id_line, type_line, text, few_shot=few_shot)
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            raw = call_ollama(prompt, temperature=0.05, max_tokens=500, timeout=30)
            obj = extract_json_from_text(raw)
            validate_summary(obj)
            # Normalize keywords if necessary
            if not isinstance(obj.get("keywords", []), list):
                obj["keywords"] = []
            return obj
        except Exception as e:
            last_err = e
            # On parse/validation failure, do one gentle repair attempt:
            # Ask the model to output only the JSON and supply its previous raw output
            prompt = (
                "The previous response was invalid JSON. Return ONLY the corrected JSON object that matches the schema.\n\n"
                "Previous output:\n" + (raw if 'raw' in locals() else "<none>") + "\n\n"
                + build_prompt(id_line, type_line, text, few_shot=False)
            )
            time.sleep(0.4)
    # If all retries failed, raise last error with helpful info
    raise RuntimeError("Failed to summarize/validate after retries") from last_err

# -----------------------
# Minimal embedding + FAISS helpers (optional)
# -----------------------
class SimpleFaissIndex:
    def __init__(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers and faiss-cpu required for embeddings/indexing")
        self.embedder = SentenceTransformer(embed_model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self.vects = None
        self.meta = []
        self.index = faiss.IndexFlatIP(self.dim)  # use inner product on normalized vectors

    def add(self, summary_obj: Dict[str, Any]):
        text = " ".join([
            summary_obj.get("problem",""),
            summary_obj.get("solution",""),
            " ".join(summary_obj.get("keywords",[]))
        ])
        vec = self.embedder.encode(text, convert_to_numpy=True).astype("float32")
        if self.vects is None:
            self.vects = vec.reshape(1, -1)
            faiss.normalize_L2(self.vects)
            self.index.add(self.vects)
        else:
            vec = vec.reshape(1, -1)
            faiss.normalize_L2(vec)
            self.index.add(vec)
            self.vects = np.vstack([self.vects, vec])
        self.meta.append(summary_obj)

    def query(self, query_text: str, top_k: int = 5):
        q = self.embedder.encode(query_text, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q)
        D, I = self.index.search(q.reshape(1,-1), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            results.append({"score": float(score), "meta": self.meta[idx]})
        return results

# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    sample_text = (
        "User reports checkout 500 when coupon contains unicode. "
        "Stacktrace shows decode error. PR: normalize coupon encoding, add tests, update parser."
    )
    try:
        summary = summarise_jira_pr("PROJ-999", "jira", sample_text, few_shot=True)
        print("Parsed summary:")
        print(json.dumps(summary, indent=2))
    except Exception as e:
        print("Failed:", e)
