# GitHub PR Extractor — Repo scaffold

This is a minimal GitHub repository scaffold you can create locally and push to GitHub. It contains:

- `README.md` — instructions
- `requirements.txt` — Python deps
- `pr_extractor.py` — fetches PR details from GitHub and extracts minimal relevant fields
- `summarizer.py` — calls Ollama HTTP API to convert PR+Jira text into JSON summary
- `indexer.py` — embeds summaries (sentence-transformers) and indexes with FAISS
- `run_demo.sh` — small demo flow
- `.gitignore`
- `Dockerfile` (optional)

Copy the files below into a new repo directory. Then follow the `git` commands at the end of this document to push to GitHub.

---

## `requirements.txt`

```text
requests
PyGithub
jsonschema
sentence-transformers
faiss-cpu
python-dotenv
```

---

## `pr_extractor.py`

```python
#!/usr/bin/env python3
"""
Minimal GitHub PR extractor.

Usage:
  export GITHUB_TOKEN=ghp_...  # or put in .env
  python pr_extractor.py --owner myorg --repo myrepo --pr 123

Outputs JSON to stdout with minimal fields for summarizer.
"""
import os
import argparse
import json
from github import Github
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    raise RuntimeError("Set GITHUB_TOKEN in env or .env file")

g = Github(GITHUB_TOKEN)

KEY_COMMENT_FILTER_WORDS = [
    "root cause", "root-cause", "root_cause", "caused by", "the issue",
    "fix", "resolved", "regression", "bug", "error", "crash", "cause"
]


def select_important_comments(comments, limit=5):
    out = []
    for c in comments:
        body = (c.body or "").lower()
        if any(k in body for k in KEY_COMMENT_FILTER_WORDS):
            out.append(c.body.strip())
        if len(out) >= limit:
            break
    return out


def extract_key_diff_lines(pr, max_lines=6):
    # compact: include changed file names and a few important context lines from the patch
    files = pr.get_files()
    files_changed = []
    important_lines = []
    for f in files:
        files_changed.append(f.filename)
        patch = f.patch or ""
        # naive scan: capture added lines (+) that contain keywords or function defs
        for line in patch.splitlines():
            if line.startswith('+'):
                low = line.lower()
                if any(k in low for k in ['normalize', 'encoding', 'unicode', 'if ', 'return ', 'throw', 'raise', 'test', 'assert']):
                    important_lines.append(line[1:].strip())
            if len(important_lines) >= max_lines:
                break
        if len(important_lines) >= max_lines:
            break
    return files_changed[:20], important_lines


def fetch_pr(owner, repo, pr_number):
    repo_obj = g.get_repo(f"{owner}/{repo}")
    pr = repo_obj.get_pull(pr_number)
    title = pr.title or ""
    body = pr.body or ""
    comments = list(pr.get_issue_comments()) + list(pr.get_review_comments())
    important_comments = select_important_comments(comments, limit=6)
    files_changed, important_diff_lines = extract_key_diff_lines(pr)
    commits = [c.commit.message for c in pr.get_commits()]

    out = {
        "id": f"PR-{pr.number}",
        "title": title,
        "description": (body[:2000] if body else ""),
        "important_comments": important_comments,
        "files_changed": files_changed,
        "important_diff_lines": important_diff_lines,
        "commits": commits[-5:],
        "url": pr.html_url,
    }
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--owner', required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--pr', type=int, required=True)
    args = p.parse_args()
    obj = fetch_pr(args.owner, args.repo, args.pr)
    print(json.dumps(obj, indent=2))
```

---

## `summarizer.py`

```python
#!/usr/bin/env python3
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
```

---

## `indexer.py`

```python
#!/usr/bin/env python3
"""
Simple embedding + FAISS indexer. Keeps everything in memory (POC).
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class SimpleIndex:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.embedder = SentenceTransformer(model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.meta = []

    def add(self, summary_obj):
        text = ' '.join([summary_obj.get('problem',''), summary_obj.get('solution',''), ' '.join(summary_obj.get('keywords',[]))])
        vec = self.embedder.encode(text, convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(vec.reshape(1,-1))
        self.index.add(vec.reshape(1,-1))
        self.meta.append(summary_obj)

    def query(self, query_text, top_k=5):
        q = self.embedder.encode(query_text, convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(q.reshape(1,-1))
        D, I = self.index.search(q.reshape(1,-1), top_k)
        res = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0: continue
            res.append({'score': float(dist), 'meta': self.meta[idx]})
        return res


if __name__ == '__main__':
    # demo: load summaries jsonl and build index
    import sys
    if len(sys.argv) < 2:
        print('Usage: indexer.py summaries.jsonl')
        sys.exit(1)
    path = sys.argv[1]
    idx = SimpleIndex()
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            idx.add(obj)
    print('Indexed', len(idx.meta))
    while True:
        q = input('Query> ')
        if not q: break
        for r in idx.query(q, top_k=5):
            print(r['score'], r['meta']['id'], r['meta']['title'])
```

---

## `run_demo.sh`

```bash
#!/usr/bin/env bash
# demo flow: fetch PR, save, summarize, index
set -e
OWNER=${1:-yourorg}
REPO=${2:-yourrepo}
PR=${3:-1}

python pr_extractor.py --owner $OWNER --repo $REPO --pr $PR > /tmp/pr.json
python summarizer.py /tmp/pr.json > /tmp/summary.json
python -c "import json;print(json.load(open('/tmp/summary.json')))
"
```

---

## `.gitignore`

```text
__pycache__/
.env
*.pyc
/tmp/
```

---

## `Dockerfile` (optional)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
CMD ["bash"]
```

---

## How to create the GitHub repo and push

Run these commands locally:

```bash
mkdir jira-pr-poc
cd jira-pr-poc
# copy the files above into the directory (create with your editor)

git init
git add .
git commit -m "Initial commit: PR extractor + summarizer + indexer"
# create remote repo on GitHub using gh CLI (recommended)
# install GitHub CLI: https://cli.github.com/

gh repo create yourusername/jira-pr-poc --public --source=. --push
# or create the repo on github.com and then:
# git remote add origin git@github.com:yourusername/jira-pr-poc.git
# git push -u origin main
```

---

If you want, I can:
- generate each file as separate downloadable files (zipped), or
- create a single script that bootstraps the repo on your machine (writes files and runs git commands), or
- produce a GitHub Actions workflow to run tests.

Which would you like next?

