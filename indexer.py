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