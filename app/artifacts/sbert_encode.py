import numpy as np
from sklearn.preprocessing import normalize

def encode_docs(sbert, texts, chunk_words=150, max_chunks=6):
    chunks, owner = [], []
    for i, t in enumerate(texts):
        w = t.split()
        parts = [' '.join(w[j:j + chunk_words]) for j in range(0, len(w), chunk_words)][:max_chunks] or ['']
        chunks += parts
        owner += [i] * len(parts)
    E = sbert.encode(chunks, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    out = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
    np.add.at(out, owner, E)
    return normalize(out)
