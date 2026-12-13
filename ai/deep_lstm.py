"""Sıfırdan eğitilen derin öğrenme modeli: BiLSTM (önceden eğitilmiş dil modeli YOK).

Amaç: "derin öğrenme tek başına mı, yoksa ön-eğitim mi fark yaratıyor?" sorusunu cevaplamak.
Mimari: kelime gömme (128) -> çift yönlü LSTM (2x128) -> maks-havuzlama -> dropout -> doğrusal katman.
Alan içi + alanlar arası değerlendirme, results/bilstm.json (klasik/BERTurk ile aynı biçim).
"""
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from classical import tr_lower

DOMAINS = ["urun", "humir", "tweet"]
SEED, MAX_LEN, VOCAB, EPOCHS, BS = 42, 128, 30_000, 5, 64
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def tokenize(s):
    return re.findall(r"\w+|[^\w\s]", tr_lower(s))


def load(domain, split):
    df = pd.read_csv(f"data/{domain}_{split}.csv").dropna()
    return [tokenize(t) for t in df.text.astype(str)], df.label.values


def encode(tokens, vocab):
    ids = np.zeros((len(tokens), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(tokens):
        x = [vocab.get(w, 1) for w in t[:MAX_LEN]]
        ids[i, :len(x)] = x
    return torch.tensor(ids)


class BiLSTM(nn.Module):
    def __init__(self, n_vocab):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e4).max(1).values  # dolgu (padding) hariç maks-havuz
        return self.fc(self.drop(h))


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "f1_neg": f1_score(y, p, pos_label=0), "f1_pos": f1_score(y, p, pos_label=1),
            "cm": confusion_matrix(y, p).tolist()}


@torch.no_grad()
def predict(model, X):
    model.eval(); out = []
    for i in range(0, len(X), 256):
        out.append(model(X[i:i + 256].to(DEV)).argmax(-1).cpu())
    return torch.cat(out).numpy()


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    tests = {d: load(d, "test") for d in DOMAINS}
    res = {"model": "BiLSTM", "device": str(DEV), "epochs": EPOCHS, "in_domain": [], "cross_domain": []}
    for src in DOMAINS:
        Xtr_t, ytr = load(src, "train")
        cnt = Counter(w for t in Xtr_t for w in t)
        vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(VOCAB))}  # 0=dolgu, 1=bilinmeyen
        Xtr = encode(Xtr_t, vocab); Ytr = torch.tensor(ytr)
        model = BiLSTM(len(vocab) + 2).to(DEV)
        w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float, device=DEV)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        t0 = time.time()
        for ep in range(EPOCHS):
            model.train(); perm = torch.randperm(len(Xtr)); tot = 0
            for i in range(0, len(perm), BS):
                ix = perm[i:i + BS]
                loss = loss_fn(model(Xtr[ix].to(DEV)), Ytr[ix].to(DEV))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                tot += loss.item()
            print(f"[{src}] epoch {ep+1} kayıp={tot / (len(perm) / BS):.4f} ({time.time()-t0:.0f} sn)", flush=True)
        train_sec = time.time() - t0
        for tgt in DOMAINS:
            Xte_t, yte = tests[tgt]; Xte = encode(Xte_t, vocab)
            t1 = time.time(); p = predict(model, Xte); ms = 1000 * (time.time() - t1) / len(yte)
            r = metrics(yte, p)
            res["cross_domain"].append({"egitim": src, "test": tgt, **r})
            if src == tgt:
                res["in_domain"].append({"alan": src, "model": "BiLSTM", **r, "preds": p.tolist(),
                                         "egitim_sn": train_sec, "tahmin_ms_ornek": ms,
                                         "n_train": len(ytr), "n_test": len(yte)})
            print(f"  {src}->{tgt}: acc={r['accuracy']:.4f} mF1={r['macro_f1']:.4f}")
    json.dump(res, open("results/bilstm.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
