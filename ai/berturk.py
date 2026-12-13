"""BERTurk ince ayar (fine-tuning) deneyleri - Apple Silicon (MPS), CUDA veya CPU.

Kullanım:  python berturk.py            (tam deney, M2 Pro'da ~20-30 dk)
           python berturk.py --quick    (hızlı deneme, ~3 dk)
Çıktı: results/berturk.json
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = os.environ.get("BERT_MODEL", "dbmdz/bert-base-turkish-cased")
DOMAINS = ["urun", "humir", "tweet"]
SEED = 42


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load(domain, split, limit=None):
    df = pd.read_csv(f"data/{domain}_{split}.csv").dropna()
    if limit:
        df = df.sample(min(limit, len(df)), random_state=SEED)
    return df.text.astype(str).tolist(), df.label.values


def batches(tok, X, y, bs, shuffle, max_len):
    idx = list(range(len(X)))
    def collate(ix):
        enc = tok([X[i] for i in ix], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([int(y[i]) for i in ix])
        return enc
    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, tok, X, y, dev, max_len, bs=64):
    model.eval(); preds = []
    t0 = time.time()
    for b in batches(tok, X, y, bs, False, max_len):
        b = {k: v.to(dev) for k, v in b.items()}
        preds.append(model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).cpu())
    p = torch.cat(preds).numpy()
    return p, 1000 * (time.time() - t0) / len(X)


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "f1_neg": f1_score(y, p, pos_label=0), "f1_pos": f1_score(y, p, pos_label=1),
            "cm": confusion_matrix(y, p).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="results/berturk.json")
    ap.add_argument("--name", default="BERTurk")
    args = ap.parse_args()
    lim_tr, lim_te = (800, 300) if args.quick else (None, None)
    epochs = 1 if args.quick else args.epochs

    dev = device(); print("Cihaz:", dev)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tests = {d: load(d, "test", lim_te) for d in DOMAINS}
    out = {"model": MODEL, "device": str(dev), "epochs": epochs, "max_len": args.max_len,
           "batch_size": args.bs, "lr": 2e-5, "quick": args.quick, "in_domain": [], "cross_domain": []}

    for src in DOMAINS:
        set_seed(SEED)
        Xtr, ytr = load(src, "train", lim_tr)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)
        # dengesiz sınıflar için ağırlıklı kayıp
        w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float).to(dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        dl = batches(tok, Xtr, ytr, args.bs, True, args.max_len)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * len(dl) * epochs), len(dl) * epochs)
        t0 = time.time()
        for ep in range(epochs):
            model.train(); tot = 0
            for i, b in enumerate(dl):
                b = {k: v.to(dev) for k, v in b.items()}
                labels = b.pop("labels")
                loss = loss_fn(model(**b).logits, labels)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(); tot += loss.item()
                if i % 100 == 0:
                    print(f"[{src}] epoch {ep+1}/{epochs} adım {i}/{len(dl)} kayıp={loss.item():.4f}"
                          f" ({time.time()-t0:.0f} sn)", flush=True)
        train_sec = time.time() - t0
        out["train_loss_last_epoch"] = out.get("train_loss_last_epoch", {}) | {src: tot / len(dl)}
        for tgt in DOMAINS:
            Xte, yte = tests[tgt]
            p, ms = predict(model, tok, Xte, yte, dev, args.max_len)
            r = {"egitim": src, "test": tgt, **metrics(yte, p)}
            out["cross_domain"].append(r)
            if tgt == src:
                out["in_domain"].append({"alan": src, "model": args.name, **metrics(yte, p), "preds": p.tolist(),
                                         "egitim_sn": train_sec, "tahmin_ms_ornek": ms,
                                         "n_train": len(ytr), "n_test": len(yte)})
            print(f"  {src} -> {tgt}: acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f}")
        os.makedirs("results", exist_ok=True)
        json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
        del model; torch.mps.empty_cache() if dev.type == "mps" else None
    print("\nBitti!", args.out)


if __name__ == "__main__":
    main()
