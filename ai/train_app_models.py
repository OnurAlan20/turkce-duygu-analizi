"""Uygulama (arayüz) için modelleri, ÜÇ ALANIN EĞİTİM VERİSİ BİRLEŞTİRİLEREK eğitir ve kaydeder.

Bu aynı zamanda ek bir deneydir: "karma eğitim" alan kaymasını ne kadar azaltıyor?
  python train_app_models.py lr        -> models/lr.joblib            (saniyeler)
  python train_app_models.py berturk   -> models/berturk/  (M2 Pro'da ~15 dk, 1 epoch)
Sonuçlar: results/karma.json
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from classical import DOMAINS, Features, evaluate, models, tr_lower

os.makedirs("models", exist_ok=True)


def load_all(split):
    return {d: pd.read_csv(f"data/{d}_{split}.csv").dropna() for d in DOMAINS}


def save_result(key, rows):
    path = "results/karma.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[key] = rows
    json.dump(res, open(path, "w"), ensure_ascii=False, indent=1)


def train_lr():
    tr = pd.concat(load_all("train").values())
    te = load_all("test")
    f = Features("kelime+karakter")
    t0 = time.time()
    A = f.fit_transform(tr.text.map(tr_lower).tolist())
    m = models()["Lojistik Regresyon"]; m.fit(A, tr.label.values)
    sec = time.time() - t0
    joblib.dump({"features": f, "model": m}, "models/lr.joblib", compress=3)
    rows = []
    for d, df in te.items():
        p = m.predict(f.transform(df.text.map(tr_lower).tolist()))
        r = {"alan": d, "model": "LR (karma)", **evaluate(df.label.values, p), "egitim_sn": sec}
        rows.append(r); print(d, f"mF1={r['macro_f1']:.4f}")
    save_result("lr", rows)
    # alan içi LR tahminleri (LLM alt kümesinde adil karşılaştırma için)
    preds = {}
    for d in DOMAINS:
        a = load_all("train")[d]; b = te[d]
        f2 = Features("kelime+karakter"); m2 = models()["Lojistik Regresyon"]
        m2.fit(f2.fit_transform(a.text.map(tr_lower).tolist()), a.label.values)
        preds[d] = m2.predict(f2.transform(b.text.map(tr_lower).tolist())).tolist()
    json.dump(preds, open("results/lr_subset_preds.json", "w"))


def train_berturk():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    import berturk as B
    B.set_seed(B.SEED); dev = B.device()
    tok = AutoTokenizer.from_pretrained(B.MODEL)
    tr = pd.concat(load_all("train").values()).sample(frac=1, random_state=B.SEED)
    X, y = tr.text.astype(str).tolist(), tr.label.values
    model = AutoModelForSequenceClassification.from_pretrained(
        B.MODEL, num_labels=2, id2label={0: "negatif", 1: "pozitif"}, label2id={"negatif": 0, "pozitif": 1}).to(dev)
    w = torch.tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float).to(dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    dl = B.batches(tok, X, y, 16, True, 128)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * len(dl)), len(dl))
    t0 = time.time(); model.train()
    for i, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}; labels = b.pop("labels")
        loss = loss_fn(model(**b).logits, labels)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
        if i % 100 == 0:
            print(f"karma adım {i}/{len(dl)} kayıp={loss.item():.4f} ({time.time()-t0:.0f} sn)", flush=True)
    sec = time.time() - t0
    model.save_pretrained("models/berturk"); tok.save_pretrained("models/berturk")
    rows = []
    for d in DOMAINS:
        Xte, yte = B.load(d, "test")
        p, ms = B.predict(model, tok, Xte, yte, dev, 128)
        r = {"alan": d, "model": "BERTurk (karma)", **B.metrics(yte, p), "egitim_sn": sec, "tahmin_ms_ornek": ms}
        rows.append(r); print(d, f"mF1={r['macro_f1']:.4f}")
    save_result("berturk", rows)


if __name__ == "__main__":
    which = sys.argv[1:] or ["lr"]
    if "lr" in which:
        train_lr()
    if "berturk" in which:
        train_berturk()
