"""Klasik makine öğrenmesi deneyleri (TF-IDF + NB / LR / SVM / RF).

Deneyler:
  1) Alan içi: her alanda 4 model x 2 öznitelik (kelime, kelime+karakter)
  2) Alanlar arası: en iyi klasik model ile her alanda eğit -> her alanda test et
  3) Öğrenme eğrisi: eğitim boyutunun etkisi (humir, tweet)
Çıktılar results/ altına JSON/CSV olarak yazılır.
"""
import json
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
DOMAINS = ["urun", "humir", "tweet"]


def tr_lower(s: str) -> str:
    """Türkçeye uygun küçük harf dönüşümü (I->ı, İ->i) ve basit temizlik."""
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = re.sub(r"https?://\S+|www\.\S+", " url ", s)
    s = re.sub(r"@\w+", " kullanici ", s)
    s = re.sub(r"\d+", " 0 ", s)
    return re.sub(r"\s+", " ", s).strip()


def load(domain, split):
    df = pd.read_csv(f"data/{domain}_{split}.csv").dropna()
    return df.text.map(tr_lower).tolist(), df.label.values


class Features:
    def __init__(self, kind):
        self.kind = kind
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                    max_features=150_000, sublinear_tf=True)

    def fit_transform(self, X):
        w = self.word.fit_transform(X)
        return hstack([w, self.char.fit_transform(X)]).tocsr() if self.kind == "kelime+karakter" else w

    def transform(self, X):
        w = self.word.transform(X)
        return hstack([w, self.char.transform(X)]).tocsr() if self.kind == "kelime+karakter" else w


def models():
    return {
        "Naive Bayes": MultinomialNB(alpha=0.3),
        "Lojistik Regresyon": LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
        "Lineer SVM": LinearSVC(C=0.5, class_weight="balanced"),
        "Rastgele Orman": RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced",
                                                 random_state=SEED),
    }


def evaluate(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "f1_neg": f1_score(y, p, pos_label=0), "f1_pos": f1_score(y, p, pos_label=1),
            "cm": confusion_matrix(y, p).tolist()}


def in_domain():
    rows = []
    for d in DOMAINS:
        Xtr, ytr = load(d, "train")
        Xte, yte = load(d, "test")
        for feat in ["kelime", "kelime+karakter"]:
            f = Features(feat)
            t0 = time.time(); A = f.fit_transform(Xtr); t_feat = time.time() - t0
            B = f.transform(Xte)
            for name, m in models().items():
                t0 = time.time(); m.fit(A, ytr); t_fit = time.time() - t0
                t0 = time.time(); p = m.predict(B); t_pred = time.time() - t0
                r = {"alan": d, "oznitelik": feat, "model": name, **evaluate(yte, p),
                     "egitim_sn": t_fit + t_feat, "tahmin_ms_ornek": 1000 * t_pred / len(yte),
                     "n_train": len(ytr), "n_test": len(yte)}
                rows.append(r)
                print(f"{d:6s} {feat:16s} {name:20s} acc={r['accuracy']:.4f} mF1={r['macro_f1']:.4f} "
                      f"t={r['egitim_sn']:.1f}s")
    return rows


def cross_domain(best_model, best_feat):
    rows = []
    for src in DOMAINS:
        Xtr, ytr = load(src, "train")
        f = Features(best_feat); A = f.fit_transform(Xtr)
        m = models()[best_model]; m.fit(A, ytr)
        for tgt in DOMAINS:
            Xte, yte = load(tgt, "test")
            r = evaluate(yte, m.predict(f.transform(Xte)))
            rows.append({"egitim": src, "test": tgt, "model": best_model, **r})
            print(f"cross {src}->{tgt}: mF1={r['macro_f1']:.4f}")
    return rows


def learning_curve(best_model, best_feat):
    rows = []
    for d in ["humir", "tweet"]:
        Xtr, ytr = load(d, "train"); Xte, yte = load(d, "test")
        rng = np.random.RandomState(SEED); idx = rng.permutation(len(ytr))
        for n in [500, 1000, 2000, 5000, len(ytr)]:
            sel = idx[:n]
            f = Features(best_feat); A = f.fit_transform([Xtr[i] for i in sel])
            m = models()[best_model]; m.fit(A, ytr[sel])
            r = evaluate(yte, m.predict(f.transform(Xte)))
            rows.append({"alan": d, "n_train": n, "macro_f1": r["macro_f1"], "accuracy": r["accuracy"]})
            print(f"lc {d} n={n}: mF1={r['macro_f1']:.4f}")
    return rows


if __name__ == "__main__":
    ind = in_domain()
    df = pd.DataFrame(ind)
    df.drop(columns="cm").to_csv("results/classical_in_domain.csv", index=False)
    # alanlar ortalamasında en iyi kombinasyon
    best = df.groupby(["model", "oznitelik"]).macro_f1.mean().idxmax()
    print("En iyi klasik kombinasyon:", best)
    cross = cross_domain(*best)
    lc = learning_curve(*best)
    json.dump({"in_domain": ind, "best": list(best), "cross_domain": cross, "learning_curve": lc},
              open("results/classical.json", "w"), ensure_ascii=False, indent=1)
