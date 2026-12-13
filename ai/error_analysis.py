"""Hata analizi: modeller hangi dil olgularında zorlanıyor?

Test örnekleri basit kurallarla etiketlenir (birden fazlası olabilir):
  olumsuzlama : "değil", "yok", "hiç" veya fiilde olumsuzluk eki (-me/-ma: -medi, -maz, -meyen, -mıyor ...)
  zıtlık      : "ama", "fakat", "ancak", "lakin", "yalnız" (karışık duygu sinyali)
  kısa        : 5 kelimeden kısa
Her grup için LR ve BERTurk'ün hata oranı hesaplanır; iki modelin de yanıldığı örneklerden seçmeler yazılır.
Çıktı: results/error_analysis.json, outputs/tables/hata.tex
"""
import json
import re

import numpy as np
import pandas as pd

DOMAINS = ["urun", "humir", "tweet"]
NEG = re.compile(r"\b(değil|yok|hiç|hiçbir|asla)\b|\w{2,}(m[ae]d[ıiuü]|m[ae]z|m[ae]y[ae]n|m[ıiuü]yor|m[ae]m[ıi]ş|m[ae]s[ıi]n)\b",
                 re.IGNORECASE)
CONTRAST = re.compile(r"\b(ama|fakat|ancak|lakin|yalnız|rağmen)\b", re.IGNORECASE)


def tags(t):
    out = []
    if NEG.search(t):
        out.append("olumsuzlama")
    if CONTRAST.search(t):
        out.append("zıtlık")
    if len(t.split()) < 5:
        out.append("kısa")
    return out


def main():
    lr = json.load(open("results/lr_subset_preds.json"))
    bt = {r["alan"]: r["preds"] for r in json.load(open("results/berturk.json"))["in_domain"]}
    rows = []
    for d in DOMAINS:
        te = pd.read_csv(f"data/{d}_test.csv").dropna().reset_index(drop=True)
        for i, (t, y) in enumerate(zip(te.text.astype(str), te.label)):
            rows.append({"alan": d, "text": t, "y": int(y), "lr": int(lr[d][i]), "bert": int(bt[d][i]), "tags": tags(t)})
    df = pd.DataFrame(rows)
    df["lr_err"] = df.lr != df.y
    df["bert_err"] = df.bert != df.y
    groups = {"tümü": np.ones(len(df), bool)}
    for g in ["olumsuzlama", "zıtlık", "kısa"]:
        groups[g] = df.tags.map(lambda ts: g in ts).values
    groups["olumsuzlama yok"] = ~groups["olumsuzlama"]
    stats = []
    for g, mask in groups.items():
        s = df[mask]
        stats.append({"grup": g, "n": int(mask.sum()), "lr_hata": float(s.lr_err.mean()), "bert_hata": float(s.bert_err.mean())})
    both = df[df.lr_err & df.bert_err]
    only_lr = df[df.lr_err & ~df.bert_err]
    ex = {
        "ikisi_de_yanlis": both.sample(min(12, len(both)), random_state=1)[["alan", "text", "y", "tags"]].to_dict("records"),
        "lr_yanlis_bert_dogru": only_lr.sample(min(12, len(only_lr)), random_state=1)[["alan", "text", "y", "tags"]].to_dict("records"),
        "sayilar": {"ikisi_de_yanlis": len(both), "sadece_lr_yanlis": len(only_lr),
                    "sadece_bert_yanlis": int((~df.lr_err & df.bert_err).sum()), "toplam": len(df)},
    }
    json.dump({"gruplar": stats, "ornekler": ex}, open("results/error_analysis.json", "w"), ensure_ascii=False, indent=1)
    with open("outputs/tables/hata.tex", "w") as f:
        for s in stats:
            f.write(f"{s['grup'].capitalize()} & {s['n']:,}".replace(",", ".") +
                    f" & \\%{100*s['lr_hata']:.1f} & \\%{100*s['bert_hata']:.1f} \\\\\n".replace(".", ","))
    print(pd.DataFrame(stats)); print(ex["sayilar"])


if __name__ == "__main__":
    main()
