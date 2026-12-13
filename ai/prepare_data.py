"""Veri hazırlama: winvoker/turkish-sentiment-analysis-dataset -> alan bazlı ikili (pozitif/negatif) CSV'ler.

Alanlar:
  urun   : e-ticaret ürün yorumları (urun_yorumlari) - dengesiz (~%94 pozitif)
  humir  : film ve otel yorumları (HUMIR) - dengeli
  tweet  : Türkçe tweet'ler (tweet-pn) - gürültülü, kısa
Her alan için eğitim en fazla 10.000, test en fazla 3.000 örnekle sınırlanır (tabakalı, seed=42),
böylece aynı bölmeler hem klasik modellerde hem BERTurk'te kullanılır.
"""
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
MAX_TRAIN, MAX_TEST = 10_000, 3_000
DOMAINS = {"urun": "urun_yorumlari", "humir": "HUMIR", "tweet": "tweet-pn"}


def cap(df, n):
    if len(df) <= n:
        return df.sample(frac=1, random_state=SEED)
    sub, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=SEED)
    return sub


def main():
    ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset")
    tr, te = ds["train"].to_pandas(), ds["test"].to_pandas()
    stats = []
    for short, src in DOMAINS.items():
        out = {}
        for name, df, n in [("train", tr, MAX_TRAIN), ("test", te, MAX_TEST)]:
            d = df[(df.dataset == src) & (df.label.isin(["Positive", "Negative"]))].copy()
            d["text"] = d["text"].astype(str).str.strip()
            d = d[d.text.str.len() > 2].drop_duplicates("text")
            d["label"] = (d["label"] == "Positive").astype(int)
            d = cap(d, n)[["text", "label"]]
            d.to_csv(f"data/{short}_{name}.csv", index=False)
            out[name] = d
            stats.append({"alan": short, "bolum": name, "n": len(d),
                          "pozitif_orani": round(d.label.mean(), 3),
                          "ort_karakter": round(d.text.str.len().mean(), 1)})
        # eğitim-test sızıntısı kontrolü
        leak = set(out["train"].text) & set(out["test"].text)
        if leak:
            te_clean = out["test"][~out["test"].text.isin(leak)]
            te_clean.to_csv(f"data/{short}_test.csv", index=False)
            print(f"{short}: {len(leak)} sızan örnek testten çıkarıldı")
    pd.DataFrame(stats).to_csv("results/data_stats.csv", index=False)
    print(pd.DataFrame(stats))


if __name__ == "__main__":
    main()
