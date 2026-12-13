"""LLM ile sıfır-örnekli (zero-shot) ve az-örnekli (few-shot) Türkçe duygu analizi.

Sağlayıcılar:
  ollama    : yerel açık kaynak modeller (ör. qwen2.5:7b, llama3.2:3b) - ücretsiz, internet gerekmez
  anthropic : Claude (ANTHROPIC_API_KEY gerekir)  - ör. claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5
  openai    : GPT (OPENAI_API_KEY gerekir)        - ör. gpt-6-luna, gpt-6.1-terra, gpt-6.2-sol, gpt-6.3-astra

Kullanım:
  python llm_eval.py --provider ollama --model qwen2.5:7b
  python llm_eval.py --provider anthropic --model claude-haiku-5-5
  python llm_eval.py --provider openai --model gpt-6.2-sol --workers 8
  python llm_eval.py ... --n 50        (hızlı deneme: alan başına 50 örnek)

Her alan için sabit, tabakalı 300 örneklik alt test kümesi kullanılır (data/{alan}_llm_subset.csv).
Sonuçlar results/llm/<sağlayıcı>__<model>__<mod>.json dosyasına yazılır.
"""
import argparse
import json
import os
import re
import time
import urllib.request

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

DOMAINS = ["urun", "humir", "tweet"]
SEED = 42
N_SUBSET = 300

# 1M token başına USD (giriş, çıkış). Claude fiyatları Anthropic liste fiyatı (Kasım 2026).
# GPT fiyatları: OpenAI API fiyat sayfası, Standard, kısa bağlam (developers.openai.com/api/docs/pricing, 13 Aralık 2026).
PRICES = {
    "gpt-6.3-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

SYSTEM = ("Sen bir Türkçe duygu analizi sınıflandırıcısısın. Kullanıcının verdiği metnin genel duygusunu "
          "belirle. Yalnızca tek kelimeyle cevap ver: pozitif ya da negatif.")

FEW_SHOT = [  # eğitim kümesinden değil, elle yazılmış genel örnekler (test sızıntısı olmasın diye)
    ("Ürün çok kaliteli, kargo da hızlı geldi. Herkese tavsiye ederim.", "pozitif"),
    ("Paranıza yazık, iki gün kullanmadan bozuldu.", "negatif"),
    ("Film beklediğimden çok daha iyiydi, oyunculuklar harika.", "pozitif"),
    ("Otelin temizliği berbattı, bir daha asla gitmem.", "negatif"),
    ("bugün de trafik rezalet ya bıktım artık", "negatif"),
    ("maç sonucu süper oldu, akşamımız güzelleşti :)", "pozitif"),
]


def load_env():
    if os.path.exists(".env"):
        for line in open(".env"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def subset(domain):
    path = f"data/{domain}_llm_subset.csv"
    if not os.path.exists(path):
        df = pd.read_csv(f"data/{domain}_test.csv").dropna()
        sub, _ = train_test_split(df, train_size=N_SUBSET, stratify=df.label, random_state=SEED)
        sub.to_csv(path, index=False)
    return pd.read_csv(path)


def build_messages(text, few_shot):
    msgs = []
    if few_shot:
        for t, l in FEW_SHOT:
            msgs += [{"role": "user", "content": f"Metin: {t}\nDuygu:"}, {"role": "assistant", "content": l}]
    msgs.append({"role": "user", "content": f"Metin: {text[:2000]}\nDuygu:"})
    return msgs


def parse(answer):
    a = answer.lower()
    pos, neg = a.find("pozitif"), a.find("negatif")
    if pos == -1 and neg == -1:
        if re.search(r"olumsuz|negative", a):
            return 0
        if re.search(r"olumlu|positive", a):
            return 1
        return None
    if pos == -1:
        return 0
    if neg == -1:
        return 1
    return 1 if pos < neg else 0


class Ollama:
    def __init__(self, model):
        self.model = model

    def __call__(self, text, few_shot):
        body = {"model": self.model, "stream": False, "options": {"temperature": 0, "num_predict": 5},
                "messages": [{"role": "system", "content": SYSTEM}] + build_messages(text, few_shot)}
        req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        return r["message"]["content"], r.get("prompt_eval_count", 0), r.get("eval_count", 0)


class Claude:
    def __init__(self, model, api_key=None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model

    def __call__(self, text, few_shot):
        r = self.client.messages.create(
            model=self.model, max_tokens=1024, system=SYSTEM,
            output_config={"effort": "low"},  # basit sınıflandırma: düşük efor = hızlı ve ucuz
            messages=build_messages(text, few_shot))
        if r.stop_reason == "refusal":
            return "", r.usage.input_tokens, r.usage.output_tokens
        out = "".join(b.text for b in r.content if b.type == "text")
        return out, r.usage.input_tokens, r.usage.output_tokens


# Akıl yürüten (reasoning) modellerde modelin izin verdiği en düşük düşünme seviyesi kullanılır:
# tek kelimelik sınıflandırma için uzun düşünme gereksizdir ve maliyeti artırır.
GPT_EFFORT = {"gpt-6.3-astra": "low", "gpt-6.2-astra": "low", "gpt-6.2-sol": "low", "gpt-6.1-sol": "low",
              "gpt-6.1-terra": "none", "gpt-6-luna": "none", "gpt-5.5": "none", "gpt-5.4-mini": "none"}


class GPT:
    def __init__(self, model, api_key=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.model = model

    def __call__(self, text, few_shot):
        extra = {"reasoning_effort": GPT_EFFORT[self.model]} if self.model in GPT_EFFORT else {}
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": SYSTEM}] + build_messages(text, few_shot), **extra)
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["ollama", "anthropic", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--few_shot", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="alan başına örnek (varsayılan 300)")
    ap.add_argument("--workers", type=int, default=1, help="API için paralel istek sayısı (süre = istek başına gecikme)")
    args = ap.parse_args()
    clf = {"ollama": Ollama, "anthropic": Claude, "openai": GPT}[args.provider](args.model)
    mode = "few-shot" if args.few_shot else "zero-shot"
    out = {"provider": args.provider, "model": args.model, "mode": mode, "domains": []}
    if args.provider == "ollama":
        clf("ısınma", False)  # modeli belleğe yükle; yükleme süresi ölçüme karışmasın
    for d in DOMAINS:
        df = subset(d)
        if args.n:
            df = df.head(args.n)
        texts = df.text.astype(str).tolist()
        t0 = time.time()

        def one(text):
            for attempt in range(4):
                try:
                    ts = time.time()
                    ans, a, b = clf(text, args.few_shot)
                    return ans, a, b, time.time() - ts
                except Exception as e:  # ağ/limit hatası: biraz bekle, tekrar dene
                    print("hata:", str(e)[:200], flush=True); time.sleep(5 * (attempt + 1))
            return "", 0, 0, 0.0

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(one, texts))
        raw = [r_[0] for r_ in res]
        preds = [parse(a) for a in raw]
        tin = sum(r_[1] for r_ in res); tout = sum(r_[2] for r_ in res)
        lat = [r_[3] for r_ in res]
        print(f"[{args.model} {mode}] {d} örnek cevaplar: {raw[:5]}", flush=True)
        sec = time.time() - t0
        y = df.label.values
        invalid = sum(p is None for p in preds)
        # geçersiz cevap = yanlış sayılır (çoğunluk sınıfının tersi), böylece model ödüllendirilmez
        p_fix = [p if p is not None else 1 - int(yy) for p, yy in zip(preds, y)]
        pin, pout = PRICES.get(args.model, (0.0, 0.0))
        cost = (tin * pin + tout * pout) / 1e6
        r = {"alan": d, "n": len(df), "accuracy": accuracy_score(y, p_fix),
             "macro_f1": f1_score(y, p_fix, average="macro"),
             "f1_neg": f1_score(y, p_fix, pos_label=0), "f1_pos": f1_score(y, p_fix, pos_label=1),
             "cm": confusion_matrix(y, p_fix).tolist(), "invalid": invalid,
             "toplam_sn": sec, "ms_ornek": 1000 * sum(lat) / len(lat), "paralel": args.workers,
             "input_tokens": tin, "output_tokens": tout,
             "usd": cost, "usd_1000": 1000 * cost / len(df),
             "preds": [None if p is None else int(p) for p in preds], "raw": raw}
        out["domains"].append(r)
        print(f"{d}: acc={r['accuracy']:.4f} mF1={r['macro_f1']:.4f} geçersiz={invalid} "
              f"{r['ms_ornek']:.0f} ms/örnek  ${r['usd_1000']:.4f}/1000")
    os.makedirs("results/llm", exist_ok=True)
    name = f"{args.provider}__{args.model.replace(':', '-').replace('/', '-')}__{mode}"
    if args.n:
        name += f"__n{args.n}"
    json.dump(out, open(f"results/llm/{name}.json", "w"), ensure_ascii=False, indent=1)
    print("Yazıldı:", name)


if __name__ == "__main__":
    main()
