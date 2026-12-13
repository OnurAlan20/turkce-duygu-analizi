"""Türkçe Duygu Analizi - tahmin API'si (FastAPI).

Çalıştırma (ai/ klasöründen):
  ../.venv/bin/uvicorn api.server:app --port 8000
Uç noktalar:
  GET  /health            -> hangi modeller yüklü
  POST /predict           -> {"text": "...", "models": ["lr", "berturk", "llm-local", "llm-gpt", "llm-claude"],
                              "keys": {"openai": "...", "anthropic": "..."}, "gpt_model": "...", "claude_model": "..."}

API anahtarları (kendi anahtarını getir):
  GPT ve Claude için anahtarı uygulamayı kullanan kişi arayüzden girer; anahtar yalnızca o isteğin içinde
  gelir, sadece ilgili sağlayıcıya iletilir, diske/loga yazılmaz. Sunucu .env'deki anahtarları KULLANMAZ
  (onlar yalnızca deney betikleri içindir), böylece uygulamayı çalıştıran kişinin anahtarı başkasına açılmaz.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from classical import tr_lower  # noqa: E402
import llm_eval  # noqa: E402

# Güvenlik: ortamda bir anahtar olsa bile web istekleri için asla kullanma.
for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_k, None)
app = FastAPI(title="Türkçe Duygu Analizi API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

LOCAL_LLM = os.environ.get("LOCAL_LLM", "qwen2.5:7b")
# Arayüzde seçilebilen API modelleri (id, görünen ad). Fiyatlar llm_eval.PRICES'ta.
GPT_MODELS = [("gpt-6-luna", "GPT-6 Luna (küçük, ucuz)"), ("gpt-6.1-terra", "GPT-6.1 Terra"),
              ("gpt-6.2-sol", "GPT-6.2 Sol (orta)"), ("gpt-6.3-astra", "GPT-6.3 Astra (en büyük)")]
CLAUDE_MODELS = [("claude-haiku-5-5", "Claude Haiku 5.5"), ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
                 ("claude-opus-5-5", "Claude Opus 5.5")]
M = {}


def load_models():
    import joblib
    if os.path.exists("models/lr.joblib"):
        M["lr"] = joblib.load("models/lr.joblib")
    if os.path.exists("models/berturk/config.json"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained("models/berturk")
        mdl = AutoModelForSequenceClassification.from_pretrained("models/berturk").to(dev).eval()
        M["berturk"] = (tok, mdl, dev)


def ollama_ok():
    try:
        tags = json.load(urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2))
        return any(m["name"] == LOCAL_LLM for m in tags.get("models", []))
    except Exception:
        return False


load_models()


def pred_lr(text):
    f, m = M["lr"]["features"], M["lr"]["model"]
    t = tr_lower(text)
    X = f.transform([t])
    prob = m.predict_proba(X)[0]
    # açıklama: kelime özniteliklerinin katkısı (tf-idf değeri x katsayı)
    xw = f.word.transform([t]).tocoo()
    coef = m.coef_[0][: len(f.word.vocabulary_)]
    names = f.word.get_feature_names_out()
    contrib = sorted(((names[j], float(v * coef[j])) for j, v in zip(xw.col, xw.data)), key=lambda z: z[1])
    return {"label": int(prob[1] >= 0.5), "prob_pos": float(prob[1]),
            "explain": {"negatif": [c for c in contrib[:5] if c[1] < 0],
                        "pozitif": [c for c in contrib[::-1][:5] if c[1] > 0]}}


def pred_berturk(text):
    import torch
    tok, mdl, dev = M["berturk"]
    with torch.no_grad():
        enc = tok(text, truncation=True, max_length=128, return_tensors="pt").to(dev)
        p = torch.softmax(mdl(**enc).logits, -1)[0].cpu().numpy()
    return {"label": int(np.argmax(p)), "prob_pos": float(p[1])}


def pred_llm(text, clf, model_id=None, few_shot=True):
    ans, tin, tout = clf(text, few_shot)
    lab = llm_eval.parse(ans)
    pin, pout = llm_eval.PRICES.get(model_id, (0.0, 0.0))
    return {"label": lab, "prob_pos": None, "raw": ans.strip(), "tokens": [tin, tout],
            "model_id": model_id, "usd": (tin * pin + tout * pout) / 1e6}


def safe_error(e, keys):
    """Hata mesajında anahtar (ya da parçası) görünmesin."""
    msg = str(e)
    for k in keys:
        if k:
            msg = msg.replace(k, "***")
    if "401" in msg or "invalid_api_key" in msg or "authentication" in msg.lower():
        return "API anahtarı geçersiz ya da yetkisiz."
    if "429" in msg:
        return "Sağlayıcı istek sınırına ulaşıldı ya da bakiye yetersiz."
    return msg[:200]


class Keys(BaseModel):
    openai: str | None = None
    anthropic: str | None = None


class Req(BaseModel):
    text: str
    models: list[str] = ["lr", "berturk"]
    keys: Keys = Keys()
    gpt_model: str = GPT_MODELS[0][0]
    claude_model: str = CLAUDE_MODELS[0][0]


@app.get("/health")
def health():
    # llm-gpt / llm-claude her zaman "kullanılabilir": anahtarı kullanıcı kendisi verir.
    return {"models": {"lr": "lr" in M, "berturk": "berturk" in M, "llm-local": ollama_ok(),
                       "llm-gpt": True, "llm-claude": True},
            "local_llm": LOCAL_LLM,
            "gpt_models": [{"id": i, "name": n, "price": llm_eval.PRICES.get(i)} for i, n in GPT_MODELS],
            "claude_models": [{"id": i, "name": n, "price": llm_eval.PRICES.get(i)} for i, n in CLAUDE_MODELS]}


@app.post("/predict")
def predict(req: Req):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Metin boş olamaz")
    if len(text) > 5000:
        raise HTTPException(400, "Metin en fazla 5000 karakter olabilir")
    ok_gpt = {i for i, _ in GPT_MODELS}
    ok_claude = {i for i, _ in CLAUDE_MODELS}
    if req.gpt_model not in ok_gpt or req.claude_model not in ok_claude:
        raise HTTPException(400, "Bilinmeyen model")
    secret = [req.keys.openai, req.keys.anthropic]
    out = []
    for name in req.models:
        t0 = time.time()
        try:
            if name == "lr" and "lr" in M:
                r = pred_lr(text)
            elif name == "berturk" and "berturk" in M:
                r = pred_berturk(text)
            elif name == "llm-local" and ollama_ok():
                r = pred_llm(text, llm_eval.Ollama(LOCAL_LLM), LOCAL_LLM)
            elif name == "llm-gpt":
                if not req.keys.openai:
                    out.append({"model": name, "error": "OpenAI API anahtarı girilmedi"}); continue
                r = pred_llm(text, llm_eval.GPT(req.gpt_model, api_key=req.keys.openai), req.gpt_model)
            elif name == "llm-claude":
                if not req.keys.anthropic:
                    out.append({"model": name, "error": "Anthropic API anahtarı girilmedi"}); continue
                r = pred_llm(text, llm_eval.Claude(req.claude_model, api_key=req.keys.anthropic), req.claude_model)
            else:
                out.append({"model": name, "error": "Model kullanılamıyor"}); continue
        except Exception as e:
            out.append({"model": name, "error": safe_error(e, secret)}); continue
        out.append({"model": name, "ms": round(1000 * (time.time() - t0), 1), **r})
    return {"text": text, "results": out}
