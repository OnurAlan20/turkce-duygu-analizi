# Türkçe Duygu Analizi — Klasik ML vs Derin Öğrenme vs LLM

Ankara Üniversitesi Bilgisayar Mühendisliği (YL) — Yapay Zeka dersi dönem projesi · Muharrem Onur Alan

Türkçe ürün yorumu, film/otel yorumu ve tweet'lerde duygu analizi (pozitif/negatif) için
klasik makine öğrenmesi, derin öğrenme ve büyük dil modellerini **başarı, alan kayması, hız ve maliyet** açısından karşılaştırır.

## Klasör yapısı
Bu klasörde yalnızca kod (ve kodun kullandığı veri/model/sonuç dosyaları) var. Makale, sunum, konuşma metni ve
mail taslağı masaüstündeki **`turkce-duygu-analizi önemli şeyler`** klasöründe.

| Yol | İçerik |
|---|---|
| `ai/` | Python tarafı: veri hazırlama, tüm deneyler, tahmin API'si (betikleri bu klasörden çalıştırın) |
| `ai/prepare_data.py` | Hugging Face veri kümesinden 3 alanı hazırlar → `ai/data/` |
| `ai/classical.py` | TF-IDF + NB / LR / SVM / Rastgele Orman (alan içi, alanlar arası, öğrenme eğrisi) |
| `ai/deep_lstm.py` | Sıfırdan eğitilen BiLSTM |
| `ai/berturk.py` | BERTurk / DistilBERTurk ince ayarı (`BERT_MODEL` ortam değişkeni ile) |
| `ai/llm_eval.py` | LLM'ler: yerel (Ollama) ve API (GPT / Claude), sıfır- ve az-örnekli |
| `ai/train_app_models.py` | Uygulama modelleri (3 alan birleşik "karma" eğitim) → `ai/models/` |
| `ai/error_analysis.py` | Olumsuzlama / zıtlık / kısa metin hata analizi |
| `ai/make_report.py` | Şekiller ve makale tabloları (`ai/outputs/`), arayüz verisi (`client/src/data/`) |
| `ai/api/server.py` | FastAPI tahmin servisi |
| `ai/results/`, `ai/logs/` | Ham sonuçlar (JSON/CSV) ve çalıştırma kayıtları |
| `client/` | Next.js arayüzü (Canlı Analiz, Deney Sonuçları, Hakkında) |
| `start_app.sh` | API + arayüzü birlikte başlatır |
| `.venv/` | Python sanal ortamı (proje kökünde) |

## Kurulum ve çalıştırma
Eğitilmiş modeller (`ai/models/`, ~430 MB) depoda yok; ilk kurulumda uygulama modelleri bir kez eğitilir
(Apple M2 Pro'da ~10 dk). Deney sonuçları (`ai/results/`) ve hazır veri (`ai/data/`) depoda olduğu için
grafikler ve "Deney Sonuçları" sayfası eğitimsiz de çalışır.
```bash
python3.13 -m venv .venv && .venv/bin/pip install -r ai/requirements.txt
(cd ai && ../.venv/bin/python train_app_models.py lr berturk)   # uygulama modelleri → ai/models/
bash ai/run_all.sh       # tüm deneyler (M2 Pro'da ~1,5-2 saat)
bash start_app.sh        # arayüz → http://localhost:3000
```
Yerel LLM için [Ollama](https://ollama.com) kurulu olmalı: `ollama pull qwen2.5:7b`.

## Claude / GPT (kendi API anahtarını getir)
**Uygulamada:** "Canlı Analiz" sayfasındaki **API anahtarları** bölümüne herkes kendi OpenAI / Anthropic
anahtarını girer, GPT veya Claude modelini açılır listeden seçer. Anahtar yalnızca o kişinin tarayıcısında
tutulur ("Bu tarayıcıda hatırla" işaretlenirse localStorage'da), her istekte sağlayıcıya iletilir; sunucu onu
kaydetmez ve `.env`'deki anahtarları web istekleri için **hiç kullanmaz**. Böylece uygulamayı paylaşan kişinin
anahtarı başkalarına açılmaz; ücret, anahtarı giren kişiye yansır.

**Deneylerde:** `llm_eval.py` anahtarı `ai/.env` dosyasından okur. `ai/.env.example` dosyasını `ai/.env` olarak kopyalayıp doldurun (bu dosya git'e gönderilmez):
```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```
```bash
cd ai
../.venv/bin/python llm_eval.py --provider openai --model gpt-6-luna --workers 8            # sıfır-örnekli
../.venv/bin/python llm_eval.py --provider openai --model gpt-6-luna --workers 8 --few_shot # az-örnekli
../.venv/bin/python llm_eval.py --provider anthropic --model claude-haiku-5-5 --workers 8
../.venv/bin/python make_report.py --makale "../../turkce-duygu-analizi önemli şeyler/makale"
```
Fiyatlar `llm_eval.py` içindeki `PRICES` sözlüğündedir (OpenAI/Anthropic liste fiyatları, 13 Aralık 2026).
Akıl yürüten GPT modelleri, izin verdikleri en düşük düşünme seviyesiyle çağrılır (`GPT_EFFORT`).

## Makaleyi derleme
```bash
cd ~/Desktop/"turkce-duygu-analizi önemli şeyler/makale" && tectonic main.tex
```

## Veri ve lisans
`ai/data/` altındaki dosyalar Hugging Face'teki
[winvoker/turkish-sentiment-analysis-dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset)
veri kümesinden `ai/prepare_data.py` ile türetilmiş alt kümelerdir. Bu veri, kaynağıyla aynı
**CC BY-SA 4.0** lisansı altındadır.
