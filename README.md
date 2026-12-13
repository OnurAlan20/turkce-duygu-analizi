# Türkçe Duygu Analizi: Klasik ML, Derin Öğrenme ve Büyük Dil Modelleri

Ankara Üniversitesi Bilgisayar Mühendisliği (Yüksek Lisans), Yapay Zeka dersi dönem projesi · Muharrem Onur Alan

Bu proje, Türkçe metinlerde ikili duygu analizi (pozitif / negatif) için üç yöntem ailesini aynı veri bölmeleri
üzerinde karşılaştırır: **klasik makine öğrenmesi**, **derin öğrenme** ve **büyük dil modelleri (LLM)**.
Karşılaştırma yalnızca başarıyla sınırlı değildir; alanlar arası genelleme, eğitim ve tahmin süresi ile API
maliyeti de ölçülür. Tüm modelleri canlı olarak karşılaştıran bir web uygulaması da projeye dahildir.

## Öne çıkan sonuçlar

Macro-F1; eğitimli modeller tam test kümelerinde, LLM'ler her alandan seçilen aynı 300 örneklik alt kümede
(sıfır-örnekli, eğitim verisi kullanılmadan) ölçülmüştür.

| Model | Ürün | Film/Otel | Tweet |
|---|---|---|---|
| TF-IDF + Lojistik Regresyon | 0,755 | 0,909 | 0,892 |
| BiLSTM (sıfırdan) | 0,698 | 0,867 | 0,834 |
| DistilBERTurk | 0,754 | 0,898 | 0,901 |
| **BERTurk** (ince ayarlı) | **0,825** | 0,927 | **0,916** |
| GPT-6.2 Sol (eğitimsiz, alt küme) | 0,856 | **0,977** | 0,663 |

- Eğitimli modeller arasında BERTurk her alanda en iyisidir ve alan değişimine en dayanıklı modeldir.
- Karakter n-gramlı TF-IDF + Lojistik Regresyon, ortalamada yalnızca 3,7 puan geride kalırken yaklaşık 70 kat daha hızlı eğitilir.
- Büyük GPT modelleri hiç eğitim verisi görmeden ürün ve film/otel yorumlarında BERTurk'ü geçer; etiketlerin
  metnin görünen duygusuyla sıklıkla örtüşmediği tweet alanında ise belirgin biçimde geride kalır.
- Dengesiz ürün alanında (%93,7 pozitif) doğruluk yanıltıcıdır; bu nedenle ana ölçüt macro-F1'dir.

## Proje yapısı

| Yol | İçerik |
|---|---|
| `ai/prepare_data.py` | Hugging Face veri kümesinden üç alanı hazırlar → `ai/data/` |
| `ai/classical.py` | TF-IDF + Naive Bayes / Lojistik Regresyon / Lineer SVM / Rastgele Orman |
| `ai/deep_lstm.py` | Sıfırdan eğitilen BiLSTM |
| `ai/berturk.py` | BERTurk / DistilBERTurk ince ayarı (`BERT_MODEL` ortam değişkeniyle) |
| `ai/llm_eval.py` | LLM değerlendirmesi: yerel (Ollama), OpenAI ve Anthropic API; sıfır- ve az-örnekli |
| `ai/train_app_models.py` | Üç alanın birleştirildiği "karma" eğitim ve uygulama modelleri → `ai/models/` |
| `ai/error_analysis.py` | Olumsuzlama, zıtlık ve kısa metin gruplarında hata analizi |
| `ai/make_report.py` | Şekiller ve tablolar (`ai/outputs/`), arayüz verisi (`client/src/data/`) |
| `ai/api/server.py` | FastAPI tahmin servisi |
| `ai/results/` | Tüm deneylerin ham sonuçları (JSON / CSV) |
| `client/` | Next.js arayüzü: Canlı Analiz, Deney Sonuçları, Proje Hakkında |
| `start_app.sh` | Tahmin servisini ve arayüzü birlikte başlatır |

## Kurulum

Gereksinimler: Python 3.13, Node.js 20+, isteğe bağlı olarak [Ollama](https://ollama.com) (yerel LLM için).

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r ai/requirements.txt
(cd ai && ../.venv/bin/python train_app_models.py lr berturk)
```

İkinci komut uygulamanın kullandığı modelleri eğitir (`ai/models/`, Apple M2 Pro'da yaklaşık 10 dakika).
Eğitilmiş modeller boyutları nedeniyle depoda yer almaz. Deney sonuçları depoda olduğundan
"Deney Sonuçları" sayfası bu adım olmadan da çalışır.

## Uygulamayı çalıştırma

```bash
bash start_app.sh
```

Arayüz http://localhost:3000 adresinde açılır. Lojistik Regresyon ve BERTurk yerelde çalışır; yerel LLM için
Ollama'nın açık olması ve modelin indirilmiş olması gerekir (`ollama pull qwen2.5:7b`).

**GPT ve Claude:** "Canlı Analiz" sayfasındaki **API anahtarları** bölümüne her kullanıcı kendi OpenAI veya
Anthropic anahtarını girer ve modeli listeden seçer. Anahtar yalnızca kullanıcının tarayıcısında tutulur, her
istekte doğrudan ilgili sağlayıcıya iletilir ve sunucuda saklanmaz. Sunucu, ortam değişkenlerindeki anahtarları
web istekleri için kullanmaz; böylece uygulamayı çalıştıran kişinin anahtarı başkalarına açılmaz.

## Deneyleri yeniden üretme

```bash
bash ai/run_all.sh          # ücretsiz deneyler (Apple M2 Pro'da yaklaşık 1,5-2 saat)
bash ai/run_all.sh --api    # ek olarak GPT-6 modelleri (ücretli, toplam yaklaşık 5 $)
```

API deneyleri için `ai/.env.example` dosyasını `ai/.env` adıyla kopyalayıp anahtarınızı yazın; bu dosya git'e
gönderilmez. Tek bir model de çalıştırılabilir:

```bash
cd ai
../.venv/bin/python llm_eval.py --provider openai --model gpt-6-luna --workers 8             # sıfır-örnekli
../.venv/bin/python llm_eval.py --provider openai --model gpt-6-luna --workers 8 --few_shot  # 6 örnekli
../.venv/bin/python make_report.py
```

Maliyet, ölçülen belirteç sayıları ve `llm_eval.py` içindeki `PRICES` tablosundaki liste fiyatlarından
(Aralık 2026) hesaplanır. Akıl yürüten GPT modelleri, izin verdikleri en düşük düşünme seviyesiyle çağrılır.

## Yöntem özeti

- **Veri:** üç alan (e-ticaret ürün yorumları, film/otel yorumları, tweet'ler); her alanda en fazla 10.000
  eğitim örneği, tabakalı örnekleme (seed = 42); eğitimle çakışan test metinleri çıkarılmıştır.
- **Klasik ML:** Türkçeye uygun küçük harf dönüşümü (I→ı, İ→i), kelime 1-2 gram ve karakter 2-5 gram TF-IDF,
  sınıf ağırlıklandırma.
- **Derin öğrenme:** BiLSTM (5 epoch); BERTurk ve DistilBERTurk (2 epoch, AdamW, lr = 2·10⁻⁵, ağırlıklı kayıp).
- **LLM:** yalnızca talimat (sıfır-örnekli) veya talimat + 6 elle yazılmış örnek (az-örnekli); yerel modellerde
  sıcaklık 0, API modellerinde sağlayıcının varsayılan ayarları; geçersiz cevap yanlış sayılır.
- **Değerlendirme:** macro-F1 (ana ölçüt), doğruluk, alanlar arası test, öğrenme eğrisi, eğitim ve tahmin süresi.

## Veri ve lisans

`ai/data/` altındaki dosyalar Hugging Face'teki
[winvoker/turkish-sentiment-analysis-dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset)
veri kümesinden `ai/prepare_data.py` ile türetilmiş alt kümelerdir ve kaynakla aynı **CC BY-SA 4.0** lisansı
altındadır.
