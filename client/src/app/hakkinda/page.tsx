import summary from "@/data/summary.json";
import PageHeader from "@/components/PageHeader";

export const metadata = { title: "Proje Hakkında — Türkçe Duygu Analizi" };

const STEPS = [
  {
    t: "Veri",
    d: "Hugging Face'teki winvoker/turkish-sentiment-analysis-dataset'ten üç alan seçildi: e-ticaret ürün yorumları, film ve otel yorumları (HUMIR) ve tweet'ler. Nötr etiketler çıkarıldı; ikili (pozitif/negatif) sınıflandırma. Eğitimle çakışan test metinleri silindi.",
  },
  {
    t: "Klasik makine öğrenmesi",
    d: "Metinler Türkçeye uygun küçük harfe çevrildi (I→ı, İ→i), URL / kullanıcı adı / sayılar normalize edildi. TF-IDF ile kelime (1-2 gram) ve karakter (2-5 gram) öznitelikleri çıkarıldı; Naive Bayes, Lojistik Regresyon, Lineer SVM ve Rastgele Orman eğitildi.",
  },
  {
    t: "Derin öğrenme",
    d: "Sıfırdan eğitilen BiLSTM (ön-eğitim yok) ile Türkçe için önceden eğitilmiş BERTurk ve daha küçük DistilBERTurk modellerine ince ayar (fine-tuning) yapıldı. Dengesizlik için sınıf ağırlıklı kayıp kullanıldı.",
  },
  {
    t: "Büyük dil modelleri",
    d: "LLM'lere hiç eğitim verilmedi: yalnızca talimat (sıfır-örnekli) veya talimat + 6 elle yazılmış örnek (az-örnekli) ile sınıflandırma yaptırıldı. Yerel açık kaynak modeller (Ollama) ve OpenAI GPT-6 ailesi (Luna, Terra, Sol, Astra) denendi. Uygulamada GPT ve Claude, kullanıcının kendi API anahtarıyla çalışır; anahtar sunucuda saklanmaz.",
  },
  {
    t: "Değerlendirme",
    d: "Ana ölçüt macro-F1. Alan içi, alanlar arası (bir alanda eğit, diğerinde test et) ve öğrenme eğrisi deneyleri; ek olarak eğitim süresi, örnek başına tahmin süresi ve 1000 yorum başına API maliyeti.",
  },
];

export default function About() {
  return (
    <div className="space-y-8 max-w-4xl">
      <PageHeader eyebrow="Proje hakkında" title="Türkçe Duygu Analizi: Klasik ML, Derin Öğrenme ve LLM Karşılaştırması">
        Ankara Üniversitesi Bilgisayar Mühendisliği, Yüksek Lisans — Yapay Zeka dersi dönem projesi. Hazırlayan: Muharrem
        Onur Alan.
      </PageHeader>

      <section className="card p-5">
        <h2 className="font-display font-bold text-lg text-brand-ink mb-3">Veri kümeleri</h2>
        <table className="w-full text-sm">
          <thead className="text-xs text-muted">
            <tr className="border-b border-line">
              <th className="text-left py-1.5 font-normal">Alan</th>
              <th className="text-right font-normal">Eğitim</th>
              <th className="text-right font-normal">Test</th>
              <th className="text-right font-normal">Pozitif oranı</th>
              <th className="text-right font-normal">Ort. kelime</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {summary.domains.map((d) => (
              <tr key={d.alan} className="border-b border-line/60">
                <td className="py-1.5 font-sans">{d.ad}</td>
                <td className="text-right">{d.n_train.toLocaleString("tr-TR")}</td>
                <td className="text-right">{d.n_test.toLocaleString("tr-TR")}</td>
                <td className="text-right">%{(d.pos_train * 100).toFixed(1).replace(".", ",")}</td>
                <td className="text-right">{d.ort_kelime.toFixed(0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <ol className="space-y-3">
        {STEPS.map((s, i) => (
          <li key={s.t} className="card p-5 flex gap-4">
            <span className="size-7 shrink-0 rounded-full bg-brand-ink text-surface-1 text-sm flex items-center justify-center font-semibold">
              {i + 1}
            </span>
            <div>
              <h3 className="font-display font-bold">{s.t}</h3>
              <p className="text-sm text-muted mt-1 leading-relaxed">{s.d}</p>
            </div>
          </li>
        ))}
      </ol>

      <section className="card p-5 text-sm space-y-2">
        <h2 className="font-display font-bold text-lg text-brand-ink">Mimari</h2>
        <p className="text-muted">
          Arayüz Next.js (App Router, TypeScript, Tailwind CSS) ile yazıldı. Tahminler Python tarafında FastAPI ile sunulur:
          Lojistik Regresyon ve BERTurk modelleri bellekte tutulur, LLM çağrıları Ollama veya API üzerinden yapılır. Deney
          sonuçları <code className="font-mono">ai/make_report.py</code> tarafından tek bir özet dosyasına yazılır; makaledeki
          tablolar, şekiller ve bu sayfadaki grafikler aynı dosyadan beslenir.
        </p>
      </section>
    </div>
  );
}
