import Analyzer from "@/components/Analyzer";
import summary from "@/data/summary.json";

type Row = { model: string; alan: string; macro_f1: number };

const f3 = (v: number) => v.toFixed(3).replace(".", ",");

function avg(rows: Row[], model: string) {
  const r = rows.filter((x) => x.model === model);
  return r.length ? r.reduce((s, x) => s + x.macro_f1, 0) / r.length : NaN;
}

export default function Home() {
  const ind = summary.in_domain as Row[];
  const sub = summary.subset as Row[];
  const gpt = sub.find((r) => r.model === "GPT-6.2 Sol (zero-shot)" && r.alan === "humir");
  const families = [
    {
      color: "var(--series-1)",
      family: "Klasik ML",
      name: "TF-IDF + Lojistik Regresyon",
      stat: f3(avg(ind, "Lojistik Regresyon")),
      note: "ort. macro-F1 · 14 sn eğitim",
    },
    {
      color: "var(--series-2)",
      family: "Derin öğrenme",
      name: "BERTurk (ince ayarlı)",
      stat: f3(avg(ind, "BERTurk")),
      note: "ort. macro-F1 · eğitilenler içinde en iyi",
    },
    {
      color: "var(--series-3)",
      family: "Büyük dil modeli",
      name: "GPT-6.2 Sol (eğitimsiz)",
      stat: gpt ? f3(gpt.macro_f1) : "—",
      note: "film/otel macro-F1 · hiç eğitim verisi yok",
    },
  ];

  return (
    <div className="space-y-10">
      <section className="grid lg:grid-cols-[1.15fr_1fr] gap-8 items-end">
        <div className="space-y-4">
          <p className="eyebrow">Canlı demo</p>
          <h1 className="font-display text-4xl sm:text-5xl font-bold leading-[1.05] text-brand-ink">
            Bir Türkçe yorum yazın,
            <br />
            <span className="text-brand">üç yaklaşım</span> yarışsın.
          </h1>
          <p className="text-muted text-lg leading-relaxed max-w-xl">
            Aynı metni klasik makine öğrenmesi, ince ayarlı BERTurk ve büyük dil modelleri birlikte sınıflandırır. Her
            modelin kararını, güvenini, hızını ve maliyetini yan yana görün.
          </p>
        </div>
        <ul className="grid gap-2.5">
          {families.map((f) => (
            <li key={f.family} className="card px-4 py-3 flex items-center gap-4">
              <span className="w-1.5 self-stretch rounded-full" style={{ background: f.color }} aria-hidden />
              <div className="flex-1 min-w-0">
                <div className="text-[11px] uppercase tracking-wider text-muted font-semibold">{f.family}</div>
                <div className="font-medium leading-snug">{f.name}</div>
              </div>
              <div className="text-right">
                <div className="font-display text-2xl font-bold tabular-nums">{f.stat}</div>
                <div className="text-[11px] text-muted max-w-[11rem] sm:max-w-none leading-tight">{f.note}</div>
              </div>
            </li>
          ))}
        </ul>
      </section>
      <Analyzer />
    </div>
  );
}
