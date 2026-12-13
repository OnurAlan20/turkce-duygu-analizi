import summary from "@/data/summary.json";
import { FAMILY_COLOR, HBar, Heatmap, Legend, Lines, Scatter } from "@/components/charts";
import PageHeader from "@/components/PageHeader";

type Row = { model: string; family: string; alan: string; accuracy: number; macro_f1: number; egitim_sn: number; ms: number };
type Sub = { model: string; family: string; alan: string; macro_f1: number };
type Speed = { model: string; family: string; f1: number; ms: number; egitim_sn: number; usd_1000: number };

const DN: Record<string, string> = { urun: "Ürün", humir: "Film/Otel", tweet: "Tweet" };
const DOM = ["urun", "humir", "tweet"];
const f3 = (v: number) => v.toFixed(3).replace(".", ",");

export const metadata = { title: "Deney Sonuçları — Türkçe Duygu Analizi" };

function Card({ title, sub, children }: { title: string; sub?: string; children: React.ReactNode }) {
  return (
    <section className="card p-5 space-y-4">
      <div>
        <h2 className="font-display font-bold text-lg text-brand-ink">{title}</h2>
        {sub && <p className="text-sm text-muted">{sub}</p>}
      </div>
      {children}
    </section>
  );
}

export default function Results() {
  const ind = summary.in_domain as Row[];
  const subset = summary.subset as Sub[];
  const speed = summary.speed as Speed[];
  const models = [...new Set(ind.map((r) => r.model))];
  const avg = (m: string) => {
    const r = ind.filter((x) => x.model === m);
    return r.reduce((s, x) => s + x.macro_f1, 0) / r.length;
  };
  const bestOverall = [...models].sort((a, b) => avg(b) - avg(a))[0];
  const subModels = [...new Set(subset.map((r) => r.model))];
  const subAvg = subModels
    .map((m) => {
      const r = subset.filter((x) => x.model === m);
      const label = m.replace(" (zero-shot)", " · 0-örnek").replace(" (few-shot)", " · 6-örnek");
      return { label, family: r[0].family, value: r.reduce((s, x) => s + x.macro_f1, 0) / r.length };
    })
    .sort((a, b) => b.value - a.value);
  const fastest = [...speed].sort((a, b) => a.ms - b.ms)[0];
  const urun = summary.domains[0];

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <PageHeader eyebrow="Deney sonuçları" title="Hangi yaklaşım, hangi koşulda kazanıyor?">
          Üç alan (ürün yorumu, film/otel yorumu, tweet) üzerinde klasik makine öğrenmesi, derin öğrenme ve büyük dil
          modelleri karşılaştırıldı. Ana ölçüt <b className="text-ink">macro-F1</b>: iki sınıfın F1 skorlarının
          ortalaması. Dengesiz veride doğruluktan (accuracy) daha dürüst bir ölçüttür.
        </PageHeader>
        <Legend items={Object.entries(FAMILY_COLOR).map(([label, color]) => ({ label, color }))} />
      </header>

      <div className="grid sm:grid-cols-3 gap-4">
        <div className="card p-4">
          <div className="text-xs text-muted">Alan içi en iyi model (ort. macro-F1)</div>
          <div className="font-display text-2xl font-bold mt-1 text-brand-ink">{bestOverall}</div>
          <div className="font-mono text-sm text-muted">{f3(avg(bestOverall))}</div>
        </div>
        <div className="card p-4">
          <div className="text-xs text-muted">En hızlı model</div>
          <div className="font-display text-2xl font-bold mt-1 text-brand-ink">{fastest?.model ?? "—"}</div>
          <div className="font-mono text-sm text-muted">{fastest ? `${fastest.ms.toFixed(3).replace(".", ",")} ms/örnek` : ""}</div>
        </div>
        <div className="card p-4">
          <div className="text-xs text-muted">Ürün yorumlarında pozitif oranı</div>
          <div className="font-display text-2xl font-bold mt-1 text-brand-ink">%{(urun.pos_test * 100).toFixed(1).replace(".", ",")}</div>
          <div className="text-sm text-muted">Dengesiz veri → doğruluk yanıltıcı</div>
        </div>
      </div>

      <div className="grid lg:grid-cols-3 gap-4">
        {DOM.map((d) => (
          <Card key={d} title={`${DN[d]} — alan içi macro-F1`} sub="Aynı alanda eğitilip test edilen modeller (tam test kümesi)">
            <HBar
              min={0.4}
              rows={ind
                .filter((r) => r.alan === d)
                .sort((a, b) => b.macro_f1 - a.macro_f1)
                .map((r) => ({ label: r.model, value: r.macro_f1, family: r.family, note: `doğruluk ${f3(r.accuracy)}` }))}
            />
          </Card>
        ))}
      </div>

      {subAvg.length > 0 && (
        <Card
          title="LLM'ler dahil adil karşılaştırma"
          sub="Her alandan aynı 300 örneklik tabakalı alt küme; üç alanın ortalama macro-F1'i. LLM'ler hiç eğitim verisi görmedi (0-örnek: yalnızca talimat, 6-örnek: talimat + 6 örnek). Büyük GPT'ler ürün ve film/otelde en iyisi, ama tweet'te zayıf olduğu için ortalamada geride."
        >
          <HBar min={0.4} rows={subAvg} labelWidth={210} />
        </Card>
      )}

      {speed.length > 0 && (
        <Card title="Başarı – hız dengesi" sub="Sol üst köşe ideal: hem hızlı hem başarılı. Yatay eksen logaritmik.">
          <Scatter
            points={speed.filter((s) => !s.model.includes("(few-shot)")).map((s) => ({
              label: s.model.replace(" (zero-shot)", ""),
              // kalabalık LLM kümesinde yalnızca birkaç etiket; diğerleri üzerine gelince görünür
              showLabel: s.model !== "Lineer SVM" && (s.family !== "LLM" || /Qwen|Llama-3.2-3B|Luna|Sol/.test(s.model)),
              x: Math.max(s.ms, 0.0005),
              y: s.f1,
              family: s.family,
              cost: s.family === "LLM" ? (s.usd_1000 > 0 ? `$${s.usd_1000.toFixed(3)} / 1000 yorum` : "yerel, API ücreti yok") : `eğitim: ${s.egitim_sn < 120 ? s.egitim_sn.toFixed(1) + " sn" : (s.egitim_sn / 60).toFixed(1) + " dk"}`,
            }))}
          />
        </Card>
      )}

      <Card
        title="Alan kayması: bir alanda eğit, başka alanda test et"
        sub="Köşegen alan içi başarıdır; köşegen dışı değerler modelin yeni bir alana ne kadar genellediğini gösterir."
      >
        <div className="grid md:grid-cols-3 gap-6">
          {Object.entries(summary.cross as Record<string, number[][]>).map(([name, m]) => (
            <Heatmap key={name} title={name} labels={DOM.map((d) => DN[d])} m={m} />
          ))}
        </div>
      </Card>

      <div className="grid lg:grid-cols-2 gap-4">
        <Card title="Öğrenme eğrisi (Lojistik Regresyon)" sub="Daha fazla etiketli veri ne kadar kazandırıyor?">
          <Lines
            series={["humir", "tweet"].map((d, i) => ({
              label: DN[d],
              color: i === 0 ? "var(--series-1)" : "var(--series-2)",
              pts: (summary.learning_curve as { alan: string; n_train: number; macro_f1: number }[])
                .filter((r) => r.alan === d)
                .map((r) => ({ x: r.n_train, y: r.macro_f1 })),
            }))}
          />
        </Card>
        <Card title="Doğruluk neden yanıltıcı? (Ürün alanı)" sub="Naive Bayes neredeyse her şeye 'pozitif' diyor: doğruluk yüksek, macro-F1 çok düşük.">
          <table className="w-full text-sm">
            <thead className="text-muted text-xs">
              <tr className="border-b border-line">
                <th className="text-left py-1.5 font-normal">Model</th>
                <th className="text-right font-normal">Doğruluk</th>
                <th className="text-right font-normal">Macro-F1</th>
              </tr>
            </thead>
            <tbody className="font-mono">
              {(summary.urun_acc_vs_f1 as { model: string; accuracy: number; macro_f1: number }[]).map((r, i) => (
                <tr key={i} className="border-b border-line/60">
                  <td className="py-1.5 font-sans">{r.model}{i < 4 ? " (kelime)" : " (kelime+karakter)"}</td>
                  <td className="text-right">{f3(r.accuracy)}</td>
                  <td className={`text-right ${r.macro_f1 < 0.6 ? "text-neg" : ""}`}>{f3(r.macro_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <Card title="Tüm alan içi sonuçlar (tablo)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-muted text-xs">
              <tr className="border-b border-line">
                <th className="text-left py-1.5 font-normal">Model</th>
                <th className="text-left font-normal">Aile</th>
                {DOM.map((d) => (
                  <th key={d} className="text-right font-normal">{DN[d]} mF1 / doğr.</th>
                ))}
                <th className="text-right font-normal">Eğitim</th>
                <th className="text-right font-normal">ms/örnek</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const rs = ind.filter((r) => r.model === m);
                const tsec = rs.reduce((s, r) => s + r.egitim_sn, 0);
                return (
                  <tr key={m} className="border-b border-line/60">
                    <td className="py-1.5">{m}</td>
                    <td className="text-muted">{rs[0].family}</td>
                    {DOM.map((d) => {
                      const r = rs.find((x) => x.alan === d);
                      return (
                        <td key={d} className="text-right font-mono">
                          {r ? `${f3(r.macro_f1)} / ${f3(r.accuracy)}` : "—"}
                        </td>
                      );
                    })}
                    <td className="text-right font-mono">{tsec < 120 ? `${tsec.toFixed(1)} sn` : `${(tsec / 60).toFixed(1)} dk`}</td>
                    <td className="text-right font-mono">{(rs.reduce((s, r) => s + r.ms, 0) / rs.length).toFixed(3).replace(".", ",")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
