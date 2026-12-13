"use client";

import { useEffect, useState } from "react";

type ModelKey = "lr" | "berturk" | "llm-local" | "llm-gpt" | "llm-claude";
type ApiModel = { id: string; name: string; price: [number, number] | null };
type Keys = { openai: string; anthropic: string };
const KEY_STORE = "duygu-api-keys";

type Result = {
  model: ModelKey;
  error?: string;
  label?: number | null;
  prob_pos?: number | null;
  ms?: number;
  raw?: string;
  explain?: { pozitif: [string, number][]; negatif: [string, number][] };
  model_id?: string;
  usd?: number;
};

type Health = {
  models: Record<ModelKey, boolean> | null;
  local_llm?: string;
  gpt_models?: ApiModel[];
  claude_models?: ApiModel[];
};

const META: Record<ModelKey, { name: string; family: string; color: string; desc: string }> = {
  lr: { name: "Lojistik Regresyon", family: "Klasik ML", color: "var(--series-1)", desc: "TF-IDF kelime + karakter n-gram · kararını açıklar" },
  berturk: { name: "BERTurk", family: "Derin öğrenme", color: "var(--series-2)", desc: "110M parametre, Türkçe ön-eğitimli, ince ayarlı" },
  "llm-local": { name: "Yerel LLM", family: "LLM", color: "var(--series-3)", desc: "Bu bilgisayarda (Ollama) · ücretsiz" },
  "llm-gpt": { name: "GPT", family: "LLM", color: "var(--series-3)", desc: "OpenAI API · kendi anahtarınla" },
  "llm-claude": { name: "Claude", family: "LLM", color: "var(--series-3)", desc: "Anthropic API · kendi anahtarınla" },
};
const ORDER: ModelKey[] = ["lr", "berturk", "llm-local", "llm-gpt", "llm-claude"];

const EXAMPLES = [
  { tag: "Ürün yorumu", text: "Ürün elime çok hızlı ulaştı, paketleme özenliydi. Kalitesi fiyatına göre gayet iyi." },
  { tag: "Olumsuzlama", text: "Hiç beğenmedim, anlatıldığı gibi değil. Kumaşı da kalitesiz çıktı." },
  { tag: "İroni", text: "Harika ya, siparişim üç haftadır yolda. Tebrikler gerçekten çok hızlısınız!" },
  { tag: "Film", text: "Senaryo biraz uzun ama oyunculuklar o kadar iyiydi ki sıkılmadan izledim." },
  { tag: "Tweet", text: "pazartesi sabahı yine metrobüste tıkış tıkış offf bıktım bu şehirden" },
  { tag: "Karışık duygu", text: "Otelin konumu süperdi fakat odalar kirliydi ve personel ilgisizdi." },
];

function Step({ n, title, hint }: { n: number; title: string; hint?: string }) {
  return (
    <div className="flex items-baseline gap-2.5">
      <span className="size-6 shrink-0 rounded-full bg-brand-ink text-surface-1 text-xs font-bold flex items-center justify-center translate-y-[-1px]">
        {n}
      </span>
      <h2 className="font-display font-bold text-brand-ink">{title}</h2>
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </div>
  );
}

function Check({ on, color }: { on: boolean; color: string }) {
  return (
    <span
      aria-hidden
      className="size-5 shrink-0 rounded-md border-2 flex items-center justify-center transition-colors"
      style={{ borderColor: on ? color : "var(--border)", background: on ? color : "transparent" }}
    >
      {on && (
        <svg viewBox="0 0 16 16" className="size-3.5" fill="none" stroke="white" strokeWidth="2.5">
          <path d="M3.5 8.5l3 3 6-7" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      )}
    </span>
  );
}

export default function Analyzer() {
  const [text, setText] = useState(EXAMPLES[0].text);
  const [health, setHealth] = useState<Health | null>(null);
  const [selected, setSelected] = useState<ModelKey[]>(["lr", "berturk", "llm-local"]);
  const [results, setResults] = useState<Result[] | null>(null);
  const [pending, setPending] = useState<ModelKey[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [keys, setKeys] = useState<Keys>({ openai: "", anthropic: "" });
  const [remember, setRemember] = useState(false);
  const [showKeys, setShowKeys] = useState(false);
  const [gptModel, setGptModel] = useState("gpt-6-luna");
  const [claudeModel, setClaudeModel] = useState("claude-haiku-5-5");

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((h: Health) => setHealth(h))
      .catch(() => setHealth({ models: null }));
    // Anahtarlar yalnızca bu tarayıcıda tutulur (kullanıcı "hatırla" dediyse localStorage'da).
    // (sunucu ile ilk çizim aynı kalsın diye tarayıcıda, ilk çizimden sonra okunur)
    Promise.resolve().then(() => {
      try {
        const saved = localStorage.getItem(KEY_STORE);
        if (saved) {
          setKeys({ openai: "", anthropic: "", ...JSON.parse(saved) });
          setRemember(true);
        }
      } catch {}
    });
  }, []);

  function updateKeys(next: Keys, rem = remember) {
    setKeys(next);
    try {
      if (rem && (next.openai || next.anthropic)) localStorage.setItem(KEY_STORE, JSON.stringify(next));
      else localStorage.removeItem(KEY_STORE);
    } catch {}
  }

  const isApi = (k: ModelKey) => k === "llm-gpt" || k === "llm-claude";
  const hasKey = (k: ModelKey) =>
    k === "llm-gpt" ? !!keys.openai.trim() : k === "llm-claude" ? !!keys.anthropic.trim() : true;
  const available = (k: ModelKey) => (health?.models?.[k] ?? false) && hasKey(k);
  const toggle = (k: ModelKey) =>
    setSelected((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k]));
  const runnable = selected.filter(available);
  const canRun = !loading && !!text.trim() && runnable.length > 0;

  async function analyze() {
    if (!canRun) return;
    setLoading(true);
    setError(null);
    setPending(runnable);
    setResults(null);
    try {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          models: runnable,
          keys: { openai: keys.openai.trim() || null, anthropic: keys.anthropic.trim() || null },
          gpt_model: gptModel,
          claude_model: claudeModel,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail ?? "Bilinmeyen hata");
      setResults(data.results);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
      setPending([]);
    }
  }

  const voted = (results ?? []).filter((r) => r.label != null);
  const pos = voted.filter((r) => r.label === 1).length;
  const neg = voted.length - pos;
  const keyCount = Number(!!keys.openai) + Number(!!keys.anthropic);

  return (
    <div className="grid lg:grid-cols-[1.05fr_1fr] gap-6 items-start">
      {/* ---------- SOL: girdi ---------- */}
      <div className="card p-5 sm:p-6 space-y-6">
        <section className="space-y-3">
          <Step n={1} title="Metni yaz" hint="ya da bir örnek seç" />
          <div className="relative">
            <label htmlFor="metin" className="sr-only">Analiz edilecek metin</label>
            <textarea
              id="metin"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) analyze();
              }}
              rows={5}
              maxLength={5000}
              className="w-full resize-y rounded-xl border border-line bg-surface-0 p-4 pb-8 text-[16px] leading-relaxed outline-none focus:border-brand focus:ring-4 focus:ring-brand/15 transition"
              placeholder="Örn: Kargo çok gecikti ama ürün güzel…"
            />
            <div className="absolute bottom-2.5 left-4 right-3 flex justify-between text-[11px] text-muted pointer-events-none">
              <span className="tabular-nums">{text.length} / 5000</span>
              {text && (
                <button
                  type="button"
                  onClick={() => setText("")}
                  className="pointer-events-auto hover:text-ink"
                >
                  Temizle
                </button>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLES.map((e) => (
              <button
                key={e.tag}
                type="button"
                onClick={() => setText(e.text)}
                className={`text-xs px-3 py-1.5 rounded-full border transition-colors ${
                  text === e.text
                    ? "border-brand bg-brand/10 text-brand font-medium"
                    : "border-line text-muted hover:text-ink hover:border-ink/30"
                }`}
              >
                {e.tag}
              </button>
            ))}
          </div>
        </section>

        <section className="space-y-3">
          <Step n={2} title="Modelleri seç" hint={`${runnable.length} model hazır`} />
          <div className="grid sm:grid-cols-2 gap-2">
            {ORDER.map((k) => {
              const ok = available(k);
              const serverOk = health?.models?.[k] ?? false;
              const on = ok && selected.includes(k);
              const name = k === "llm-local" && health?.local_llm ? `Yerel LLM · ${health.local_llm}` : META[k].name;
              return (
                <div
                  key={k}
                  className={`relative rounded-xl border p-3 transition-colors ${k === "llm-claude" ? "sm:col-span-2" : ""} ${
                    on ? "bg-surface-1" : "bg-surface-0/60"
                  } ${ok ? "" : "opacity-70"}`}
                  style={{ borderColor: on ? META[k].color : "var(--border)" }}
                >
                  <label className={`flex items-start gap-2.5 ${ok ? "cursor-pointer" : "cursor-not-allowed"}`}>
                    <input
                      type="checkbox"
                      className="sr-only"
                      disabled={!ok}
                      checked={on}
                      onChange={() => toggle(k)}
                    />
                    <Check on={on} color={META[k].color} />
                    <span className="min-w-0">
                      <span className="block text-[10px] uppercase tracking-wider font-semibold" style={{ color: META[k].color }}>
                        {META[k].family}
                      </span>
                      <span className="block font-medium leading-snug">{name}</span>
                      <span className="block text-xs text-muted mt-0.5">
                        {ok
                          ? META[k].desc
                          : isApi(k) && serverOk
                            ? "Önce aşağıdan API anahtarını gir"
                            : k === "llm-local"
                              ? "Ollama açık değil"
                              : "Şu an kullanılamıyor"}
                      </span>
                    </span>
                  </label>
                  {isApi(k) && serverOk && (
                    <select
                      aria-label={`${META[k].name} modeli`}
                      value={k === "llm-gpt" ? gptModel : claudeModel}
                      onChange={(e) => (k === "llm-gpt" ? setGptModel : setClaudeModel)(e.target.value)}
                      className="mt-2.5 w-full rounded-lg border border-line bg-surface-1 px-2 py-1.5 text-xs"
                    >
                      {(k === "llm-gpt" ? health?.gpt_models : health?.claude_models)?.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      ))}
                    </select>
                  )}
                  {isApi(k) && serverOk && (() => {
                    const list = k === "llm-gpt" ? health?.gpt_models : health?.claude_models;
                    const cur = list?.find((m) => m.id === (k === "llm-gpt" ? gptModel : claudeModel));
                    return cur?.price ? (
                      <p className="mt-1 text-[11px] text-muted">
                        Fiyat: {cur.price[0]} $ giriş / {cur.price[1]} $ çıkış (1M belirteç başına)
                      </p>
                    ) : null;
                  })()}
                </div>
              );
            })}
          </div>
          {health && !health.models && (
            <p className="text-sm text-neg rounded-lg bg-neg/10 px-3 py-2">
              Tahmin sunucusu çalışmıyor. Proje klasöründe <code className="font-mono">bash start_app.sh</code> çalıştırın.
            </p>
          )}

          <div className="rounded-xl border border-line">
            <button
              type="button"
              onClick={() => setShowKeys((v) => !v)}
              aria-expanded={showKeys}
              className="w-full flex items-center gap-2 px-3 py-2.5 text-sm text-left"
            >
              <svg viewBox="0 0 20 20" className="size-4 text-muted" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
                <rect x="4" y="9" width="12" height="8" rx="2" />
                <path d="M7 9V6.5a3 3 0 016 0V9" />
              </svg>
              <span className="font-medium">API anahtarları</span>
              <span className="text-muted text-xs">GPT / Claude için</span>
              {keyCount > 0 && (
                <span className="ml-auto text-[11px] font-medium text-pos bg-pos/10 rounded-full px-2 py-0.5">
                  {keyCount} anahtar girildi
                </span>
              )}
              <svg
                viewBox="0 0 20 20"
                className={`size-4 text-muted transition-transform ${keyCount ? "" : "ml-auto"} ${showKeys ? "rotate-180" : ""}`}
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden
              >
                <path d="M5 8l5 5 5-5" />
              </svg>
            </button>
            {showKeys && (
              <div className="px-3 pb-3 space-y-3 border-t border-line pt-3">
                <p className="text-xs text-muted leading-relaxed">
                  Herkes kendi anahtarını girer; ücret anahtarın sahibine yansır. Anahtar yalnızca bu tarayıcıda tutulur,
                  her istekte doğrudan sağlayıcıya iletilir ve sunucuda kaydedilmez.
                </p>
                {(
                  [
                    ["openai", "OpenAI API anahtarı", "sk-..."],
                    ["anthropic", "Anthropic API anahtarı", "sk-ant-..."],
                  ] as const
                ).map(([k, label, ph]) => (
                  <label key={k} className="block">
                    <span className="text-xs font-medium">{label}</span>
                    <input
                      type="password"
                      autoComplete="off"
                      spellCheck={false}
                      value={keys[k]}
                      onChange={(e) => updateKeys({ ...keys, [k]: e.target.value })}
                      placeholder={ph}
                      className="mt-1 w-full rounded-lg border border-line bg-surface-0 px-3 py-2 font-mono text-xs outline-none focus:border-brand focus:ring-4 focus:ring-brand/15"
                    />
                  </label>
                ))}
                <div className="flex items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-xs">
                    <input
                      type="checkbox"
                      checked={remember}
                      onChange={(e) => {
                        setRemember(e.target.checked);
                        updateKeys(keys, e.target.checked);
                      }}
                    />
                    Bu tarayıcıda hatırla
                  </label>
                  {keyCount > 0 && (
                    <button
                      type="button"
                      onClick={() => updateKeys({ openai: "", anthropic: "" })}
                      className="text-xs text-neg hover:underline"
                    >
                      Anahtarları temizle
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>

        <div className="space-y-2">
          <button
            onClick={analyze}
            disabled={!canRun}
            className="w-full rounded-xl bg-brand-ink text-surface-1 py-3 font-semibold disabled:opacity-40 hover:opacity-90 transition flex items-center justify-center gap-2"
          >
            {loading ? (
              <>
                <span className="size-4 rounded-full border-2 border-surface-1/40 border-t-surface-1 animate-spin" aria-hidden />
                Analiz ediliyor…
              </>
            ) : (
              <>Duyguyu analiz et</>
            )}
          </button>
          <p className="text-center text-[11px] text-muted">
            Kısayol: <kbd className="font-mono">⌘</kbd>/<kbd className="font-mono">Ctrl</kbd> + <kbd className="font-mono">Enter</kbd>
          </p>
          {error && <p className="text-sm text-neg rounded-lg bg-neg/10 px-3 py-2">{error}</p>}
        </div>
      </div>

      {/* ---------- SAĞ: sonuçlar ---------- */}
      <div className="space-y-3 lg:sticky lg:top-24" aria-live="polite">
        <Step n={3} title="Sonuçlar" />
        {!results && !loading && <EmptyState />}
        {loading &&
          pending.map((k) => (
            <div key={k} className="card p-4 space-y-3">
              <div className="flex justify-between">
                <div className="skeleton h-4 w-32" />
                <div className="skeleton h-6 w-20 rounded-full" />
              </div>
              <div className="skeleton h-2.5 w-full" />
            </div>
          ))}
        {results && voted.length > 0 && <Verdict pos={pos} neg={neg} />}
        {results?.map((r, i) => (
          <ResultCard key={r.model} r={r} delay={i * 60} />
        ))}
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="card p-6 space-y-4">
      <p className="text-sm text-muted">Sonuçlar burada görünecek. Her model için:</p>
      <ul className="space-y-3 text-sm">
        {[
          ["Karar", "Pozitif mi, negatif mi?"],
          ["Güven", "Modelin olasılığı, negatif–pozitif ölçeğinde"],
          ["Hız ve maliyet", "Yanıt süresi; API modellerinde isteğin ücreti"],
          ["Açıklama", "Lojistik Regresyon'da kararı en çok etkileyen kelimeler"],
        ].map(([t, d]) => (
          <li key={t} className="flex gap-3">
            <span className="mt-1.5 size-1.5 rounded-full bg-brand shrink-0" aria-hidden />
            <span>
              <b className="font-medium">{t}</b> <span className="text-muted">· {d}</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Verdict({ pos, neg }: { pos: number; neg: number }) {
  const total = pos + neg;
  const agree = pos === total || neg === total;
  const majorityPos = pos >= neg;
  return (
    <div
      className={`card p-4 rise flex items-center gap-4 border-l-4 ${agree ? "" : "bg-surface-2"}`}
      style={{ borderLeftColor: agree ? (majorityPos ? "var(--pos)" : "var(--neg)") : "var(--text-secondary)" }}
    >
      <div className="flex-1">
        <div className="font-display font-bold text-lg">
          {agree
            ? `Tüm modeller: ${majorityPos ? "Pozitif" : "Negatif"}`
            : pos === neg
              ? "Modeller ikiye bölündü"
              : `Çoğunluk: ${majorityPos ? "Pozitif" : "Negatif"}`}
        </div>
        <div className="text-xs text-muted">
          {agree
            ? "Kolay bir örnek: bütün yaklaşımlar aynı kararda."
            : "Zor bir örnek: ironi, karışık duygu ya da olumsuzlama olabilir."}
        </div>
      </div>
      <div className="flex gap-1.5 text-xs font-semibold tabular-nums">
        <span className="rounded-full px-2.5 py-1 bg-pos/12 text-pos">▲ {pos}</span>
        <span className="rounded-full px-2.5 py-1 bg-neg/12 text-neg">▼ {neg}</span>
      </div>
    </div>
  );
}

function ResultCard({ r, delay }: { r: Result; delay: number }) {
  const m = META[r.model];
  if (r.error) {
    return (
      <div className="card p-4 text-sm rise flex gap-3 items-start" style={{ animationDelay: `${delay}ms` }}>
        <span className="mt-1 size-2 rounded-full shrink-0" style={{ background: m.color }} aria-hidden />
        <div>
          <b>{m.name}</b>
          <div className="text-neg">{r.error}</div>
        </div>
      </div>
    );
  }
  const isPos = r.label === 1;
  const p = r.prob_pos;
  const conf = p == null ? null : isPos ? p : 1 - p;
  return (
    <div className="card p-4 space-y-3 rise relative overflow-hidden" style={{ animationDelay: `${delay}ms` }}>
      <span className="absolute left-0 top-0 bottom-0 w-1" style={{ background: m.color }} aria-hidden />
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[10px] uppercase tracking-wider font-semibold" style={{ color: m.color }}>
            {m.family}
          </div>
          <div className="font-semibold leading-snug">
            {m.name}
            {r.model_id && (r.model === "llm-gpt" || r.model === "llm-claude" || r.model === "llm-local") && (
              <span className="ml-1.5 text-xs font-normal text-muted font-mono">{r.model_id}</span>
            )}
          </div>
        </div>
        {r.label == null ? (
          <span className="text-sm text-muted">Geçersiz cevap</span>
        ) : (
          <span
            className={`shrink-0 inline-flex items-center gap-1 rounded-full px-3 py-1 text-sm font-semibold ${
              isPos ? "bg-pos/12 text-pos" : "bg-neg/12 text-neg"
            }`}
          >
            {isPos ? "▲ Pozitif" : "▼ Negatif"}
          </span>
        )}
      </div>

      {p != null ? (
        <div>
          <div className="relative h-2 rounded-full bg-gradient-to-r from-neg/25 via-surface-2 to-pos/25">
            <span className="absolute left-1/2 top-[-3px] bottom-[-3px] w-px bg-muted/50" aria-hidden />
            <span
              className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface-1 shadow"
              style={{ left: `${p * 100}%`, background: isPos ? "var(--pos)" : "var(--neg)" }}
              aria-hidden
            />
          </div>
          <div className="flex justify-between text-[11px] text-muted mt-1.5">
            <span>negatif</span>
            <span>
              güven <b className="text-ink font-mono">%{((conf ?? 0) * 100).toFixed(1).replace(".", ",")}</b>
            </span>
            <span>pozitif</span>
          </div>
        </div>
      ) : (
        r.raw != null && (
          <div className="text-xs text-muted">
            LLM olasılık vermez · ham cevap: <span className="font-mono text-ink">“{r.raw}”</span>
          </div>
        )
      )}

      {r.explain && (r.explain.pozitif.length > 0 || r.explain.negatif.length > 0) && (
        <div className="text-xs space-y-1.5">
          <div className="text-muted">Kararı en çok etkileyen kelimeler</div>
          <div className="flex flex-wrap gap-1.5">
            {r.explain.pozitif.map(([w, v]) => (
              <span key={"p" + w} className="rounded-md px-1.5 py-0.5 bg-pos/12 text-pos font-mono" title={`katkı +${v.toFixed(3)}`}>
                +{w}
              </span>
            ))}
            {r.explain.negatif.map(([w, v]) => (
              <span key={"n" + w} className="rounded-md px-1.5 py-0.5 bg-neg/12 text-neg font-mono" title={`katkı ${v.toFixed(3)}`}>
                −{w}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="flex gap-3 text-[11px] text-muted font-mono pt-1 border-t border-line/70">
        <span>süre {r.ms?.toFixed(0)} ms</span>
        <span aria-hidden>·</span>
        {r.usd != null && r.usd > 0 ? (
          <span>ücret {r.usd < 0.001 ? r.usd.toFixed(6) : r.usd.toFixed(4)} $</span>
        ) : (
          <span>ücretsiz</span>
        )}
      </div>
    </div>
  );
}
