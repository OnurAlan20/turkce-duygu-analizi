"use client";

import { useState } from "react";

export const FAMILY_COLOR: Record<string, string> = {
  "Klasik ML": "var(--series-1)",
  "Derin öğrenme": "var(--series-2)",
  LLM: "var(--series-3)",
};

const fmt = (v: number, d = 3) => v.toFixed(d).replace(".", ",");

type Tip = { x: number; y: number; html: React.ReactNode } | null;

function Tooltip({ tip }: { tip: Tip }) {
  if (!tip) return null;
  return (
    <div
      className="pointer-events-none absolute z-10 rounded-md border border-line bg-surface-1 px-2.5 py-1.5 text-xs shadow-lg"
      style={{ left: tip.x + 12, top: tip.y + 12 }}
    >
      {tip.html}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap gap-4 text-xs text-muted">
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm" style={{ background: i.color }} /> {i.label}
        </span>
      ))}
    </div>
  );
}

/** Yatay çubuk grafik: her satır bir model; çubuk rengi model ailesini gösterir. */
export function HBar({
  rows,
  max = 1,
  min = 0,
  digits = 3,
  labelWidth = 130,
}: {
  rows: { label: string; value: number; family: string; note?: string }[];
  max?: number;
  min?: number;
  digits?: number;
  labelWidth?: number;
}) {
  const [tip, setTip] = useState<Tip>(null);
  const W = (v: number) => `${Math.max(0, ((v - min) / (max - min)) * 100)}%`;
  return (
    <div className="relative" onMouseLeave={() => setTip(null)}>
      <div className="space-y-1.5">
        {rows.map((r) => (
          <div
            key={r.label}
            className="grid items-center gap-3 text-sm py-0.5 rounded hover:bg-surface-0"
            style={{ gridTemplateColumns: `minmax(80px, ${labelWidth}px) 1fr 46px` }}
            onMouseMove={(e) => {
              const box = e.currentTarget.parentElement!.parentElement!.getBoundingClientRect();
              setTip({
                x: e.clientX - box.left,
                y: e.clientY - box.top,
                html: (
                  <>
                    <b>{r.label}</b>
                    <div>{r.family}</div>
                    <div className="font-mono">{fmt(r.value, digits)}</div>
                    {r.note && <div className="text-muted">{r.note}</div>}
                  </>
                ),
              });
            }}
          >
            <span className="truncate text-muted">{r.label}</span>
            <div className="h-4 bg-surface-0 rounded-r">
              <div className="h-full rounded-r" style={{ width: W(r.value), background: FAMILY_COLOR[r.family] }} />
            </div>
            <span className="font-mono text-xs text-right">{fmt(r.value, digits)}</span>
          </div>
        ))}
      </div>
      <Tooltip tip={tip} />
    </div>
  );
}

/** Alanlar arası ısı haritası (tek renk tonu, açık→koyu = düşük→yüksek). */
export function Heatmap({ title, labels, m }: { title: string; labels: string[]; m: number[][] }) {
  const [tip, setTip] = useState<Tip>(null);
  const lo = 0.3, hi = 1;
  const bg = (v: number) => {
    const t = Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
    return `color-mix(in oklab, var(--seq-1) ${Math.round(t * 100)}%, var(--seq-0))`;
  };
  return (
    <div className="relative" onMouseLeave={() => setTip(null)}>
      <div className="text-sm font-medium mb-2">{title}</div>
      <div className="grid gap-[2px] text-xs" style={{ gridTemplateColumns: `90px repeat(${labels.length}, 1fr)` }}>
        <div className="text-muted text-[11px] self-end">eğitim ↓ / test →</div>
        {labels.map((l) => (
          <div key={l} className="text-center text-muted pb-1">{l}</div>
        ))}
        {m.map((row, i) => (
          <div key={i} className="contents">
            <div className="text-muted self-center">{labels[i]}</div>
            {row.map((v, j) => {
              const dark = (v - lo) / (hi - lo) > 0.55;
              return (
                <div
                  key={j}
                  className={`h-12 rounded flex items-center justify-center font-mono ${i === j ? "ring-2 ring-ink/40 ring-inset" : ""}`}
                  style={{ background: bg(v), color: dark ? "var(--seq-ink-hi)" : "var(--text-primary)" }}
                  onMouseMove={(e) => {
                    const box = e.currentTarget.closest(".relative")!.getBoundingClientRect();
                    setTip({
                      x: e.clientX - box.left,
                      y: e.clientY - box.top,
                      html: (
                        <>
                          <b>{labels[i]} → {labels[j]}</b>
                          <div>macro-F1 <span className="font-mono">{fmt(v)}</span></div>
                          <div className="text-muted">{i === j ? "alan içi" : "alanlar arası"}</div>
                        </>
                      ),
                    });
                  }}
                >
                  {fmt(v, 2)}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <Tooltip tip={tip} />
    </div>
  );
}

/** Başarı – hız saçılım grafiği (x: log ölçekli ms/örnek, y: ortalama macro-F1). */
export function Scatter({
  points,
}: {
  points: { label: string; x: number; y: number; family: string; cost?: string; showLabel?: boolean }[];
}) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640, H = 320, P = { l: 52, r: 16, t: 14, b: 40 };
  const xs = points.map((p) => Math.log10(p.x));
  const x0 = Math.floor(Math.min(...xs)), x1 = Math.ceil(Math.max(...xs));
  const ys = points.map((p) => p.y);
  const y0 = Math.floor(Math.min(...ys) * 20) / 20, y1 = Math.min(1, Math.ceil(Math.max(...ys) * 20) / 20);
  const sx = (v: number) => P.l + ((Math.log10(v) - x0) / (x1 - x0 || 1)) * (W - P.l - P.r);
  const sy = (v: number) => H - P.b - ((v - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
  const ticksX = Array.from({ length: x1 - x0 + 1 }, (_, i) => x0 + i);
  const ticksY = Array.from({ length: Math.round((y1 - y0) / 0.05) + 1 }, (_, i) => y0 + i * 0.05);
  const h = hover == null ? null : points[hover];
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label="Başarı ve hız karşılaştırması">
        {ticksY.map((t) => (
          <g key={t}>
            <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
            <text x={P.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="var(--text-secondary)">{fmt(t, 2)}</text>
          </g>
        ))}
        {ticksX.map((t) => (
          <text key={t} x={sx(10 ** t)} y={H - P.b + 16} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            {10 ** t >= 1 ? `${10 ** t}` : `${(10 ** t).toString().replace(".", ",")}`}
          </text>
        ))}
        <text x={(W + P.l) / 2} y={H - 6} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
          Örnek başına tahmin süresi (ms, log ölçek) →
        </text>
        <text x={14} y={(H - P.b) / 2} fontSize="11" fill="var(--text-secondary)" transform={`rotate(-90 14 ${(H - P.b) / 2})`} textAnchor="middle">
          Ortalama macro-F1
        </text>
        {points.map((p, i) => (
          <g key={p.label} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
            <circle cx={sx(p.x)} cy={sy(p.y)} r={14} fill="transparent" />
            <circle cx={sx(p.x)} cy={sy(p.y)} r={hover === i ? 7 : 5.5} fill={FAMILY_COLOR[p.family]} stroke="var(--surface-1)" strokeWidth={2} />
            {p.showLabel !== false && (
              <text
                x={sx(p.x) > W * 0.72 ? sx(p.x) - 9 : sx(p.x) + 9}
                y={sy(p.y) - 7}
                textAnchor={sx(p.x) > W * 0.72 ? "end" : "start"}
                fontSize="11"
                fill="var(--text-primary)"
              >
                {p.label}
              </text>
            )}
          </g>
        ))}
      </svg>
      {h && (
        <div
          className="pointer-events-none absolute rounded-md border border-line bg-surface-1 px-2.5 py-1.5 text-xs shadow-lg"
          style={{ left: `${(sx(h.x) / W) * 100}%`, top: `${(sy(h.y) / H) * 100}%`, transform: "translate(12px, 12px)" }}
        >
          <b>{h.label}</b> <span className="text-muted">· {h.family}</span>
          <div>macro-F1 <span className="font-mono">{fmt(h.y)}</span></div>
          <div>{h.x < 1 ? h.x.toFixed(3).replace(".", ",") : h.x.toFixed(0)} ms/örnek</div>
          {h.cost && <div>{h.cost}</div>}
        </div>
      )}
    </div>
  );
}

/** Öğrenme eğrisi: x eğitim örneği sayısı, y macro-F1; birden çok seri. */
export function Lines({
  series,
}: {
  series: { label: string; color: string; pts: { x: number; y: number }[] }[];
}) {
  const [hx, setHx] = useState<number | null>(null);
  const W = 560, H = 260, P = { l: 48, r: 70, t: 12, b: 36 };
  const allX = series.flatMap((s) => s.pts.map((p) => p.x));
  const allY = series.flatMap((s) => s.pts.map((p) => p.y));
  const xMin = Math.min(...allX), xMax = Math.max(...allX);
  const y0 = Math.floor(Math.min(...allY) * 20) / 20, y1 = Math.ceil(Math.max(...allY) * 20) / 20;
  const sx = (v: number) => P.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - P.l - P.r);
  const sy = (v: number) => H - P.b - ((v - y0) / (y1 - y0)) * (H - P.t - P.b);
  const xsUnique = [...new Set(allX)].sort((a, b) => a - b);
  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        role="img"
        aria-label="Öğrenme eğrisi"
        onMouseLeave={() => setHx(null)}
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - r.left) / r.width) * W;
          let best = xsUnique[0];
          for (const x of xsUnique) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
          setHx(best);
        }}
      >
        {Array.from({ length: Math.round((y1 - y0) / 0.05) + 1 }, (_, i) => y0 + i * 0.05).map((t) => (
          <g key={t}>
            <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
            <text x={P.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="var(--text-secondary)">{fmt(t, 2)}</text>
          </g>
        ))}
        {xsUnique.map((x) => (
          <text key={x} x={sx(x)} y={H - P.b + 16} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            {x >= 1000 ? `${(x / 1000).toFixed(x % 1000 ? 1 : 0).replace(".", ",")}k` : x}
          </text>
        ))}
        {hx != null && <line x1={sx(hx)} x2={sx(hx)} y1={P.t} y2={H - P.b} stroke="var(--text-secondary)" strokeDasharray="3 3" />}
        {series.map((s) => (
          <g key={s.label}>
            <polyline
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              points={s.pts.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")}
            />
            {s.pts.map((p) => (
              <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={hx === p.x ? 5 : 3.5} fill={s.color} stroke="var(--surface-1)" strokeWidth={1.5} />
            ))}
            <text x={sx(s.pts.at(-1)!.x) + 8} y={sy(s.pts.at(-1)!.y) + 4} fontSize="11" fill="var(--text-primary)">{s.label}</text>
          </g>
        ))}
      </svg>
      {hx != null && (
        <div className="pointer-events-none absolute top-1 rounded-md border border-line bg-surface-1 px-2.5 py-1.5 text-xs shadow-lg" style={{ left: `${(sx(hx) / W) * 100}%`, transform: "translateX(10px)" }}>
          <b>{hx.toLocaleString("tr-TR")} eğitim örneği</b>
          {series.map((s) => {
            const p = s.pts.find((q) => q.x === hx);
            return p ? (
              <div key={s.label} className="flex items-center gap-1.5">
                <span className="size-2 rounded-full" style={{ background: s.color }} /> {s.label}: <span className="font-mono">{fmt(p.y)}</span>
              </div>
            ) : null;
          })}
        </div>
      )}
    </div>
  );
}
