/** Proje logosu: biri gülen, biri üzgün iki yüz çizgisi (pozitif / negatif). */
export default function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="9" fill="var(--brand-ink)" />
      <path d="M7 13.5c1.6 2.6 4.4 2.6 6 0" stroke="var(--series-3)" strokeWidth="2.4" strokeLinecap="round" fill="none" />
      <path d="M19 15.5c1.6-2.6 4.4-2.6 6 0" stroke="var(--series-2)" strokeWidth="2.4" strokeLinecap="round" fill="none" />
      <path d="M9 22h14" stroke="var(--series-1)" strokeWidth="2.4" strokeLinecap="round" />
    </svg>
  );
}
