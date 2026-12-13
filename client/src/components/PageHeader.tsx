export default function PageHeader({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string;
  title: React.ReactNode;
  children?: React.ReactNode;
}) {
  return (
    <header className="space-y-3 max-w-3xl">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="font-display text-3xl sm:text-4xl font-bold leading-tight text-brand-ink">{title}</h1>
      {children && <div className="text-muted leading-relaxed">{children}</div>}
    </header>
  );
}
