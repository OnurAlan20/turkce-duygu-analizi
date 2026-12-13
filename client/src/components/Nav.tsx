"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/", label: "Canlı Analiz" },
  { href: "/sonuclar", label: "Deney Sonuçları" },
  { href: "/hakkinda", label: "Proje Hakkında" },
];

export default function Nav() {
  const path = usePathname();
  return (
    <nav aria-label="Ana menü" className="flex gap-1 text-sm overflow-x-auto">
      {NAV.map((n) => {
        const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
        return (
          <Link
            key={n.href}
            href={n.href}
            aria-current={active ? "page" : undefined}
            className={`whitespace-nowrap px-3 py-1.5 rounded-lg transition-colors ${
              active ? "bg-brand-ink text-surface-1 font-medium" : "text-muted hover:text-ink hover:bg-surface-2"
            }`}
          >
            {n.label}
          </Link>
        );
      })}
    </nav>
  );
}
