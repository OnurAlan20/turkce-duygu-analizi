import type { Metadata } from "next";
import { Geist, Geist_Mono, Space_Grotesk } from "next/font/google";
import Link from "next/link";
import Logo from "@/components/Logo";
import Nav from "@/components/Nav";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin", "latin-ext"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin", "latin-ext"] });
const space = Space_Grotesk({ variable: "--font-space", subsets: ["latin", "latin-ext"] });

export const metadata: Metadata = {
  title: "Türkçe Duygu Analizi — Klasik ML, Derin Öğrenme ve LLM",
  description: "Türkçe metinlerde duygu analizi: klasik makine öğrenmesi, BERTurk ve büyük dil modellerinin karşılaştırması.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="tr" className={`${geistSans.variable} ${geistMono.variable} ${space.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col font-sans">
        <header className="border-b border-line bg-surface-1/85 backdrop-blur sticky top-0 z-20">
          <div className="mx-auto max-w-6xl px-5 h-16 flex items-center gap-3 sm:gap-6">
            <Link href="/" className="flex items-center gap-2.5 shrink-0">
              <Logo />
              <span className="leading-tight hidden sm:block">
                <span className="font-display font-bold text-brand-ink block">Duygu Analizi</span>
                <span className="text-[11px] text-muted block">Türkçe · ML · BERTurk · LLM</span>
              </span>
            </Link>
            <Nav />
          </div>
        </header>
        <main className="flex-1 mx-auto w-full max-w-6xl px-5 py-10">{children}</main>
        <footer className="border-t border-line text-xs text-muted bg-surface-1">
          <div className="mx-auto max-w-6xl px-5 py-5 flex flex-wrap gap-2 justify-between">
            <span>Muharrem Onur Alan · Ankara Üniversitesi Bilgisayar Mühendisliği · Yapay Zeka Dersi Dönem Projesi</span>
            <span>Aralık 2026</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
