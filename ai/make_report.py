"""Tüm sonuç dosyalarını birleştirir (ai/ klasöründen çalıştırın):
  - outputs/figures/*.pdf|png : makale ve sunum şekilleri
  - outputs/tables/*.tex : makale tabloları (sayılar elle kopyalanmaz, doğrudan sonuç dosyalarından üretilir)
  - ../client/src/data/summary.json : arayüzdeki sonuç paneli verisi
  - results/summary.json : aynı özet
  --makale KLASÖR verilirse şekiller ve tablolar makale klasörüne (figures/, tables/) kopyalanır.
Eksik sonuç dosyaları atlanır, böylece betik her aşamada çalıştırılabilir.
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score  # noqa: E402

DOMAINS = ["urun", "humir", "tweet"]
DNAME = {"urun": "Ürün", "humir": "Film/Otel", "tweet": "Tweet"}
C = {"Klasik ML": "#257de0", "Derin öğrenme": "#f47230", "LLM": "#00b894"}
ap = argparse.ArgumentParser()
ap.add_argument("--makale", help="şekil ve tabloların kopyalanacağı makale klasörü (main.tex'in olduğu yer)")
ARGS = ap.parse_args()
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec", "axes.axisbelow": True,
                     "font.family": "DejaVu Sans", "savefig.bbox": "tight", "savefig.dpi": 200})


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def tr(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


classical = jload("results/classical.json")
berturk = jload("results/berturk.json")
distil = jload("results/distilberturk.json")
bilstm = jload("results/bilstm.json")
karma = jload("results/karma.json")
if berturk and berturk.get("quick"):
    berturk = None  # hızlı deneme sonucu raporlanmaz
if distil and distil.get("quick"):
    distil = None

# ---------- veri istatistikleri (kesin sayılar data/*.csv'den) ----------
stats = []
for d in DOMAINS:
    tr_df = pd.read_csv(f"data/{d}_train.csv").dropna(); te_df = pd.read_csv(f"data/{d}_test.csv").dropna()
    stats.append({"alan": d, "ad": DNAME[d], "n_train": len(tr_df), "n_test": len(te_df),
                  "pos_train": float(tr_df.label.mean()), "pos_test": float(te_df.label.mean()),
                  "ort_karakter": float(tr_df.text.astype(str).str.len().mean()),
                  "ort_kelime": float(tr_df.text.astype(str).str.split().str.len().mean())})

# ---------- alan içi: model başına satırlar ----------
rows = []  # model, family, alan, accuracy, macro_f1, egitim_sn, ms
if classical:
    for r in classical["in_domain"]:
        if r["oznitelik"] == "kelime+karakter" or r["model"] == "Naive Bayes":
            name = {"Naive Bayes": "Naive Bayes", "Lojistik Regresyon": "Lojistik Regresyon",
                    "Lineer SVM": "Lineer SVM", "Rastgele Orman": "Rastgele Orman"}[r["model"]]
            if r["oznitelik"] != "kelime+karakter":
                continue
            rows.append({"model": name, "family": "Klasik ML", "alan": r["alan"], "accuracy": r["accuracy"],
                         "macro_f1": r["macro_f1"], "egitim_sn": r["egitim_sn"], "ms": r["tahmin_ms_ornek"]})
for res, name in [(bilstm, "BiLSTM"), (distil, "DistilBERTurk"), (berturk, "BERTurk")]:
    if res:
        for r in res["in_domain"]:
            rows.append({"model": name, "family": "Derin öğrenme", "alan": r["alan"], "accuracy": r["accuracy"],
                         "macro_f1": r["macro_f1"], "egitim_sn": r["egitim_sn"], "ms": r["tahmin_ms_ornek"]})
ind = pd.DataFrame(rows)

# ---------- LLM sonuçları ----------
LLM_NAME = {"qwen2.5:7b": "Qwen2.5-7B", "llama3.2:3b": "Llama-3.2-3B", "claude-haiku-5-5": "Claude Haiku 5.5",
            "claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5", "gpt-6-luna": "GPT-6 Luna",
            "gpt-6.1-terra": "GPT-6.1 Terra", "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.3-astra": "GPT-6.3 Astra"}
llm_rows = []
for p in sorted(glob.glob("results/llm/*.json")):
    if "__n" in os.path.basename(p):
        continue  # hızlı denemeler
    j = json.load(open(p))
    for r in j["domains"]:
        llm_rows.append({"model": LLM_NAME.get(j["model"], j["model"]), "mode": j["mode"], "provider": j["provider"],
                         "family": "LLM", "alan": r["alan"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                         "ms": r["ms_ornek"], "usd_1000": r["usd_1000"], "invalid": r["invalid"], "n": r["n"],
                         "preds": r["preds"]})
llm = pd.DataFrame(llm_rows)

# ---------- 300'lük alt kümede tüm modeller (adil karşılaştırma) ----------
subset_rows = []
subsets = {d: pd.read_csv(f"data/{d}_llm_subset.csv") for d in DOMAINS if os.path.exists(f"data/{d}_llm_subset.csv")}


def subset_metric(domain, preds_full):
    """Tam test kümesindeki tahminlerden alt kümeye karşılık gelenleri seçip macro-F1 hesaplar."""
    te = pd.read_csv(f"data/{domain}_test.csv").dropna().reset_index(drop=True)
    pos = {t: i for i, t in enumerate(te.text)}
    sub = subsets[domain]
    idx = [pos[t] for t in sub.text]
    p = np.array(preds_full)[idx]
    return f1_score(sub.label, p, average="macro"), accuracy_score(sub.label, p)


if subsets:
    for res, name, fam in [(bilstm, "BiLSTM", "Derin öğrenme"), (distil, "DistilBERTurk", "Derin öğrenme"),
                           (berturk, "BERTurk", "Derin öğrenme")]:
        if res:
            for r in res["in_domain"]:
                if r["alan"] in subsets and "preds" in r:
                    f, a = subset_metric(r["alan"], r["preds"])
                    subset_rows.append({"model": name, "family": fam, "alan": r["alan"], "macro_f1": f, "accuracy": a})
    lr_sub = jload("results/lr_subset_preds.json")
    if lr_sub:
        for d, pr in lr_sub.items():
            f, a = subset_metric(d, pr)
            subset_rows.append({"model": "Lojistik Regresyon", "family": "Klasik ML", "alan": d, "macro_f1": f, "accuracy": a})
    for r in llm_rows:
        subset_rows.append({"model": f"{r['model']} ({r['mode']})", "family": "LLM", "alan": r["alan"],
                            "macro_f1": r["macro_f1"], "accuracy": r["accuracy"]})
sub = pd.DataFrame(subset_rows)

# ---------- alanlar arası matrisleri ----------
def cross_matrix(res):
    m = np.zeros((3, 3))
    for r in res["cross_domain"]:
        m[DOMAINS.index(r["egitim"]), DOMAINS.index(r["test"])] = r["macro_f1"]
    return m


cross = {}
if classical:
    cross["Lojistik Regresyon"] = cross_matrix(classical)
for res, name in [(bilstm, "BiLSTM"), (berturk, "BERTurk")]:
    if res:
        cross[name] = cross_matrix(res)

# ======================= ŞEKİLLER =======================
# 1) alan içi macro-F1 gruplu çubuk
if len(ind):
    models = list(dict.fromkeys(ind.model))
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    w = 0.8 / len(models)
    shades = {"Klasik ML": ["#9dc8f7", "#519ced", "#257de0", "#0f4a96"], "Derin öğrenme": ["#f9b48d", "#f47230", "#b84a12"]}
    fam_count = {}
    for i, m in enumerate(models):
        fam = ind[ind.model == m].family.iloc[0]
        k = fam_count.get(fam, 0); fam_count[fam] = k + 1
        col = shades[fam][k % len(shades[fam])]
        vals = [ind[(ind.model == m) & (ind.alan == d)].macro_f1.mean() for d in DOMAINS]
        ax.bar(np.arange(3) + (i - (len(models) - 1) / 2) * w, vals, w * 0.92, label=m, color=col)
    ax.set_xticks(range(3), [DNAME[d] for d in DOMAINS]); ax.set_ylabel("Macro-F1"); ax.set_ylim(0.4, 1)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.savefig("outputs/figures/alan_ici_macro_f1.pdf"); fig.savefig("outputs/figures/alan_ici_macro_f1.png"); plt.close(fig)

# 2) urun alanında doğruluk vs macro-F1
if classical:
    u = [r for r in classical["in_domain"] if r["alan"] == "urun" and r["oznitelik"] == "kelime+karakter"]
    if berturk:
        u += [{**r, "model": "BERTurk"} for r in berturk["in_domain"] if r["alan"] == "urun"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(u))
    ax.bar(x - 0.2, [r["accuracy"] for r in u], 0.38, label="Doğruluk", color="#9dc8f7")
    ax.bar(x + 0.2, [r["macro_f1"] for r in u], 0.38, label="Macro-F1", color="#0f4a96")
    ax.axhline(stats[0]["pos_test"], ls="--", color="#666", lw=1)
    ax.text(len(u) - 0.5, stats[0]["pos_test"] + 0.012, f"hep 'pozitif' demek: %{100*stats[0]['pos_test']:.1f}".replace(".", ","), fontsize=7, ha="right", color="#666")
    ax.set_xticks(x, [r["model"].replace("Lojistik Regresyon", "LR").replace("Rastgele Orman", "RO")
                      .replace("Lineer SVM", "SVM").replace("Naive Bayes", "NB") for r in u])
    ax.set_ylim(0.4, 1.02); ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.savefig("outputs/figures/urun_dogruluk_vs_f1.pdf"); fig.savefig("outputs/figures/urun_dogruluk_vs_f1.png"); plt.close(fig)

# 3) alanlar arası ısı haritaları
if cross:
    fig, axes = plt.subplots(1, len(cross), figsize=(2.3 * len(cross), 2.3))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, cross.items()):
        ax.imshow(m, cmap="Blues", vmin=0.3, vmax=1); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, tr(m[i, j], 2), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.7 else "black", fontweight="bold" if i == j else None)
        ax.set_xticks(range(3), [DNAME[d] for d in DOMAINS], fontsize=7)
        ax.set_yticks(range(3), [DNAME[d] for d in DOMAINS], fontsize=7)
        ax.set_title(name, fontsize=9); ax.set_xlabel("test", fontsize=7)
    axes[0].set_ylabel("eğitim", fontsize=7)
    fig.tight_layout(); fig.savefig("outputs/figures/alanlar_arasi.pdf"); fig.savefig("outputs/figures/alanlar_arasi.png"); plt.close(fig)

# 4) öğrenme eğrisi
if classical:
    lc = pd.DataFrame(classical["learning_curve"])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for d, col in [("humir", "#257de0"), ("tweet", "#f47230")]:
        s = lc[lc.alan == d]
        ax.plot(s.n_train, s.macro_f1, "o-", color=col, label=DNAME[d], lw=2, ms=4)
    ax.set_xscale("log"); ax.set_xlabel("Eğitim örneği sayısı"); ax.set_ylabel("Macro-F1 (LR)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig("outputs/figures/ogrenme_egrisi.pdf"); fig.savefig("outputs/figures/ogrenme_egrisi.png"); plt.close(fig)

# 5) karışıklık matrisleri (urun alanı: LR ve BERTurk)
cms = []
if classical:
    r = next(r for r in classical["in_domain"] if r["alan"] == "urun" and r["oznitelik"] == "kelime+karakter"
             and r["model"] == "Lojistik Regresyon")
    cms.append(("LR", r["cm"]))
if berturk:
    cms.append(("BERTurk", next(r for r in berturk["in_domain"] if r["alan"] == "urun")["cm"]))
if cms:
    fig, axes = plt.subplots(1, len(cms), figsize=(2.2 * len(cms), 2.1)); axes = np.atleast_1d(axes)
    for ax, (n, cm) in zip(axes, cms):
        cm = np.array(cm); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] / cm[i].sum() > 0.6 else "black")
        ax.set_xticks([0, 1], ["neg", "poz"]); ax.set_yticks([0, 1], ["neg", "poz"])
        ax.set_title(f"{n} (Ürün)", fontsize=9); ax.set_xlabel("tahmin", fontsize=7)
    axes[0].set_ylabel("gerçek", fontsize=7)
    fig.tight_layout(); fig.savefig("outputs/figures/karisiklik_urun.pdf"); fig.savefig("outputs/figures/karisiklik_urun.png"); plt.close(fig)

# 6) başarı - hız (alt küme macro-F1 ortalaması vs ms/örnek)
speed = []
for m, g in ind.groupby("model", sort=False) if len(ind) else []:
    speed.append({"model": m, "family": g.family.iloc[0], "f1": g.macro_f1.mean(), "ms": g.ms.mean(),
                  "egitim_sn": g.egitim_sn.sum(), "usd_1000": 0.0})
if len(llm):
    for (m, mode), g in llm.groupby(["model", "mode"], sort=False):
        speed.append({"model": f"{m} ({mode})", "family": "LLM", "f1": g.macro_f1.mean(), "ms": g.ms.mean(),
                      "egitim_sn": 0.0, "usd_1000": g.usd_1000.mean()})
speed = pd.DataFrame(speed)
if len(speed):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for _, r in speed.iterrows():
        ax.scatter(max(r.ms, 1e-3), r.f1, color=C[r.family], s=28, zorder=3, edgecolor="white")
        ax.annotate(r.model.replace("Lojistik Regresyon", "LR").replace(" (few-shot)", " FS").replace(" (zero-shot)", " ZS"),
                    (max(r.ms, 1e-3), r.f1), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("Örnek başına tahmin süresi (ms, log)"); ax.set_ylabel("Ort. macro-F1")
    for fam, col in C.items():
        ax.scatter([], [], color=col, label=fam, s=20)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.savefig("outputs/figures/basari_hiz.pdf"); fig.savefig("outputs/figures/basari_hiz.png"); plt.close(fig)

# ======================= TABLOLAR (LaTeX) =======================
def best(series):
    return series.max()


with open("outputs/tables/veri.tex", "w") as f:
    for s in stats:
        f.write(f"{s['ad']} & {s['n_train']:,} & {s['n_test']:,} & \\%{tr(100*s['pos_train'],1)} & "
                f"{s['ort_kelime']:.0f} \\\\\n".replace(",", "."))
# NOT: sayılarda binlik ayırıcı nokta, ondalık virgül (Türkçe). Yukarıdaki replace yüzdeyi bozmasın diye:
with open("outputs/tables/veri.tex", "w") as f:
    for s in stats:
        f.write(f"{s['ad']} & {s['n_train']:,}".replace(",", ".") + f" & {s['n_test']:,}".replace(",", ".") +
                f" & \\%{tr(100*s['pos_train'],1)} & {s['ort_kelime']:.0f} \\\\\n")

if len(ind):
    with open("outputs/tables/alan_ici.tex", "w") as f:
        piv_f = ind.pivot_table(index="model", columns="alan", values="macro_f1", sort=False)
        piv_a = ind.pivot_table(index="model", columns="alan", values="accuracy", sort=False)
        fam_prev = None
        for m in piv_f.index:
            fam = ind[ind.model == m].family.iloc[0]
            if fam_prev and fam != fam_prev:
                f.write("\\midrule\n")
            fam_prev = fam
            cells = []
            for d in DOMAINS:
                v = piv_f.loc[m, d]; a = piv_a.loc[m, d]
                s = tr(v)
                if np.isclose(v, piv_f[d].max()):
                    s = f"\\textbf{{{s}}}"
                cells.append(f"{s} & {tr(a)}")
            f.write(f"{m} & " + " & ".join(cells) + f" & {tr(piv_f.loc[m].mean())} \\\\\n")

if len(speed):
    with open("outputs/tables/maliyet.tex", "w") as f:
        # makalede yer sınırı: LLM'ler yalnızca sıfır-örnekli (az-örnekli sonuçlar metinde ve arayüzde)
        for _, r in speed.iterrows():
            if "(few-shot)" in r.model:
                continue
            if r.family == "LLM" and not getattr(f, "_llm", False):
                f.write("\\midrule\n"); f._llm = True
            r = r.copy(); r["model"] = r.model.replace(" (zero-shot)", "")
            tsec = "--" if r.egitim_sn == 0 else (f"{r.egitim_sn:.1f}".replace(".", ",") + " sn" if r.egitim_sn < 120
                                                  else f"{r.egitim_sn/60:.1f}".replace(".", ",") + " dk")
            ms = (f"{r.ms:.3f}" if r.ms < 1 else f"{r.ms:.1f}" if r.ms < 100 else f"{r.ms:.0f}").replace(".", ",")
            usd = "0" if r.usd_1000 == 0 else (f"{r.usd_1000:.3f}" if r.usd_1000 < 0.1 else f"{r.usd_1000:.2f}").replace(".", ",")
            fam = {"Klasik ML": "Klasik", "Derin öğrenme": "Derin"}.get(r.family, r.family)
            f.write(f"{r.model} & {fam} & {tr(r.f1)} & {tsec} & {ms} & {usd} \\\\\n")

if len(sub):
    with open("outputs/tables/alt_kume.tex", "w") as f:
        piv = sub.pivot_table(index="model", columns="alan", values="macro_f1", sort=False)
        piv = piv.loc[sorted(piv.index, key=lambda m: (0 if m == "Lojistik Regresyon" else 1 if "LLM" not in sub[sub.model == m].family.iloc[0] else 2))]
        piv = piv.loc[[m for m in piv.index if "(few-shot)" not in m]]
        first_llm = True
        for m in piv.index:
            if "(zero-shot)" in m and first_llm:
                f.write("\\midrule\n"); first_llm = False
            cells = []
            for d in DOMAINS:
                v = piv.loc[m, d] if d in piv.columns else np.nan
                s = "--" if np.isnan(v) else tr(v)
                if not np.isnan(v) and np.isclose(v, piv[d].max()):
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            f.write(f"{m.replace(' (zero-shot)', '')} & " + " & ".join(cells) + f" & {tr(np.nanmean(piv.loc[m].values))} \\\\\n")

if karma:
    with open("outputs/tables/karma.tex", "w") as f:
        for key, name in [("lr", "Lojistik Regresyon"), ("berturk", "BERTurk")]:
            if key in karma:
                tek = cross.get(name)
                vals = {r["alan"]: r["macro_f1"] for r in karma[key]}
                diag = [tek[i, i] for i in range(3)] if tek is not None else [np.nan] * 3
                f.write(f"{name} (alan içi) & " + " & ".join(tr(v) for v in diag) + " \\\\\n")
                f.write(f"{name} (karma) & " + " & ".join(tr(vals[d]) for d in DOMAINS) + " \\\\\n")

# ======================= ÖZET JSON =======================
summary = {
    "domains": stats,
    "in_domain": ind.to_dict("records") if len(ind) else [],
    "cross": {k: v.round(4).tolist() for k, v in cross.items()},
    "learning_curve": classical["learning_curve"] if classical else [],
    "llm": [{k: v for k, v in r.items() if k != "preds"} for r in llm_rows],
    "subset": sub.to_dict("records") if len(sub) else [],
    "speed": speed.to_dict("records") if len(speed) else [],
    "karma": karma or {},
    "urun_acc_vs_f1": [{"model": r["model"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]}
                        for r in classical["in_domain"] if r["alan"] == "urun"] if classical else [],
}
for k in ("karma",):
    for kk in summary[k]:
        for r in summary[k][kk]:
            r.pop("cm", None)
os.makedirs("../client/src/data", exist_ok=True)
for p in ["results/summary.json", "../client/src/data/summary.json"]:
    json.dump(summary, open(p, "w"), ensure_ascii=False, indent=1, default=float)
print("Rapor üretildi:", len(ind), "alan içi satır,", len(llm_rows), "LLM satırı,", len(sub), "alt küme satırı")

if ARGS.makale:
    for sub_dir in ("figures", "tables"):
        dst = os.path.join(ARGS.makale, sub_dir)
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(f"outputs/{sub_dir}/*"):
            shutil.copy2(f, dst)
    print("Makale klasörüne kopyalandı:", ARGS.makale)
