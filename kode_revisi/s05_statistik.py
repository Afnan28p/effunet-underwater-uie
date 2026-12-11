# -*- coding: utf-8 -*-
"""
05 — Statistik (R2-4, R1-1, R1-4/R2-5, R2-6). Membaca CSV per citra dari 01/03/04 dan checkpoint revisi.

Per skenario (tiga seed):
  rata-rata, SD sampel (ddof=1), IK 95% berbasis distribusi t (df = n-1 = 2), juga SD populasi (ddof=0)
  agar perbedaannya dengan Table 3 lama terlihat.
Uji berpasangan per citra:
  nilai tiap citra dirata-ratakan atas tiga seed per skenario, lalu
  - Wilcoxon signed-rank dua sisi (scipy.stats.wilcoxon),
  - bootstrap 10.000 kali untuk IK 95% selisih rata-rata,
  - koreksi Holm untuk semua uji dalam satu keluarga (dataset x kelompok perbandingan),
  - uji per seed (seed yang sama dipasangkan) sebagai pemeriksaan konsistensi arah.
Keluaran: hasil_revisi/05_statistik/*.csv dan 05_ringkasan_statistik.md
"""
import os, re, glob, json
import numpy as np, pandas as pd
from scipy import stats
import revisi_common as C

FR = ["MSE", "PSNR", "SSIM7", "SSIM11", "LPIPS", "dE2000"]
NR = ["UIQM", "UICM", "UISM", "UIConM", "UCIQE", "sigma_c", "con_l", "mu_s"]
LEBIH_KECIL_LEBIH_BAIK = {"MSE", "LPIPS", "dE2000"}
SEEDS = [42, 43, 44]
SKENARIO = {   # nama skenario -> pola run_id (format dengan seed)
    "AdamW": "ADAMW-S{}", "Adam": "ADAM-S{}", "SGD+momentum": "SGDM-S{}",
    "Adam (encoder acak)": "ABL-RAND-ADAM-S{}", "Adam (encoder dibekukan)": "ABL-FROZ-ADAM-S{}",
}
PERBANDINGAN = {
    "optimizer": [("Adam", "AdamW"), ("Adam", "SGD+momentum"), ("AdamW", "SGD+momentum")],
    "ablasi": [("Adam", "Adam (encoder acak)"), ("Adam", "Adam (encoder dibekukan)"),
               ("Adam (encoder dibekukan)", "Adam (encoder acak)")],
}
DATASET_FR = ["val", "euvptest", "uieb890"]
DATASET_NR = ["unpairedA", "uiebchal60"]
B_BOOT = 10000


def baca(tag, metode):
    p = os.path.join(C.out_dir("per_citra"), f"{tag}__{metode}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def bootstrap_ci(d, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    means = d[rng.integers(0, n, size=(B, n))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ringkas_skenario(tag, metrik):
    """Tabel rata-rata per run lalu per skenario (mean, SD ddof=1, IK95% t, SD ddof=0)."""
    baris = []
    for sk, pola in SKENARIO.items():
        nilai = {m: [] for m in metrik}; ada = []
        for s in SEEDS:
            df = baca(tag, pola.format(s))
            if df is None:
                continue
            ada.append(s)
            for m in metrik:
                nilai[m].append(df[m].mean())
        if len(ada) < 2:
            continue
        r = {"dataset": tag, "skenario": sk, "n_seed": len(ada)}
        for m in metrik:
            v = np.array(nilai[m]); n = len(v)
            sd1 = v.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * sd1 / np.sqrt(n)
            r.update({f"{m}_mean": v.mean(), f"{m}_sd": sd1, f"{m}_ci_lo": v.mean() - h,
                      f"{m}_ci_hi": v.mean() + h, f"{m}_sd_pop": v.std(ddof=0),
                      f"{m}_per_seed": ";".join(f"{x:.6g}" for x in v)})
        baris.append(r)
    for ref in ("IDENTITY", "ANCUTI"):
        df = baca(tag, ref)
        if df is not None:
            r = {"dataset": tag, "skenario": ref, "n_seed": 0}
            for m in metrik:
                if m in df:
                    r[f"{m}_mean"] = df[m].mean(); r[f"{m}_sd_citra"] = df[m].std(ddof=1)
            baris.append(r)
    return pd.DataFrame(baris)


def per_citra_skenario(tag, sk, m):
    """Nilai per citra dirata-ratakan atas seed yang ada -> Series terindeks 'i'."""
    vals = []
    for s in SEEDS:
        df = baca(tag, SKENARIO[sk].format(s))
        if df is not None:
            vals.append(df.set_index("i")[m])
    return pd.concat(vals, axis=1).mean(1) if vals else None


def uji_berpasangan(tag, metrik, keluarga):
    baris = []
    for a, b in PERBANDINGAN[keluarga]:
        for m in metrik:
            xa, xb = per_citra_skenario(tag, a, m), per_citra_skenario(tag, b, m)
            if xa is None or xb is None:
                continue
            idx = xa.index.intersection(xb.index)
            d = (xa[idx] - xb[idx]).to_numpy()
            if np.allclose(d, 0):
                continue
            w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            lo, hi = bootstrap_ci(d)
            baik = (d < 0) if m in LEBIH_KECIL_LEBIH_BAIK else (d > 0)
            # konsistensi per seed
            arah = []
            for s in SEEDS:
                da, db = baca(tag, SKENARIO[a].format(s)), baca(tag, SKENARIO[b].format(s))
                if da is None or db is None:
                    continue
                ds = (da.set_index("i")[m] - db.set_index("i")[m]).dropna().to_numpy()
                ps = stats.wilcoxon(ds).pvalue if not np.allclose(ds, 0) else 1.0
                arah.append(f"S{s}: d={ds.mean():+.4g}, p={ps:.2g}")
            baris.append({"dataset": tag, "keluarga": keluarga, "A": a, "B": b, "metrik": m, "n_citra": len(d),
                          "mean_A": float(xa[idx].mean()), "mean_B": float(xb[idx].mean()),
                          "selisih_mean_A_min_B": float(d.mean()), "median_selisih": float(np.median(d)),
                          "boot_ci95_lo": lo, "boot_ci95_hi": hi,
                          "persen_citra_A_lebih_baik": 100 * float(baik.mean()),
                          "wilcoxon_W": float(w.statistic), "p": float(w.pvalue), "per_seed": " | ".join(arah)})
    df = pd.DataFrame(baris)
    if len(df):
        df["p_holm"] = holm(df["p"].to_numpy())
        df["signifikan_0.05_holm"] = df["p_holm"] < 0.05
    return df


def analisis_mu_s():
    """R2-6: mu_s & UIQM masukan vs referensi pada validasi; UISM keluaran vs referensi."""
    idt = baca("val", "IDENTITY")
    if idt is None:
        return pd.DataFrame(), ""
    baris = []
    for k in ["mu_s", "UCIQE", "UIQM", "UISM", "UICM", "UIConM", "sigma_c", "con_l"]:
        d = (idt[k] - idt["ref_" + k]).to_numpy()
        baris.append({"perbandingan": "masukan vs referensi (validasi)", "metrik": k,
                      "mean_masukan": idt[k].mean(), "mean_referensi": idt["ref_" + k].mean(),
                      "selisih": d.mean(), "persen_masukan_lebih_tinggi": 100 * float((d > 0).mean()),
                      "p_wilcoxon": float(stats.wilcoxon(d).pvalue)})
    for sk in ("AdamW", "Adam", "SGD+momentum"):
        for k in ["UIQM", "UISM", "mu_s", "UCIQE"]:
            x = per_citra_skenario("val", sk, k)
            if x is None:
                continue
            ref = idt.set_index("i")["ref_" + k].loc[x.index]
            d = (x - ref).to_numpy()
            baris.append({"perbandingan": f"keluaran {sk} vs referensi (validasi)", "metrik": k,
                          "mean_masukan": float(x.mean()), "mean_referensi": float(ref.mean()), "selisih": d.mean(),
                          "persen_masukan_lebih_tinggi": 100 * float((d > 0).mean()),
                          "p_wilcoxon": float(stats.wilcoxon(d).pvalue)})
    df = pd.DataFrame(baris)
    df["p_holm"] = holm(df["p_wilcoxon"].to_numpy())
    return df, "kolom 'mean_masukan' = keluaran model untuk baris 'keluaran ... vs referensi'"


def pencarian_lr():
    """K3-B: run LR-<OPT>-<lr>-S42 ditambah run S42 lama (LR asal)."""
    asal = {"ADAMW": 1e-4, "ADAM": 1e-4, "SGDM": 1e-3}
    rows = []
    for opt, lr0 in asal.items():
        kand = [(lr0, f"{opt}-S42")]
        for p in C.list_runs():
            mm = re.match(rf"LR-{opt}-([0-9.e+-]+)-S42$", p)
            if mm:
                kand.append((float(mm.group(1)), p))
        for lr, rid in sorted(kand):
            r = {"optimizer": opt, "lr_decoder": lr, "run": rid}
            riw = None
            for d in C.ckpt_dirs():
                f = os.path.join(d, rid, "riwayat.json")
                if os.path.exists(f):
                    riw = json.load(open(f)); break
            if riw:
                r.update({"best_epoch": riw["best_epoch"], "val_loss_terbaik": riw["best_val"],
                          "lr_akhir_decoder": riw["history"][-1]["lr_decoder"],
                          "scheduler_pernah_turun": any(h["lr_decoder"] < lr * 0.999 for h in riw["history"])})
            for tag in ("val", "euvptest"):
                df = baca(tag, rid)
                if df is not None:
                    for m in ("PSNR", "SSIM7", "LPIPS"):
                        r[f"{tag}_{m}"] = df[m].mean()
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        # LR terpilih per optimizer = loss validasi terendah (bukan dari test set)
        df["terpilih_by_val_loss"] = False
        for opt in df.optimizer.unique():
            g = df[(df.optimizer == opt) & df.val_loss_terbaik.notna()] if "val_loss_terbaik" in df else []
            if len(g):
                df.loc[g.val_loss_terbaik.idxmin(), "terpilih_by_val_loss"] = True
    return df


def main():
    od = C.out_dir("05_statistik")
    md = ["# Ringkasan statistik revisi\n",
          "SD = simpangan baku sampel (ddof=1); IK95% = rata-rata ± t(0,975; n−1)·SD/√n. "
          "Uji per citra: Wilcoxon signed-rank dua sisi + bootstrap 10.000×, koreksi Holm per keluarga.\n"]
    semua_sk, semua_uji = [], []
    for tag in DATASET_FR + DATASET_NR:
        metrik = FR + NR if tag in DATASET_FR else NR
        sk = ringkas_skenario(tag, metrik)
        if len(sk):
            semua_sk.append(sk)
        for kel in PERBANDINGAN:
            u = uji_berpasangan(tag, FR if tag in DATASET_FR else ["UIQM", "UCIQE"], kel)
            if len(u):
                semua_uji.append(u)
    if semua_sk:
        sk = pd.concat(semua_sk); sk.to_csv(os.path.join(od, "per_skenario.csv"), index=False)
        md.append("## Per skenario (mean ± SD sampel, [IK95%])\n")
        for tag in sk.dataset.unique():
            g = sk[sk.dataset == tag]
            md.append(f"### {tag}\n")
            cols = [m for m in (FR if tag in DATASET_FR else ["UIQM", "UCIQE", "mu_s"]) if f"{m}_mean" in g]
            md.append("| skenario | n | " + " | ".join(cols) + " |")
            md.append("|---|---|" + "---|" * len(cols))
            for _, r in g.iterrows():
                sel = []
                for m in cols:
                    if pd.notna(r.get(f"{m}_sd")):
                        sel.append(f"{r[f'{m}_mean']:.4f} ± {r[f'{m}_sd']:.4f} [{r[f'{m}_ci_lo']:.4f}, {r[f'{m}_ci_hi']:.4f}]")
                    elif pd.notna(r.get(f"{m}_mean")):
                        sel.append(f"{r[f'{m}_mean']:.4f}")
                    else:
                        sel.append("–")
                md.append(f"| {r.skenario} | {r.n_seed} | " + " | ".join(sel) + " |")
            md.append("")
    if semua_uji:
        uji = pd.concat(semua_uji); uji.to_csv(os.path.join(od, "uji_berpasangan.csv"), index=False)
        md.append("## Uji berpasangan per citra (Holm)\n")
        md.append("| dataset | A vs B | metrik | selisih A−B [IK95% bootstrap] | % citra A lebih baik | p | p Holm |")
        md.append("|---|---|---|---|---|---|---|")
        for _, r in uji.iterrows():
            md.append(f"| {r.dataset} | {r.A} vs {r.B} | {r.metrik} | {r.selisih_mean_A_min_B:+.5f} "
                      f"[{r.boot_ci95_lo:+.5f}, {r.boot_ci95_hi:+.5f}] | {r.persen_citra_A_lebih_baik:.1f} | "
                      f"{r.p:.3g} | {r.p_holm:.3g} |")
        md.append("")
    mu, ket = analisis_mu_s()
    if len(mu):
        mu.to_csv(os.path.join(od, "analisis_mu_s_uiqm.csv"), index=False)
        md.append("## R2-6: masukan/keluaran vs referensi pada validasi\n")
        md.append(mu.round(5).to_markdown(index=False)); md.append(f"\n{ket}\n")
    lr = pencarian_lr()
    if len(lr):
        lr.to_csv(os.path.join(od, "pencarian_lr.csv"), index=False)
        md.append("## Pencarian LR (seed 42, 40 epoch)\n")
        md.append(lr.round(5).to_markdown(index=False)); md.append("")
    nd = os.path.join(C.out_dir("02_neardup"), "metrik_tanpa_duplikat.csv")
    if os.path.exists(nd):
        md.append("## Validasi tanpa near-duplicate\n")
        md.append(pd.read_csv(nd).round(5).to_markdown(index=False)); md.append("")
    path = os.path.join(C.out_dir(), "05_ringkasan_statistik.md")
    open(path, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print("\nTersimpan:", path)


if __name__ == "__main__":
    main()
