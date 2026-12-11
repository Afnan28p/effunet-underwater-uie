# -*- coding: utf-8 -*-
"""
01 — Evaluasi ulang per citra memakai checkpoint terbaik yang SUDAH ADA (tanpa melatih ulang).
  * 1.177 pasang validasi: MSE, PSNR, SSIM (7x7 & 11x11 Gaussian), LPIPS, dE2000, UIQM/UCIQE (+komponen)
    untuk IDENTITY (input vs referensi) dan setiap run yang ditemukan (9 run lama + run revisi bila ada).
  * 1.000 citra Unpaired/trainA: UIQM/UCIQE per citra (sebelum = IDENTITY, sesudah = tiap run)
  * 1.000 citra Unpaired/trainB: skor acuan per citra
  * Cek reproduksi: rata-rata MSE/PSNR/SSIM7 dibandingkan dengan hasil_9run/<RUN>.json
Menjawab: R2-4 (data per citra untuk uji berpasangan), R2-6 (LPIPS, dE2000, mu_s input vs referensi),
          R1-2 (baseline identitas), R2-minor (SSIM 11x11).
"""
import os, json
import numpy as np, pandas as pd
import revisi_common as C
import revisi_eval as E


def main(runs=None):
    runs = runs or C.list_runs()
    print("Run yang dievaluasi:", runs)
    vp = E.val_pairs()
    print(f"Validasi: {len(vp)} pasang")
    E.eval_paired("IDENTITY", vp, "val")
    for r in runs:
        E.eval_paired(r, vp, "val")

    pa = C.unpaired_paths("trainA", C.CONFIG["n_unpaired_test"], C.CONFIG["split_seed"])
    pb = C.unpaired_paths("trainB", C.CONFIG["n_unpaired_target"], C.CONFIG["split_seed"])
    E.eval_unpaired("IDENTITY", pa, "unpairedA")
    E.eval_unpaired("IDENTITY", pb, "unpairedB")
    for r in runs:
        E.eval_unpaired(r, pa, "unpairedA")

    # ---- cek reproduksi terhadap hasil_9run/*.json ----
    rows = []
    for r in runs:
        js = os.path.join(C.P["PROJECT_DIR"], "hasil_9run", f"{r}.json")
        df = pd.read_csv(os.path.join(C.out_dir("per_citra"), f"val__{r}.csv"))
        d = {"Run": r, "MSE_baru": df.MSE.mean(), "PSNR_baru": df.PSNR.mean(), "SSIM7_baru": df.SSIM7.mean()}
        if os.path.exists(js):
            j = json.load(open(js))
            d.update({"MSE_lama": j["MSE"], "PSNR_lama": j["PSNR (dB)"], "SSIM7_lama": j["SSIM"]})
            d["selisih_SSIM"] = d["SSIM7_baru"] - d["SSIM7_lama"]
        rows.append(d)
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(C.out_dir(), "01_cek_reproduksi.csv"), index=False)
    print("\nCek reproduksi (selisih seharusnya ~0, paling jauh orde 1e-4 karena AMP):")
    print(rep.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
