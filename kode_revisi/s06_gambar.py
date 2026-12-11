# -*- coding: utf-8 -*-
"""
06 — Gambar dari keluaran eksperimen (tanpa mengubah piksel citra):
  Fig. 3 : kurva combined loss & SSIM (latih/validasi), rata-rata ± SD (ddof=1) tiga seed per optimizer,
           dibaca dari checkpoints_9run/<RUN>/riwayat.json  (R2-minor).
  Fig. 4 : contoh visual — 3 citra validasi pertama (sama dengan Fig. 4 lama) + 2 failure cases
           = dua citra dengan SSIM (7x7) rata-rata tiga seed Adam terendah (R1-minor).
           Baris: masukan | AdamW-S42 | Adam-S42 | SGDM-S42 | referensi. Hanya ditata, piksel tidak diubah.
Keluaran: hasil_revisi/06_gambar/Fig3_kurva_mean_sd.(png|pdf), Fig4_visual_failure.png, pilihan_fig4.csv
"""
import os, json
import numpy as np, pandas as pd
import revisi_common as C
import revisi_eval as E

OPT = {"AdamW": "ADAMW", "Adam": "ADAM", "SGD + momentum": "SGDM"}
WARNA = {"AdamW": "#1f77b4", "Adam": "#d62728", "SGD + momentum": "#2ca02c"}


def fig3(od):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(16 / 2.54, 6.2 / 2.54))
    ringkas = []
    for nama, kode in OPT.items():
        H = []
        for s in (42, 43, 44):
            f = os.path.join(C.P["PROJECT_DIR"], "checkpoints_9run", f"{kode}-S{s}", "riwayat.json")
            H.append(json.load(open(f))["history"])
        n_ep = min(len(h) for h in H)
        ep = np.arange(1, n_ep + 1)
        for j, (kunci, judul) in enumerate([("loss", "(a) Combined loss"), ("ssim", "(b) SSIM (loss function)")]):
            for bag, gaya in (("val", "-"), ("train", "--")):
                v = np.array([[h[e][f"{bag}_{kunci}"] for e in range(n_ep)] for h in H])
                mu, sd = v.mean(0), v.std(0, ddof=1)
                ax[j].plot(ep, mu, gaya, color=WARNA[nama], lw=1.1,
                           label=f"{nama} ({'validation' if bag == 'val' else 'training'})")
                if bag == "val":
                    ax[j].fill_between(ep, mu - sd, mu + sd, color=WARNA[nama], alpha=0.2, lw=0)
                    ringkas.append({"optimizer": nama, "metrik": kunci, "epoch1_mean": mu[0],
                                    "epoch40_mean": mu[-1], "epoch40_sd": sd[-1]})
            ax[j].set_title(judul, fontsize=9); ax[j].set_xlabel("Epoch"); ax[j].grid(alpha=.3, lw=.4)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(od, f"Fig3_kurva_mean_sd.{ext}"), dpi=600)
    pd.DataFrame(ringkas).to_csv(os.path.join(od, "Fig3_ringkasan.csv"), index=False)
    print("Fig. 3 tersimpan.")


def fig4(od):
    from PIL import Image, ImageDraw, ImageFont
    import torch
    vp = E.val_pairs()
    s = []
    for sd in (42, 43, 44):
        df = E_csv("val", f"ADAM-S{sd}")
        s.append(df.set_index("i")["SSIM7"])
    ssim_adam = pd.concat(s, axis=1).mean(1)
    gagal = list(ssim_adam.sort_values().index[:2])
    pilih = [0, 1, 2] + [int(g) for g in gagal]
    pd.DataFrame({"kolom": range(1, 6), "val_i": pilih, "file": [os.path.basename(vp[i][0]) for i in pilih],
                  "jenis": ["tipikal"] * 3 + ["failure (SSIM Adam terendah)"] * 2,
                  "SSIM7_rata2_Adam": [float(ssim_adam[i]) for i in pilih]}).to_csv(
        os.path.join(od, "pilihan_fig4.csv"), index=False)
    x = torch.stack([C.load_img01(vp[i][0]) for i in pilih])
    y = torch.stack([C.load_img01(vp[i][1]) for i in pilih])
    baris = [("(a)", x)]
    for lab, rid in (("(b)", "ADAMW-S42"), ("(c)", "ADAM-S42"), ("(d)", "SGDM-S42")):
        m = C.load_trained(rid)
        baris.append((lab, C.predict(m, x).cpu()))
        del m
    baris.append(("(e)", y))
    T, G, L, H = 256, 8, 60, 40          # ukuran tile, celah, kolom label, tinggi judul kolom
    W = L + 5 * T + 4 * G + 3 * G + G    # celah ekstra pemisah tipikal | failure, + margin kanan
    Ht = H + 5 * T + 4 * G
    canvas = Image.new("RGB", (W, Ht), "white")
    dr = ImageDraw.Draw(canvas)
    try:
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 26)
    except OSError:
        fnt = ImageFont.load_default()
    xs = [L + c * (T + G) + (3 * G if c >= 3 else 0) for c in range(5)]
    dr.text((xs[0] + (3 * T + 2 * G) // 2, 8), "Typical", fill="black", font=fnt, anchor="ma")
    dr.text((xs[3] + (2 * T + G) // 2, 8), "Failure cases", fill="black", font=fnt, anchor="ma")
    for r, (lab, imgs) in enumerate(baris):
        yy = H + r * (T + G)
        dr.text((L // 2, yy + T // 2), lab, fill="black", font=fnt, anchor="mm")
        for c in range(5):
            tile = (C.to_np(imgs[c]) * 255).round().astype("uint8")
            canvas.paste(Image.fromarray(tile), (xs[c], yy))
    canvas.save(os.path.join(od, "Fig4_visual_failure.png"), dpi=(600, 600))
    print("Fig. 4 tersimpan. Citra failure:", [os.path.basename(vp[i][0]) for i in gagal])


def E_csv(tag, metode):
    return pd.read_csv(os.path.join(C.out_dir("per_citra"), f"{tag}__{metode}.csv"))


def main():
    od = C.out_dir("06_gambar")
    fig3(od)
    fig4(od)


if __name__ == "__main__":
    main()
