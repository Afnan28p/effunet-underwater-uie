# -*- coding: utf-8 -*-
"""
07 — Inferensi pada resolusi lebih tinggi (R2-minor).
Model dilatih pada 256x256 dan bersifat fully convolutional. Skrip ini menjalankan ADAM-S42 pada
resolusi asli (dibulatkan ke kelipatan 32 terdekat ke bawah, maks. MAKS_SISI) untuk N citra UIEB
(raw vs reference, ukuran beragam) dan, sebagai pembanding, pada 256x256 yang di-upsample kembali.
Bila UIEB belum diatur, dipakai citra EUVP test_samples.
Keluaran: hasil_revisi/07_resolusi/resolusi_tinggi.csv + contoh_resolusi.png
"""
import os
import numpy as np, pandas as pd
import revisi_common as C

RUN = "ADAM-S42"; N = 30; MAKS_SISI = 1024


def main():
    import torch, torch.nn.functional as F
    from PIL import Image
    od = C.out_dir("07_resolusi")
    if C.P["UIEB_RAW"] and os.path.isdir(C.P["UIEB_RAW"]):
        din, dref, nama = C.P["UIEB_RAW"], C.P["UIEB_REF"], "UIEB"
    else:
        ts = C.find_dir_by_exact_name(C.P["DATA_ROOT"], "test_samples")[0]
        din, dref, nama = os.path.join(ts, "Inp"), os.path.join(ts, "GTr"), "EUVP test_samples"
    files = sorted(set(os.listdir(din)) & set(os.listdir(dref)))[:N]
    m = C.load_trained(RUN)
    rows, contoh = [], None
    for f in files:
        x = C.load_img01(os.path.join(din, f), size=None)
        y = C.load_img01(os.path.join(dref, f), size=None)
        h, w = x.shape[-2:]
        sk = min(1.0, MAKS_SISI / max(h, w))
        H, Wd = max(32, int(h * sk) // 32 * 32), max(32, int(w * sk) // 32 * 32)
        xh = F.interpolate(x[None], size=(H, Wd), mode="bilinear", align_corners=False, antialias=True)
        yh = F.interpolate(y[None], size=(H, Wd), mode="bilinear", align_corners=False, antialias=True)[0]
        out_hi = C.predict(m, xh).cpu()[0]
        x256 = F.interpolate(x[None], size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
        out_lo = F.interpolate(C.predict(m, x256).cpu(), size=(H, Wd), mode="bilinear", align_corners=False)[0]
        r = {"dataset": nama, "file": f, "asli_HxW": f"{h}x{w}", "dipakai_HxW": f"{H}x{Wd}"}
        for lab, o in (("resolusi_tinggi", out_hi), ("via_256_upsample", out_lo), ("identitas", xh[0])):
            p, t = C.to_np(o), C.to_np(yh)
            for k, v in C.fr_scores(p, t).items():
                r[f"{lab}_{k}"] = v
        rows.append(r)
        if contoh is None:
            contoh = np.concatenate([C.to_np(xh[0]), C.to_np(out_hi), C.to_np(out_lo), C.to_np(yh)], 1)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(od, "resolusi_tinggi.csv"), index=False)
    print(df[[c for c in df.columns if c.endswith(("PSNR", "SSIM7"))]].mean().round(4))
    if contoh is not None:
        Image.fromarray((contoh * 255).astype("uint8")).save(os.path.join(od, "contoh_resolusi_in_hi_via256_ref.png"))


if __name__ == "__main__":
    main()
