# -*- coding: utf-8 -*-
"""
02 — Cek near-duplicate antara data LATIH dan VALIDASI (R2-2).
Langkah:
  1. pHash 64-bit (imagehash) setiap citra REFERENSI (trainB) dan MASUKAN (trainA), 256x256.
  2. Untuk tiap citra validasi, cari tetangga terdekat di data latih (jarak Hamming minimum, pakai min
     dari pHash referensi dan pHash masukan).
  3. Kandidat (Hamming <= HAMMING_MAX) diverifikasi dengan SSIM grayscale 256x256 antara referensi.
  4. Duplikat = SSIM >= SSIM_DUP. Dilaporkan juga jumlah pada beberapa ambang.
  5. Metrik validasi dihitung ulang TANPA citra duplikat (memakai CSV per citra dari skrip 01).
Keluaran: hasil_revisi/02_neardup/*.csv, contoh_pasangan.png (hanya untuk Anda, bukan untuk naskah)
"""
import os
import numpy as np, pandas as pd
import revisi_common as C
import revisi_eval as E

HAMMING_MAX = 12
SSIM_DUP = 0.90
AMBANG_LAPOR = [0.80, 0.85, 0.90, 0.95]


def _phash(path):
    import imagehash
    from PIL import Image
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB").resize((256, 256)))


def _gray256(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((256, 256)), dtype=np.float64) / 255.0


def main():
    from skimage.metrics import structural_similarity as sk_ssim
    od = C.out_dir("02_neardup")
    trp, vap = E.train_pairs(), E.val_pairs()
    print(f"Latih {len(trp)} | validasi {len(vap)}")
    hb = lambda lst: np.array([_phash(b).hash.flatten() for _, b, _ in lst], dtype=bool)
    ha = lambda lst: np.array([_phash(a).hash.flatten() for a, _, _ in lst], dtype=bool)
    trB, vaB, trA, vaA = hb(trp), hb(vap), ha(trp), ha(vap)
    rows = []
    for i in range(len(vap)):
        dB = (trB != vaB[i]).sum(1)
        dA = (trA != vaA[i]).sum(1)
        d = np.minimum(dA, dB)
        j = int(np.argmin(d))
        r = {"val_i": i, "val_file": os.path.basename(vap[i][1]), "val_subset": vap[i][2],
             "train_file": os.path.basename(trp[j][1]), "train_subset": trp[j][2],
             "hamming": int(d[j]), "ssim_ref": np.nan}
        if d[j] <= HAMMING_MAX:
            # verifikasi semua kandidat dengan jarak <= HAMMING_MAX, ambil SSIM tertinggi
            best = -1.0; bj = j
            g = _gray256(vap[i][1])
            for jj in np.where(d <= HAMMING_MAX)[0][:50]:
                s = sk_ssim(g, _gray256(trp[jj][1]), data_range=1.0)
                if s > best:
                    best, bj = s, int(jj)
            r.update({"ssim_ref": best, "train_file": os.path.basename(trp[bj][1]),
                      "train_subset": trp[bj][2]})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "tetangga_terdekat.csv"), index=False)

    rek = [{"ambang_SSIM": t, "jumlah_duplikat": int((df.ssim_ref >= t).sum()),
            "persen_validasi": 100 * float((df.ssim_ref >= t).mean())} for t in AMBANG_LAPOR]
    rek.append({"ambang_SSIM": "Hamming<=%d (kandidat)" % HAMMING_MAX,
                "jumlah_duplikat": int((df.hamming <= HAMMING_MAX).sum()),
                "persen_validasi": 100 * float((df.hamming <= HAMMING_MAX).mean())})
    rek = pd.DataFrame(rek)
    rek.to_csv(os.path.join(od, "rekap_duplikat.csv"), index=False)
    print(rek.to_string(index=False))
    print("Per subset (SSIM >= %.2f):" % SSIM_DUP)
    print(df[df.ssim_ref >= SSIM_DUP].groupby("val_subset").size())

    dup = set(df.index[df.ssim_ref >= SSIM_DUP])
    pd.Series(sorted(dup), name="val_i").to_csv(os.path.join(od, "daftar_val_duplikat.csv"), index=False)

    # contoh 6 pasangan duplikat (val | latih), hanya untuk pemeriksaan
    try:
        from PIL import Image
        ex = df[df.ssim_ref >= SSIM_DUP].sort_values("ssim_ref", ascending=False).head(6)
        if len(ex):
            name2path = {os.path.basename(b): b for _, b, _ in trp}
            tiles = []
            for _, r in ex.iterrows():
                a = Image.open(vap[r.val_i][1]).convert("RGB").resize((160, 160))
                b = Image.open(name2path[r.train_file]).convert("RGB").resize((160, 160))
                row = Image.new("RGB", (330, 160), "white"); row.paste(a, (0, 0)); row.paste(b, (170, 0))
                tiles.append(row)
            sheet = Image.new("RGB", (330, 170 * len(tiles)), "white")
            for k, t in enumerate(tiles):
                sheet.paste(t, (0, 170 * k))
            sheet.save(os.path.join(od, "contoh_pasangan_val_vs_latih.png"))
    except Exception as e:
        print("Contoh gambar dilewati:", e)

    # metrik tanpa duplikat (pakai CSV skrip 01)
    out = []
    for f in sorted(os.listdir(C.out_dir("per_citra"))):
        if not f.startswith("val__"):
            continue
        m = pd.read_csv(os.path.join(C.out_dir("per_citra"), f))
        bersih = m[~m.i.isin(dup)]
        out.append({"metode": f[5:-4], "n_semua": len(m), "n_bersih": len(bersih),
                    **{f"{k}_semua": m[k].mean() for k in ("PSNR", "SSIM7", "MSE")},
                    **{f"{k}_bersih": bersih[k].mean() for k in ("PSNR", "SSIM7", "MSE")}})
    if out:
        o = pd.DataFrame(out)
        o.to_csv(os.path.join(od, "metrik_tanpa_duplikat.csv"), index=False)
        print(o.round(4).to_string(index=False))
    else:
        print("CSV per citra belum ada -> jalankan s01 dulu, lalu ulangi s02.")


if __name__ == "__main__":
    main()
