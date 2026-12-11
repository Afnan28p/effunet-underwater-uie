# -*- coding: utf-8 -*-
"""
00 — Cek lingkungan, normalisasi encoder, resolusi asli EUVP, jumlah test set.
Menjawab: R2-minor (resolusi EUVP, normalisasi mean/std 0,5), R2-1/R2-3 (jumlah pasangan test set).
Keluaran: hasil_revisi/00_cek_lingkungan.json
"""
import os, json, collections
import revisi_common as C


def ukuran_folder(folder, maks=None):
    from PIL import Image
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(C.IMG_EXTS))
    if maks:
        files = files[:maks]
    cnt = collections.Counter()
    for f in files:
        with Image.open(os.path.join(folder, f)) as im:
            cnt[f"{im.size[0]}x{im.size[1]}"] += 1
    return {"jumlah_file": len(files), "ukuran (W x H): jumlah": dict(cnt.most_common(10))}


def main():
    import timm
    out = {"lingkungan": C.lingkungan()}

    # --- normalisasi encoder (R2 minor) ---
    m_plain = timm.create_model(C.CONFIG["encoder_name"], pretrained=False)
    m_feat = timm.create_model(C.CONFIG["encoder_name"], pretrained=False, features_only=True)
    out["pretrained_cfg_model_biasa"] = {k: m_plain.pretrained_cfg.get(k) for k in
                                         ("hf_hub_id", "mean", "std", "input_size", "interpolation", "crop_pct")}
    out["pretrained_cfg_features_only"] = {k: (getattr(m_feat, "pretrained_cfg", {}) or {}).get(k)
                                           for k in ("mean", "std")}
    enc = C.build_model(pretrained=False, dev="cpu").encoder
    out["mean_std_yang_dipakai_kode"] = {"mean": enc.mean.view(-1).tolist(), "std": enc.std.view(-1).tolist()}
    out["normalisasi_cocok"] = (tuple(round(v, 6) for v in out["mean_std_yang_dipakai_kode"]["mean"])
                                == tuple(out["pretrained_cfg_model_biasa"]["mean"])
                                and tuple(round(v, 6) for v in out["mean_std_yang_dipakai_kode"]["std"])
                                == tuple(out["pretrained_cfg_model_biasa"]["std"]))
    out["fitur_channels"] = m_feat.feature_info.channels()

    # --- resolusi asli EUVP (R2 minor) ---
    root_p = C.find_dir_by_exact_name(C.P["DATA_ROOT"], "Paired")[0]
    res = {}
    for sub in C.CONFIG["paired_subsets"]:
        for ab in ("trainA", "trainB"):
            res[f"Paired/{sub}/{ab}"] = ukuran_folder(os.path.join(root_p, sub, ab))
    root_u = C.find_dir_by_exact_name(C.P["DATA_ROOT"], "Unpaired")[0]
    for ab in ("trainA", "trainB"):
        res[f"Unpaired/{ab}"] = ukuran_folder(os.path.join(root_u, ab))
    out["resolusi_asli_EUVP"] = res

    # --- split (harus 4708 / 1177) ---
    samples = C.paired_samples()
    tr, va = C.split_indices(len(samples))
    out["split"] = {"total_pasangan": len(samples), "latih": len(tr), "validasi": len(va),
                    "5_indeks_validasi_pertama": va[:5],
                    "5_file_validasi_pertama": [os.path.basename(samples[i][0]) for i in va[:5]]}

    # --- EUVP test_samples (R2-1) ---
    ts = C.find_dir_by_exact_name(C.P["DATA_ROOT"], "test_samples")
    if ts:
        d = ts[0]
        sub = {s: ukuran_folder(os.path.join(d, s)) for s in sorted(os.listdir(d))
               if os.path.isdir(os.path.join(d, s))}
        inp = os.path.join(d, "Inp"); gtr = os.path.join(d, "GTr")
        n_pair = None
        if os.path.isdir(inp) and os.path.isdir(gtr):
            n_pair = len(set(os.listdir(inp)) & set(os.listdir(gtr)))
        out["EUVP_test_samples"] = {"folder": d, "subfolder": sub, "jumlah_pasangan_nama_sama": n_pair}
    else:
        out["EUVP_test_samples"] = "TIDAK DITEMUKAN di ZIP dataset"

    # --- UIEB (R2-3) ---
    for k in ("UIEB_RAW", "UIEB_REF", "UIEB_CHAL"):
        p = C.P[k]
        out[k] = ukuran_folder(p) if p and os.path.isdir(p) else "belum diatur / tidak ditemukan"
    if C.P["UIEB_RAW"] and C.P["UIEB_REF"] and os.path.isdir(C.P["UIEB_RAW"]) and os.path.isdir(C.P["UIEB_REF"]):
        out["UIEB_pasangan_nama_sama"] = len(set(os.listdir(C.P["UIEB_RAW"])) & set(os.listdir(C.P["UIEB_REF"])))

    path = os.path.join(C.out_dir(), "00_cek_lingkungan.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nTersimpan:", path)


if __name__ == "__main__":
    main()
