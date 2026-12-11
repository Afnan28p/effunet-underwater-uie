# -*- coding: utf-8 -*-
"""
04 — Test set terpisah dan dataset nyata (R2-1, R2-3).
  * EUVP test_samples (Inp vs GTr), tidak pernah dipakai latih/validasi.
  * UIEB raw-890 vs reference-890: SELURUH 890 pasang (tidak ada citra UIEB yang dipakai melatih).
  * UIEB challenging-60: hanya metrik tanpa referensi.
Protokol sama dengan validasi: masukan & referensi diubah ke 256x256.
Metode: IDENTITY, ANCUTI, dan semua run.
"""
import os
import revisi_common as C
import revisi_eval as E


def pasangan_folder(dir_in, dir_ref, info):
    fin = {os.path.splitext(f)[0]: f for f in os.listdir(dir_in) if f.lower().endswith(C.IMG_EXTS)}
    fref = {os.path.splitext(f)[0]: f for f in os.listdir(dir_ref) if f.lower().endswith(C.IMG_EXTS)}
    keys = sorted(set(fin) & set(fref))
    return [(os.path.join(dir_in, fin[k]), os.path.join(dir_ref, fref[k]), info) for k in keys]


def main(runs=None):
    runs = runs or C.list_runs()
    metode = ["IDENTITY", "ANCUTI"] + runs
    ts = C.find_dir_by_exact_name(C.P["DATA_ROOT"], "test_samples")
    if ts and os.path.isdir(os.path.join(ts[0], "Inp")):
        pairs = pasangan_folder(os.path.join(ts[0], "Inp"), os.path.join(ts[0], "GTr"), "euvp_test")
        print("EUVP test_samples:", len(pairs), "pasang")
        for m in metode:
            E.eval_paired(m, pairs, "euvptest")
    else:
        print("EUVP test_samples tidak ditemukan -> dilewati.")

    if C.P["UIEB_RAW"] and C.P["UIEB_REF"] and os.path.isdir(C.P["UIEB_RAW"]):
        pairs = pasangan_folder(C.P["UIEB_RAW"], C.P["UIEB_REF"], "uieb890")
        print("UIEB:", len(pairs), "pasang")
        for m in metode:
            E.eval_paired(m, pairs, "uieb890")
    else:
        print("UIEB raw/reference belum diatur -> dilewati.")

    if C.P["UIEB_CHAL"] and os.path.isdir(C.P["UIEB_CHAL"]):
        paths = sorted(os.path.join(C.P["UIEB_CHAL"], f) for f in os.listdir(C.P["UIEB_CHAL"])
                       if f.lower().endswith(C.IMG_EXTS))
        print("UIEB challenging:", len(paths), "citra")
        for m in metode:
            E.eval_unpaired(m, paths, "uiebchal60")
    else:
        print("UIEB challenging-60 belum diatur -> dilewati.")


if __name__ == "__main__":
    main()
