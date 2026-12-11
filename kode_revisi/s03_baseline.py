# -*- coding: utf-8 -*-
"""
03 — Baseline titik acuan (R1-2): metode klasik Color Balance and Fusion (Ancuti et al., 2018)
pada 1.177 pasang validasi dan 1.000 citra Unpaired/trainA. Baseline identitas sudah dihitung di 01.
Parameter yang tidak disebut makalah dicatat di revisi_common.ANCUTI dan disimpan ke JSON.
"""
import os, json
import revisi_common as C
import revisi_eval as E


def main():
    json.dump(C.ANCUTI, open(os.path.join(C.out_dir(), "03_parameter_ancuti.json"), "w"), indent=2)
    E.eval_paired("ANCUTI", E.val_pairs(), "val")
    pa = C.unpaired_paths("trainA", C.CONFIG["n_unpaired_test"], C.CONFIG["split_seed"])
    E.eval_unpaired("ANCUTI", pa, "unpairedA")
    # contoh visual 4 citra validasi pertama (untuk pemeriksaan Anda)
    from PIL import Image
    import numpy as np
    vp = E.val_pairs()[:4]
    tiles = []
    for a, b, _ in vp:
        x = C.to_np(C.load_img01(a)); y = C.to_np(C.load_img01(b))
        z = C.ancuti_fusion(x)
        tiles.append(np.concatenate([x, z, y], 1))
    Image.fromarray((np.concatenate(tiles, 0) * 255).astype("uint8")).save(
        os.path.join(C.out_dir(), "03_contoh_ancuti_input_hasil_referensi.png"))


if __name__ == "__main__":
    main()
