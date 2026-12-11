# -*- coding: utf-8 -*-
"""
revisi_eval.py — evaluasi per citra yang dipakai skrip 01, 03, 04, 07.

method:
  "IDENTITY"  -> keluaran = citra masukan (baseline identitas: input vs referensi)
  "ANCUTI"    -> Color Balance and Fusion (Ancuti et al., 2018)
  <RUN_ID>    -> model terlatih, mis. "ADAM-S43" atau "ABL-RAND-ADAM-S42"
Hasil: CSV per citra di hasil_revisi/per_citra/<tag>__<method>.csv  (UTF-8, pemisah koma)
"""
import os, time
import numpy as np
import revisi_common as C


def _csv_path(tag, method):
    return os.path.join(C.out_dir("per_citra"), f"{tag}__{method}.csv")


def _make_output(method, model, x):
    """x: (B,3,H,W) [0,1] tensor CPU -> tensor keluaran (B,3,H,W) [0,1]."""
    import torch
    if method == "IDENTITY":
        return x.clone()
    if method == "ANCUTI":
        outs = [torch.from_numpy(C.ancuti_fusion(C.to_np(xi))).permute(2, 0, 1) for xi in x]
        return torch.stack(outs)
    return C.predict(model, x).cpu()


def _get_model(method):
    if method in ("IDENTITY", "ANCUTI"):
        return None
    return C.load_trained(method)


def eval_paired(method, pairs, tag, size=256, batch=16, force=False, keep_pred=None):
    """pairs: list (path_in, path_ref, info). Menulis CSV per citra; mengembalikan path CSV."""
    import torch
    from torch.utils.data import DataLoader
    path = _csv_path(tag, method)
    if os.path.exists(path) and not force:
        print(f"[{tag}/{method}] sudah ada, dilewati.")
        return path
    model = _get_model(method)
    dev = C.device()
    ds = C.PairedDS(pairs, size)
    dl = DataLoader(ds, batch_size=batch if size else 1, shuffle=False, num_workers=2)
    rows, t0 = [], time.time()
    for x, y, idx in dl:
        out = _make_output(method, model, x)
        lp = C.calc_lpips_batch(out.to(dev), y.to(dev))
        for k in range(out.shape[0]):
            i = int(idx[k]); p, t = C.to_np(out[k]), C.to_np(y[k])
            r = {"i": i, "file": os.path.basename(pairs[i][0]),
                 "info": pairs[i][2] if len(pairs[i]) > 2 else ""}
            r.update(C.fr_scores(p, t)); r["LPIPS"] = lp[k]
            r.update(C.nr_scores(p))
            if method == "IDENTITY":                       # skor tanpa referensi milik citra referensi
                for kk, vv in C.nr_scores(t).items():
                    r["ref_" + kk] = vv
            rows.append(r)
            if keep_pred is not None:
                keep_pred[i] = out[k].numpy()
    C.write_csv(rows, path)
    print(f"[{tag}/{method}] {len(rows)} citra, {(time.time() - t0) / 60:.1f} menit")
    del model
    _free()
    return path


def eval_unpaired(method, paths, tag, size=256, batch=16, force=False):
    import torch
    from torch.utils.data import DataLoader
    path = _csv_path(tag, method)
    if os.path.exists(path) and not force:
        print(f"[{tag}/{method}] sudah ada, dilewati.")
        return path
    model = _get_model(method)
    dl = DataLoader(C.SingleDS(paths, size), batch_size=batch if size else 1, shuffle=False, num_workers=2)
    rows, t0 = [], time.time()
    for x, idx in dl:
        out = _make_output(method, model, x)
        for k in range(out.shape[0]):
            i = int(idx[k])
            r = {"i": i, "file": os.path.basename(paths[i])}
            r.update(C.nr_scores(C.to_np(out[k])))
            rows.append(r)
    C.write_csv(rows, path)
    print(f"[{tag}/{method}] {len(rows)} citra, {(time.time() - t0) / 60:.1f} menit")
    del model
    _free()
    return path


def _free():
    import torch, gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def val_pairs():
    s = C.paired_samples()
    _, va = C.split_indices(len(s))
    return [s[i] for i in va]


def train_pairs():
    s = C.paired_samples()
    tr, _ = C.split_indices(len(s))
    return [s[i] for i in tr]
