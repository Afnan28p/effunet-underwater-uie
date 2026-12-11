# -*- coding: utf-8 -*-
"""
10 — Pelatihan tambahan untuk revisi (Tingkat 2). Protokol IDENTIK dengan 9 run lama
(split seed 42, 256x256, flip horizontal, batch 128, 40 epoch, alpha 0,7, weight decay 1e-4,
ReduceLROnPlateau 0,5/5, AMP, bobot terbaik = loss validasi terendah, resume otomatis).
Yang berbeda hanya yang disebut pada daftar RUN_REVISI di bawah.

  Ablasi pretraining (R1-1), optimizer Adam LR 1e-4 (konfigurasi terbaik):
    ABL-RAND-ADAM-S{42,43,44} : encoder TANPA bobot ImageNet (acak); LR encoder = LR decoder (rasio 1,0),
                                karena tidak ada fitur pretrained yang perlu dijaga.
    ABL-FROZ-ADAM-S{42,43,44} : encoder ImageNet DIBEKUKAN (requires_grad=False, BatchNorm encoder mode eval);
                                hanya decoder yang dilatih.
    (opsional) ABL-FT1-ADAM-S{42,43,44}: encoder ImageNet di-fine-tune dengan rasio LR 1,0 (bukan 0,1),
                                untuk menguji faktor 0,1. Jalankan hanya bila GPU cukup.
  Pencarian LR kecil (R1-4, R2-5), seed 42, epoch tetap 40; LR asal sudah ada (run S42 lama):
    LR-ADAMW-3e-05-S42, LR-ADAMW-0.0003-S42, LR-ADAM-3e-05-S42, LR-ADAM-0.0003-S42,
    LR-SGDM-0.003-S42,  LR-SGDM-0.01-S42
Checkpoint: <PROJECT_DIR>/checkpoints_revisi/<RUN>_best.pth dan <RUN>/last.pth, <RUN>/riwayat.json
"""
import os, json, time, random
import numpy as np
import revisi_common as C

RUN_REVISI = {}
for s in (42, 43, 44):
    RUN_REVISI[f"ABL-RAND-ADAM-S{s}"] = dict(opt="Adam", lr=1e-4, seed=s, pretrained=False, freeze=False, enc_ratio=1.0)
    RUN_REVISI[f"ABL-FROZ-ADAM-S{s}"] = dict(opt="Adam", lr=1e-4, seed=s, pretrained=True, freeze=True, enc_ratio=0.0)
    RUN_REVISI[f"ABL-FT1-ADAM-S{s}"] = dict(opt="Adam", lr=1e-4, seed=s, pretrained=True, freeze=False, enc_ratio=1.0)
for opt, kode, lrs in (("AdamW", "ADAMW", (3e-5, 3e-4)), ("Adam", "ADAM", (3e-5, 3e-4)),
                       ("SGD+Momentum", "SGDM", (3e-3, 1e-2))):
    for lr in lrs:
        RUN_REVISI[f"LR-{kode}-{lr:g}-S42"] = dict(opt=opt, lr=lr, seed=42, pretrained=True, freeze=False, enc_ratio=0.1)

URUTAN_DISARANKAN = ([f"ABL-RAND-ADAM-S{s}" for s in (42, 43, 44)] + [f"ABL-FROZ-ADAM-S{s}" for s in (42, 43, 44)]
                     + [k for k in RUN_REVISI if k.startswith("LR-")])
OPSIONAL = [f"ABL-FT1-ADAM-S{s}" for s in (42, 43, 44)]


# ------------------------------------------------------------------------------------------------
def _loaders(seed):
    """DataLoader identik dengan notebook (EUVPPairedDataset + Subset + generator per epoch)."""
    import torch
    from torch.utils.data import Dataset, DataLoader, Subset
    from PIL import Image
    import torchvision.transforms as T
    size = C.CONFIG["img_size"]

    class EUVPPairedDataset(Dataset):
        def __init__(self, samples, augment):
            self.samples, self.augment = samples, augment
            self.tf = T.Compose([T.Resize((size, size)), T.ToTensor()])

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            a, b = self.samples[i][:2]
            x = Image.open(a).convert("RGB"); y = Image.open(b).convert("RGB")
            if self.augment and random.random() < 0.5:
                x = x.transpose(Image.FLIP_LEFT_RIGHT); y = y.transpose(Image.FLIP_LEFT_RIGHT)
            return self.tf(x), self.tf(y)

    samples = C.paired_samples()
    tr, va = C.split_indices(len(samples))
    nw = min(8, os.cpu_count() or 2)
    pin = C.device() == "cuda"
    gen = torch.Generator()
    tl = DataLoader(Subset(EUVPPairedDataset(samples, True), tr), batch_size=C.CONFIG["batch_size"], shuffle=True,
                    drop_last=True, num_workers=nw, pin_memory=pin, persistent_workers=False, generator=gen)
    vl = DataLoader(Subset(EUVPPairedDataset(samples, False), va), batch_size=C.CONFIG["batch_size"],
                    shuffle=False, num_workers=nw, pin_memory=pin, persistent_workers=nw > 0)
    return tl, vl, gen


def _optimizer(model, cfg):
    import torch
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    enc_ids = {id(p) for p in model.encoder.parameters()}
    dec = [p for p in model.parameters() if id(p) not in enc_ids]
    groups = []
    if enc and cfg["enc_ratio"] > 0:
        groups.append({"params": enc, "lr": cfg["lr"] * cfg["enc_ratio"]})
    groups.append({"params": dec, "lr": cfg["lr"]})
    wd = C.CONFIG["weight_decay"]
    if cfg["opt"] == "AdamW":
        return torch.optim.AdamW(groups, weight_decay=wd)
    if cfg["opt"] == "Adam":
        return torch.optim.Adam(groups, weight_decay=wd)
    if cfg["opt"] == "SGD+Momentum":
        return torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=wd)
    raise ValueError(cfg["opt"])


def _rng_state():
    import torch
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st):
    import torch
    torch.set_rng_state(st["torch"].cpu()); np.random.set_state(st["numpy"]); random.setstate(st["python"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def latih(run_id, max_epoch=None, tqdm_bar=True):
    import torch, torch.nn.functional as F
    from pytorch_msssim import ssim as ssim_torch
    cfg = RUN_REVISI[run_id]
    max_epoch = max_epoch or C.CONFIG["epochs"]
    dev = C.device(); amp = C.CONFIG["use_amp"] and dev == "cuda"
    ck_dir = C.ckpt_dirs()[1]
    run_dir = os.path.join(ck_dir, run_id); os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pth"); best_path = os.path.join(ck_dir, f"{run_id}_best.pth")
    alpha = C.CONFIG["loss_alpha"]

    def crit(pred, target):
        pred, target = pred.float(), target.float()
        s = ssim_torch(pred, target, data_range=1.0, size_average=True)
        return alpha * F.l1_loss(pred, target) + (1 - alpha) * (1 - s), s.detach()

    tl, vl, gen = _loaders(cfg["seed"])
    C.set_seed(cfg["seed"])
    model = C.build_model(pretrained=cfg["pretrained"], dev=dev)
    if cfg["freeze"]:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    opt = _optimizer(model, cfg)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=C.CONFIG["scheduler_factor"],
                                                     patience=C.CONFIG["scheduler_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    state = {"epoch": 0, "best_val": float("inf"), "best_epoch": 0, "train_time": 0.0, "history": [],
             "n_chunks": 1, "seed": cfg["seed"], "optimizer": cfg["opt"], "config_revisi": cfg,
             "param_total": sum(p.numel() for p in model.parameters()), "param_encoder": n_enc,
             "param_dilatih": n_trainable, "lingkungan": C.lingkungan()}
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sch.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]; _set_rng_state(ck["rng"])
        print(f"[{run_id}] melanjutkan dari epoch {state['epoch']}")
    if state["epoch"] >= max_epoch:
        print(f"[{run_id}] sudah selesai."); return state
    print(f"[{run_id}] {cfg} | parameter dilatih {n_trainable:,}")
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    for epoch in range(state["epoch"] + 1, max_epoch + 1):
        t0 = time.time()
        while True:
            try:
                gen.manual_seed(cfg["seed"] * 1000 + epoch)
                model.train()
                if cfg["freeze"]:
                    model.encoder.eval()             # statistik BatchNorm ImageNet tetap
                tot = tots = n = 0.0
                for x, y in (tqdm(tl, desc="train", leave=False) if tqdm_bar else tl):
                    x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    for xc, yc in zip(x.chunk(state["n_chunks"]), y.chunk(state["n_chunks"])):
                        with torch.autocast(device_type="cuda", enabled=amp):
                            pred = model(xc)
                        loss, s = crit(pred, yc)
                        scaler.scale(loss * xc.size(0) / x.size(0)).backward()
                        tot += loss.item() * xc.size(0); tots += s.item() * xc.size(0); n += xc.size(0)
                    scaler.step(opt); scaler.update()
                tr_loss, tr_ssim = tot / n, tots / n
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                state["n_chunks"] *= 2
                print(f"  memori GPU kurang -> batch dipecah {state['n_chunks']} (efektif tetap 128)")
        model.eval(); tot = tots = n = 0.0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(device_type="cuda", enabled=amp):
                    pred = model(x)
                loss, s = crit(pred, y)
                tot += loss.item() * x.size(0); tots += s.item() * x.size(0); n += x.size(0)
        va_loss, va_ssim = tot / n, tots / n
        sch.step(va_loss)
        dt = time.time() - t0
        state["train_time"] += dt; state["epoch"] = epoch
        state["history"].append({"epoch": epoch, "train_loss": tr_loss, "train_ssim": tr_ssim, "val_loss": va_loss,
                                 "val_ssim": va_ssim, "lr_decoder": opt.param_groups[-1]["lr"],
                                 "lr_encoder": opt.param_groups[0]["lr"] if len(opt.param_groups) > 1 else 0.0})
        mark = ""
        if va_loss < state["best_val"]:
            state["best_val"], state["best_epoch"] = va_loss, epoch
            torch.save(model.state_dict(), best_path); mark = " <- terbaik"
        print(f"  Epoch {epoch:02d}/{max_epoch} [{dt/60:.1f} mnt] train {tr_loss:.4f} (SSIM {tr_ssim:.4f}) | "
              f"val {va_loss:.4f} (SSIM {va_ssim:.4f}) | LR dec {opt.param_groups[-1]['lr']:.1e}{mark}")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "rng": _rng_state()}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
    json.dump({k: v for k, v in state.items()}, open(os.path.join(run_dir, "riwayat.json"), "w"), indent=2)
    print(f"  >> {run_id} selesai: terbaik epoch {state['best_epoch']} (val loss {state['best_val']:.4f}), "
          f"{state['train_time']/60:.1f} menit")
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return state


if __name__ == "__main__":
    import sys
    for rid in (sys.argv[1:] or URUTAN_DISARANKAN):
        latih(rid)
