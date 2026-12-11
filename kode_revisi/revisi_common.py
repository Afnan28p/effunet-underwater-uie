# -*- coding: utf-8 -*-
"""
revisi_common.py — modul bersama untuk revisi naskah INOVTEK (Tingkat 1 & 2).

Isi:
  * konfigurasi & lokasi folder (Google Drive / Colab)
  * pembentukan dataset & split yang IDENTIK dengan 9 notebook pelatihan (seed split 42)
  * arsitektur EffUNet (sama persis), dengan opsi encoder acak / dibekukan
  * metrik per citra: MSE, PSNR, SSIM (7x7 seragam & 11x11 Gaussian), LPIPS, dE2000,
    UIQM (+UICM/UISM/UIConM), UCIQE (+sigma_c/con_l/mu_s)
  * baseline klasik: Color Balance and Fusion (Ancuti et al., 2018)

Semua skrip 00..07 dan 10 meng-import modul ini.
"""
import os, sys, glob, json, random, zipfile, shutil, time, platform
import numpy as np

# ----------------------------------------------------------------------------------------------
# 1. LOKASI FOLDER  (ubah di notebook driver lewat set_paths(...), bukan di sini)
# ----------------------------------------------------------------------------------------------
P = {
    "PROJECT_DIR": "/content/drive/MyDrive/PTA BATCH 2/Percobaan Model",
    "ZIP_PATH": "/content/drive/MyDrive/PTA BATCH 2/Dataset.zip",
    "DATA_ROOT": "/content/EUVP_dataset",
    # UIEB (opsional, untuk 04): isi folder ATAU zip. Biarkan None bila belum diunduh.
    "UIEB_RAW": None,        # folder raw-890
    "UIEB_REF": None,        # folder reference-890
    "UIEB_CHAL": None,       # folder challenging-60
}


def set_paths(**kw):
    for k, v in kw.items():
        if k not in P:
            raise KeyError(k)
        P[k] = v
    os.makedirs(out_dir(), exist_ok=True)


def ckpt_dirs():
    """Folder checkpoint lama (9 run) dan baru (revisi)."""
    return [os.path.join(P["PROJECT_DIR"], "checkpoints_9run"),
            os.path.join(P["PROJECT_DIR"], "checkpoints_revisi")]


def out_dir(*sub):
    d = os.path.join(P["PROJECT_DIR"], "hasil_revisi", *sub)
    os.makedirs(d, exist_ok=True)
    return d


# ----------------------------------------------------------------------------------------------
# 2. KONFIGURASI (SAMA dengan notebook 9 run)
# ----------------------------------------------------------------------------------------------
CONFIG = {
    "img_size": 256, "batch_size": 128, "epochs": 40, "val_split": 0.2, "split_seed": 42,
    "paired_subsets": ["underwater_imagenet", "underwater_scenes"],
    "n_unpaired_test": 1000, "n_unpaired_target": 1000,
    "encoder_name": "tf_efficientnetv2_s.in1k",
    "encoder_lr_ratio": 0.1, "weight_decay": 1e-4, "loss_alpha": 0.7,
    "scheduler_factor": 0.5, "scheduler_patience": 5, "use_amp": True,
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------------
# 3. DATASET (disalin dari notebook; urutan & split identik)
# ----------------------------------------------------------------------------------------------
def siapkan_dataset(zip_path=None, local_dir=None):
    """Ekstrak ZIP EUVP dari Drive ke disk lokal Colab (sekali per sesi)."""
    zip_path = zip_path or P["ZIP_PATH"]; local_dir = local_dir or P["DATA_ROOT"]
    penanda = os.path.join(local_dir, ".ekstraksi_selesai")
    if os.path.exists(penanda):
        print("Dataset sudah diekstrak di sesi ini:", local_dir)
        return local_dir
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ZIP dataset tidak ditemukan: {zip_path}")
    t0 = time.time()
    lokal_zip = "/content/euvp_dataset.zip" if os.path.isdir("/content") else os.path.join(local_dir + "_tmp.zip")
    shutil.copy(zip_path, lokal_zip)
    shutil.rmtree(local_dir, ignore_errors=True)
    with zipfile.ZipFile(lokal_zip) as z:
        z.extractall(local_dir)
    os.remove(lokal_zip)
    open(penanda, "w").close()
    print(f"Dataset diekstrak ke {local_dir} dalam {(time.time() - t0) / 60:.1f} menit.")
    return local_dir


def find_dir_by_exact_name(root, target_name):
    out = []
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if d.lower() == target_name.lower():
                out.append(os.path.join(dirpath, d))
    return sorted(out)


def paired_samples():
    """Daftar (path_A, path_B, subset) dengan urutan sama seperti EUVPPairedDataset di notebook."""
    roots = find_dir_by_exact_name(P["DATA_ROOT"], "Paired")
    if not roots:
        raise FileNotFoundError("Folder 'Paired' tidak ditemukan di " + P["DATA_ROOT"])
    root = roots[0]
    samples = []
    for subset in CONFIG["paired_subsets"]:
        dA, dB = os.path.join(root, subset, "trainA"), os.path.join(root, subset, "trainB")
        filesB = set(os.listdir(dB))
        for f in sorted(os.listdir(dA)):
            if f.lower().endswith(IMG_EXTS) and f in filesB:
                samples.append((os.path.join(dA, f), os.path.join(dB, f), subset))
    return samples


def split_indices(n_total=None):
    """Indeks latih & validasi IDENTIK dengan notebook (torch.randperm, seed 42, 20% pertama = validasi)."""
    import torch
    if n_total is None:
        n_total = len(paired_samples())
    n_val = int(n_total * CONFIG["val_split"])
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(CONFIG["split_seed"])).tolist()
    return perm[n_val:], perm[:n_val]


def unpaired_paths(sub="trainA", n=1000, seed=42):
    root = find_dir_by_exact_name(P["DATA_ROOT"], "Unpaired")[0]
    d = os.path.join(root, sub)
    paths = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))
    if n is not None and len(paths) > n:
        paths = random.Random(seed).sample(paths, n)
    return paths


def load_img01(path, size=256):
    """Baca citra RGB, resize (torchvision T.Resize default = bilinear+antialias, sama dengan notebook),
    kembalikan tensor CHW [0,1]. size=None -> resolusi asli."""
    from PIL import Image
    import torchvision.transforms as T
    img = Image.open(path).convert("RGB")
    tf = [T.Resize((size, size))] if size else []
    return T.Compose(tf + [T.ToTensor()])(img)


class PairedDS:
    """Dataset berpasangan sederhana (tanpa augmentasi) untuk evaluasi."""
    def __init__(self, pairs, size=256):
        self.pairs, self.size = pairs, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i][:2]
        return load_img01(a, self.size), load_img01(b, self.size), i


class SingleDS:
    def __init__(self, paths, size=256):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_img01(self.paths[i], self.size), i


# ----------------------------------------------------------------------------------------------
# 4. MODEL (identik dengan notebook; tambahan opsi untuk ablasi)
# ----------------------------------------------------------------------------------------------
def _model_classes():
    import torch, torch.nn as nn, torch.nn.functional as F, timm

    class EfficientNetV2Encoder(nn.Module):
        def __init__(self, model_name, pretrained=True):
            super().__init__()
            self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
            self.feature_channels = self.backbone.feature_info.channels()
            cfg = getattr(self.backbone, "pretrained_cfg", None) or {}
            self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))

        def forward(self, x):
            return self.backbone((x - self.mean) / self.std)

    class DoubleConv(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.block(x)

    class UpBlock(nn.Module):
        def __init__(self, in_ch, skip_ch, out_ch):
            super().__init__()
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
            self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

        def forward(self, x, skip):
            x = self.up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class EffUNet(nn.Module):
        def __init__(self, model_name, pretrained=True):
            super().__init__()
            self.encoder = EfficientNetV2Encoder(model_name, pretrained)
            ch = self.encoder.feature_channels
            self.bottleneck = DoubleConv(ch[-1], ch[-1])
            self.up_blocks = nn.ModuleList()
            in_ch = ch[-1]
            for skip_ch in reversed(ch[:-1]):
                self.up_blocks.append(UpBlock(in_ch, skip_ch, skip_ch))
                in_ch = skip_ch
            self.final_up = nn.Sequential(nn.ConvTranspose2d(in_ch, 32, 2, stride=2),
                                          nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.head = nn.Sequential(DoubleConv(32, 32), nn.Conv2d(32, 3, 1), nn.Sigmoid())

        def forward(self, x):
            size = x.shape[-2:]
            feats = self.encoder(x)
            y = self.bottleneck(feats[-1])
            for up, skip in zip(self.up_blocks, reversed(feats[:-1])):
                y = up(y, skip)
            y = self.head(self.final_up(y))
            if y.shape[-2:] != size:
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            return y

    return EffUNet


def build_model(pretrained=True, dev=None):
    EffUNet = _model_classes()
    if os.environ.get("REVISI_TEST") == "1":               # hanya untuk uji lokal tanpa internet
        pretrained = False
    return EffUNet(CONFIG["encoder_name"], pretrained).to(dev or device())


def find_ckpt(run_id):
    for d in ckpt_dirs():
        p = os.path.join(d, f"{run_id}_best.pth")
        if os.path.exists(p):
            return p
    return None


def list_runs():
    """Semua run yang punya <RUN>_best.pth di checkpoints_9run dan checkpoints_revisi."""
    runs = []
    for d in ckpt_dirs():
        for p in sorted(glob.glob(os.path.join(d, "*_best.pth"))):
            runs.append(os.path.basename(p)[:-len("_best.pth")])
    return runs


def load_trained(run_id, dev=None):
    import torch
    p = find_ckpt(run_id)
    if p is None:
        raise FileNotFoundError(f"Checkpoint {run_id}_best.pth tidak ditemukan")
    m = build_model(pretrained=False, dev=dev)          # bobot ditimpa checkpoint; tidak perlu unduh ImageNet
    m.load_state_dict(torch.load(p, map_location=dev or device()))
    m.eval()
    return m


def predict(model, x, amp=True):
    """Prediksi batch (B,3,H,W) [0,1]. AMP dipakai sama seperti evaluasi notebook asli."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=(amp and dev.type == "cuda")):
        y = model(x.to(dev))
    return y.float().clamp(0, 1)


def to_np(t):
    return t.detach().float().cpu().permute(1, 2, 0).numpy().clip(0, 1)


# ----------------------------------------------------------------------------------------------
# 5. METRIK PER CITRA
# ----------------------------------------------------------------------------------------------
def calc_mse(p, t):
    return float(np.mean((p.astype(np.float64) - t.astype(np.float64)) ** 2))


def calc_psnr(p, t):
    from skimage.metrics import peak_signal_noise_ratio as sk_psnr
    return float(sk_psnr(t, p, data_range=1.0))


def calc_ssim7(p, t):
    """Sama dengan naskah: scikit-image bawaan (jendela seragam 7x7), rata-rata 3 kanal."""
    from skimage.metrics import structural_similarity as sk_ssim
    return float(sk_ssim(t, p, channel_axis=-1, data_range=1.0))


def calc_ssim11(p, t):
    """Pengaturan Wang et al. (2004): jendela Gaussian 11x11, sigma 1,5, kovarians populasi."""
    from skimage.metrics import structural_similarity as sk_ssim
    return float(sk_ssim(t, p, channel_axis=-1, data_range=1.0, gaussian_weights=True, sigma=1.5,
                         use_sample_covariance=False))


def calc_de2000(p, t):
    """Rata-rata CIEDE2000 per piksel (makin kecil makin baik)."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    return float(np.mean(deltaE_ciede2000(rgb2lab(t), rgb2lab(p))))


_LPIPS = {}


def lpips_model(dev=None):
    import lpips
    dev = dev or device()
    if dev not in _LPIPS:
        uji = os.environ.get("REVISI_TEST") == "1"          # hanya untuk uji lokal tanpa internet
        _LPIPS[dev] = lpips.LPIPS(net="alex", verbose=False, pnet_rand=uji).to(dev).eval()
    return _LPIPS[dev]


def calc_lpips_batch(pred, ref):
    """pred, ref: tensor (B,3,H,W) [0,1] -> list LPIPS (AlexNet, Zhang et al. 2018)."""
    import torch
    m = lpips_model(str(pred.device) if pred.is_cuda else "cpu")
    with torch.no_grad():
        d = m(pred.float() * 2 - 1, ref.float().to(pred.device) * 2 - 1)
    return [float(v) for v in d.view(-1).cpu()]


# --- UIQM (Panetta et al., 2016) — identik dengan notebook (piksel 0-255, blok 8x8, alpha trim 0,1)
BS = 8


def _trimmed_mean(x, a=0.1):
    s = np.sort(x.ravel()); K = s.size
    lo, hi = int(np.ceil(a * K)), int(np.floor(a * K))
    return s[lo:K - hi].mean()


def _uicm(img):
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    RG, YB = R - G, 0.5 * (R + G) - B
    mu_rg, mu_yb = _trimmed_mean(RG), _trimmed_mean(YB)
    var_rg, var_yb = np.mean((RG - mu_rg) ** 2), np.mean((YB - mu_yb) ** 2)
    return -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb)


def _blocks(ch, bs=BS):
    h, w = ch.shape[0] // bs * bs, ch.shape[1] // bs * bs
    return ch[:h, :w].reshape(h // bs, bs, w // bs, bs)


def _eme(ch):
    b = _blocks(ch)
    mx, mn = b.max(axis=(1, 3)), b.min(axis=(1, 3))
    ok = (mx > 0) & (mn > 0)
    return 2.0 / mx.size * np.sum(np.log(mx[ok] / mn[ok]))


def _uism(img):
    import cv2
    total = 0.0
    for c, lam in zip(range(3), (0.299, 0.587, 0.114)):
        ch = img[..., c]
        sob = np.hypot(cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3))
        total += lam * _eme(sob * ch)
    return total


def _uiconm(img):
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    b = _blocks(gray)
    mx, mn = b.max(axis=(1, 3)), b.min(axis=(1, 3))
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    r = top[ok] / bot[ok]
    return -np.sum(r * np.log(r)) / mx.size


def calc_uiqm(img01):
    img = img01.astype(np.float64) * 255.0
    c1, c2, c3 = float(_uicm(img)), float(_uism(img)), float(_uiconm(img))
    return {"UICM": c1, "UISM": c2, "UIConM": c3, "UIQM": 0.0282 * c1 + 0.2953 * c2 + 3.5753 * c3}


def calc_uciqe(img01):
    from skimage.color import rgb2lab
    lab = rgb2lab(np.clip(img01, 0, 1))
    L, a, b = lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0
    C = np.sqrt(a ** 2 + b ** 2)
    sigma_c = C.std()
    con_l = np.percentile(L, 99) - np.percentile(L, 1)
    mu_s = np.mean(C / (np.sqrt(C ** 2 + L ** 2) + 1e-8))
    return {"sigma_c": float(sigma_c), "con_l": float(con_l), "mu_s": float(mu_s),
            "UCIQE": float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)}


NR_KEYS = ["UICM", "UISM", "UIConM", "UIQM", "sigma_c", "con_l", "mu_s", "UCIQE"]
FR_KEYS = ["MSE", "PSNR", "SSIM7", "SSIM11", "LPIPS", "dE2000"]


def nr_scores(img01):
    d = calc_uiqm(img01); d.update(calc_uciqe(img01)); return d


def fr_scores(p, t):
    return {"MSE": calc_mse(p, t), "PSNR": calc_psnr(p, t), "SSIM7": calc_ssim7(p, t),
            "SSIM11": calc_ssim11(p, t), "dE2000": calc_de2000(p, t)}


# ----------------------------------------------------------------------------------------------
# 6. BASELINE KLASIK: Color Balance and Fusion (Ancuti et al., IEEE TIP 27(1), 2018)
#    Dari makalah: kompensasi kanal merah (Pers. 4, alpha=1), Gray-World, input-1 = koreksi gamma,
#    input-2 = normalized unsharp masking (Pers. 6), bobot Laplacian + saliency (Achanta) + saturasi
#    (Pers. 7), normalisasi bobot dengan delta=0,1, fusi multiskala piramida Laplacian/Gaussian.
#    Parameter yang TIDAK disebut makalah ditetapkan di sini dan dilaporkan di naskah:
ANCUTI = {"gamma": 2.0, "sigma_unsharp": 2.0, "levels": 5, "alpha_red": 1.0, "delta": 0.1}
# ----------------------------------------------------------------------------------------------
def _gauss(img, sigma):
    import cv2
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _gaussian_pyramid(img, levels):
    import cv2
    g = [img]
    for _ in range(levels - 1):
        g.append(cv2.pyrDown(g[-1]))
    return g


def _laplacian_pyramid(img, levels):
    import cv2
    g = _gaussian_pyramid(img, levels)
    lap = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap.append(g[i] - up)
    lap.append(g[-1])
    return lap


def _collapse(lap):
    import cv2
    img = lap[-1]
    for l in reversed(lap[:-1]):
        img = cv2.pyrUp(img, dstsize=(l.shape[1], l.shape[0])) + l
    return img


def ancuti_fusion(img01, prm=ANCUTI):
    """img01: HxWx3 float [0,1] RGB -> HxWx3 float [0,1]."""
    import cv2
    from skimage.color import rgb2lab
    I = img01.astype(np.float32)
    R, G, B = I[..., 0], I[..., 1], I[..., 2]
    # (4) kompensasi kanal merah
    Rc = R + prm["alpha_red"] * (G.mean() - R.mean()) * (1 - R) * G
    Ic = np.stack([Rc, G, B], -1)
    # Gray-World
    means = Ic.reshape(-1, 3).mean(0)
    wb = np.clip(Ic * (means.mean() / (means + 1e-6)), 0, 1).astype(np.float32)
    # input 1: koreksi gamma ; input 2: normalized unsharp masking (6)
    in1 = np.power(wb, prm["gamma"]).astype(np.float32)
    hp = wb - _gauss(wb, prm["sigma_unsharp"])
    hp = (hp - hp.min()) / (hp.max() - hp.min() + 1e-8)          # N{.}: histogram stretching
    in2 = ((wb + hp) / 2).astype(np.float32)
    inputs = [in1, in2]
    # bobot
    weights = []
    for x in inputs:
        lum = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        wl = np.abs(cv2.Laplacian(lum, cv2.CV_32F))                          # Laplacian contrast
        lab = rgb2lab(x).astype(np.float32)
        ws = np.linalg.norm(_gauss(lab, 1.0) - lab.reshape(-1, 3).mean(0), axis=-1)   # saliency (Achanta)
        ws = ws / (ws.max() + 1e-8)
        wsat = np.sqrt(((x - lum[..., None]) ** 2).mean(-1))                # saturation (7)
        weights.append((wl + ws + wsat).astype(np.float32))
    d, K = prm["delta"], len(inputs)
    tot = sum(weights) + K * d
    weights = [(w + d) / tot for w in weights]                                # normalisasi bobot
    # fusi multiskala
    lv = prm["levels"]
    out = None
    for x, w in zip(inputs, weights):
        lx = _laplacian_pyramid(x, lv)
        gw = _gaussian_pyramid(w, lv)
        fused = [l * g[..., None] for l, g in zip(lx, gw)]
        out = fused if out is None else [a + b for a, b in zip(out, fused)]
    return np.clip(_collapse(out), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# 7. UTILITAS
# ----------------------------------------------------------------------------------------------
def lingkungan():
    import torch, torchvision, timm, skimage, cv2
    d = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
         "timm": timm.__version__, "scikit-image": skimage.__version__, "opencv": cv2.__version__,
         "numpy": np.__version__,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
    for mod in ("pytorch_msssim", "lpips", "imagehash", "scipy", "pandas"):
        try:
            m = __import__(mod); d[mod] = getattr(m, "__version__", "?")
        except ImportError:
            d[mod] = "tidak terpasang"
    return d


def write_csv(rows, path):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")   # pemisah koma, UTF-8
    print("  tersimpan:", path, f"({len(rows)} baris)")
