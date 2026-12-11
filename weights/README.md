# Trained weights

Checkpoints (`<RUN>_best.pth`, ≈84 MB each) are attached to the GitHub Release **v1.0** of this repository (or the archive linked there).

| Group | Runs |
|---|---|
| Main | ADAMW-S42/43/44, ADAM-S42/43/44, SGDM-S42/43/44 |
| Ablation | ABL-RAND-ADAM-S42/43/44 (random encoder), ABL-FROZ-ADAM-S42/43/44 (frozen encoder) |
| Learning-rate search | LR-ADAMW-3e-05-S42, LR-ADAMW-0.0003-S42, LR-ADAM-3e-05-S42, LR-ADAM-0.0003-S42, LR-SGDM-0.003-S42, LR-SGDM-0.01-S42 |

Load with `kode_revisi/revisi_common.py`:

```python
import revisi_common as C
model = C.load_trained("ADAM-S42")   # looks for the checkpoint in the folders given by C.ckpt_dirs()
```
