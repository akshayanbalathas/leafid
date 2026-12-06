"""Figures for the README and slides, from the committed reports/. Run from the repo root:
    python reports/figures/make_figures.py
"""
import pandas as pd, matplotlib, json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
R = "reports"
runs = [("simple_cnn","#257de0","o"),("enhanced_cnn","#f47230","s"),("res_cnn","#00b894","^"),
        ("resnet50_probe","#f2a600","D"),("resnet50_full","#ee7fac","o"),("resnet50_labonly","#008a17","v")]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333",
                     "xtick.color": "#555", "ytick.color": "#555"})
fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
for run, c, m in runs:
    h = pd.read_csv(f"{R}/{run}/history.csv")
    ax.plot(h.epoch, h.val_field_top1 * 100, color=c, lw=2, marker=m, ms=5, label=run,
            markeredgecolor="white", markeredgewidth=1)
    x, y = h.epoch.iloc[-1], h.val_field_top1.iloc[-1] * 100
    ax.annotate(f"{run}  {y:.0f}%", (x, y), xytext=(6, -7 if run == "res_cnn" else (5 if run == "enhanced_cnn" else 0)), textcoords="offset points",
                va="center", fontsize=9, color="#333",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.axvline(3.5, color="#9c9c9c", lw=1, ls="--")
ax.text(4.2, 67, "backbone unfrozen\n(full, lab-only)", fontsize=8.5, color="#555", va="bottom")
ax.set(xlabel="epoch", ylabel="validation top-1 on field photos (%)", ylim=(0, 100), xlim=(0.5, 36.5))
ax.set_title("Validation accuracy on field photos, per epoch", loc="left", fontsize=12, color="#222")
ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=2)
fig.tight_layout(); fig.savefig(f"{R}/figures/val_curves_field.png"); plt.close(fig)

panels = ["simple_cnn", "resnet50_full", "resnet50_labonly"]
ims = [Image.open(f"{R}/{p}/confusion_field.png").convert("RGB") for p in panels]
w = max(i.width for i in ims); h = max(i.height for i in ims); head = 70
out = Image.new("RGB", (w * 3, h + head), "white"); d = ImageDraw.Draw(out)
try: f = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
except OSError: f = ImageFont.load_default()
for k, (p, im) in enumerate(zip(panels, ims)):
    m = json.load(open(f"{R}/{p}/metrics.json"))
    out.paste(im, (k * w, head))
    d.text((k * w + w // 2, head // 2), f"{p}  (field top-1 {m['field']['top1']*100:.1f}%)", fill="#222", font=f, anchor="mm")
out.save(f"{R}/figures/confusion_field_compare.png", optimize=True)
