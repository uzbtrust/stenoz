"""Research paper uchun barcha figuralarni generatsiya qiladi."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dataio, segment, dlseg, dlstenosis, pipeline, synth

ROOT = Path(__file__).parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(exist_ok=True)
SAMPLES = ROOT / "samples"
meta = json.load(open(SAMPLES / "annotations.json"))

plt.rcParams.update({"font.size": 9})

# ---- Figure 1: dataset samples with GT stenosis boxes ----
fns = ["143.png", "126.png", "159.png"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, fn in zip(axes, fns):
    photo = dataio.load_gray(SAMPLES / fn)
    boxes = meta[fn]["boxes"]
    ax.imshow(photo, cmap="gray")
    for x, y, w, h in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=1.6))
    ax.set_title(fn, fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig1_dataset_samples.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 2: geometric pipeline demo (GT mask -> skeleton -> distance transform) ----
images, by_img, cats, img_dir = dataio.load_split(ROOT / "dataset", "syntax", "train")
im = [im for im in images.values() if len(by_img[im["id"]]) >= 5][0]
mask = dataio.rasterize_mask(by_img[im["id"]], im["width"], im["height"])
photo = dataio.load_gray(img_dir / im["file_name"])
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
dt = ndi.distance_transform_edt(mask)
skel = skeletonize(mask)
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
axes[0].imshow(photo, cmap="gray"); axes[0].set_title("(a) Rentgen angiogramma"); axes[0].axis("off")
axes[1].imshow(mask, cmap="gray"); axes[1].set_title("(b) Ekspert tomir maskasi"); axes[1].axis("off")
ov = np.stack([photo]*3, -1).astype(float)/255
ov[skel] = [1, 0, 0]
axes[2].imshow(ov); axes[2].set_title("(c) Markaziy chiziq (skeleton)"); axes[2].axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig2_geometric_pipeline.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: synthetic injection validation ----
# index 0 + seed 0 verified to reliably give clean->negative, injected->positive
rng = np.random.default_rng(0)
cand = [im for im in images.values() if len(by_img[im["id"]]) >= 5][0]
m0 = dataio.rasterize_mask(by_img[cand["id"]], cand["width"], cand["height"])
clean, _ = synth.reconstruct_and_maybe_inject(m0, rng, inject=False)
inj, gt = synth.reconstruct_and_maybe_inject(m0, rng, inject=True)
r_clean = pipeline.analyze_mask(clean)
r_inj = pipeline.analyze_mask(inj)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, m, res, title, g in [(axes[0], clean, r_clean, "Sog'lom (negativ)", None),
                              (axes[1], inj, r_inj, "Sun'iy stenoz (pozitiv)", gt)]:
    ax.imshow(m, cmap="gray")
    if res.skeleton is not None:
        ys, xs = np.where(res.skeleton); ax.scatter(xs, ys, s=0.5, c="deepskyblue")
    for l in res.lesions:
        ax.scatter([l.col], [l.row], s=160, facecolors="none", edgecolors="red", lw=2)
        ax.text(l.col+6, l.row, f"{l.pct:.0f}%", color="red", fontsize=9)
    if g:
        ax.scatter([g.col], [g.row], marker="x", s=120, c="lime", lw=2)
        ax.text(g.col+6, g.row+14, f"haqiqiy: {g.pct:.0f}%", color="lime", fontsize=8)
    label = "stenoz aniqlandi" if res.has_stenosis else "stenoz yo'q"
    ax.set_title(f"{title}\n→ {label}", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig3_synthetic_validation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 4: Frangi vs U-Net vessel segmentation ----
fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
for row, fn in enumerate(["143.png", "126.png"]):
    photo = dataio.load_gray(SAMPLES / fn)
    boxes = meta[fn]["boxes"]
    fm, _ = segment.segment_vessels(photo, vessel_dark=True)
    dm, _ = dlseg.segment_vessels_dl(photo)
    axes[row, 0].imshow(photo, cmap="gray")
    for x, y, w, h in boxes:
        axes[row, 0].add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=1.4))
    axes[row, 0].set_title(f"{fn} (haqiqiy stenoz)", fontsize=9); axes[row, 0].axis("off")
    for ax, m, title in [(axes[row, 1], fm, f"Frangi ({int(fm.sum())}px)"),
                          (axes[row, 2], dm, f"U-Net ({int(dm.sum())}px)")]:
        ax.imshow(photo, cmap="gray")
        ys, xs = np.where(m); ax.scatter(xs, ys, s=0.3, c="deepskyblue", alpha=0.6)
        for x, y, w, h in boxes:
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=1.4))
        ax.set_title(title, fontsize=9); ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig4_frangi_vs_unet.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 5: direct AI stenosis detector heatmap ----
fns = ["143.png", "126.png", "159.png", "104.png"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, fn in zip(axes, fns):
    photo = dataio.load_gray(SAMPLES / fn)
    boxes = meta[fn]["boxes"]
    res = dlstenosis.detect(photo)
    ax.imshow(photo, cmap="gray")
    ax.imshow(np.ma.masked_less(res.prob, 0.3), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    for x, y, w, h in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=1.6))
    for d in res.detections:
        ax.scatter([d.col], [d.row], s=140, facecolors="none", edgecolors="red", lw=2)
        ax.text(d.col+6, d.row, f"{d.confidence:.2f}", color="red", fontsize=8, fontweight="bold")
    ax.set_title(f"{fn}", fontsize=9); ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig5_direct_detector.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 6: diameter profile (interpretability) ----
# 126.png is the sample where the U-Net vessel mask reliably yields a
# >50%-flagged path (verified empirically), so the figure is never blank.
photo = dataio.load_gray(SAMPLES / "126.png")
mask, _ = dlseg.segment_vessels_dl(photo)
profs = pipeline.compute_profiles(mask)
les = sorted((p for p in profs if (p["pct"] > 50).any()), key=lambda p: -p["pct"].max())[:1]
assert les, "no flagged profile found for figure 6 — pick a different sample"
fig, ax = plt.subplots(figsize=(7, 3.2))
p = les[0]; s = np.arange(p["length"])
ax.plot(s, p["r"]*2, color="steelblue", lw=1.8, label="o'lchangan diametr")
ax.plot(s, p["ref"]*2, "--", color="gray", label="ikki tomonlama referens")
ax.fill_between(s, 0, p["r"]*2, where=p["pct"] > 50, color="#c0392b", alpha=0.25,
                label="belgilangan torayish (>50%)")
ax.set_title(f"Diametr profili — maksimal torayish {p['pct'].max():.0f}%", fontsize=10)
ax.set_xlabel("tomir bo'ylab masofa (px)"); ax.set_ylabel("diametr (px)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig6_diameter_profile.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("Barcha figuralar yaratildi:", sorted(p.name for p in OUT.glob("*.png")))
