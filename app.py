"""
Qon tomir stenozi detektori — Streamlit interfeysi.

Asosiy: AI detektor (U-Net, ARCADE stenosis'da o'qitilgan) — stenozni
to'g'ridan-to'g'ri topadi (bor/yo'q + joy + ishonch).
Izohlash: tomir U-Net segmentatsiyasi + diametr profili (torayish darajasi).

Ma'lumot manbalari:
  • Rentgen — namunalar (samples/) — AI detektor
  • MRT — rasm yuklash — geometrik usul (AI modellari rentgen uchun o'qitilgan)

Ishga tushirish:  streamlit run app.py
"""
from __future__ import annotations
import sys, json, random
from pathlib import Path
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
import dataio, pipeline, segment, dlseg, dlstenosis  # noqa: E402

st.set_page_config(page_title="Stenoz detektori", layout="wide", page_icon="🩺")
SAMPLES = ROOT / "samples"


# ------------------------------ yordamchilar ------------------------------
def severity(pct):
    if pct >= 70: return "jiddiy", "#c0392b"
    if pct >= 50: return "o'rtacha", "#e67e22"
    return "minimal", "#27ae60"


@st.cache_data(show_spinner=False)
def load_samples():
    meta_p = SAMPLES / "annotations.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    files = sorted(p.name for p in SAMPLES.glob("*.png"))
    return files, meta


@st.cache_data(show_spinner=False)
def ai_detect(arr, thresh):
    return dlstenosis.detect(arr, thresh=thresh)


@st.cache_data(show_spinner=False)
def vessel_mask(arr, use_dl):
    if use_dl and dlseg.available():
        m, _ = dlseg.segment_vessels_dl(arr)
    else:
        m, _ = segment.segment_vessels(arr, vessel_dark=True)
    return m


def ai_figure(photo, res, gt_boxes):
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(photo, cmap="gray")
    if res.prob is not None:
        ax.imshow(np.ma.masked_less(res.prob, 0.30), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    if gt_boxes:
        for (x, y, w, h) in gt_boxes:
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=2))
    for d in res.detections:
        ax.scatter([d.col], [d.row], s=240, facecolors="none", edgecolors="red", lw=2.4)
        ax.text(d.col + 8, d.row, f"{d.confidence:.2f}", color="red", fontsize=10, fontweight="bold")
    ax.axis("off"); fig.tight_layout()
    return fig


def geom_figure(photo, gres):
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(photo, cmap="gray")
    if gres.skeleton is not None:
        ys, xs = np.where(gres.skeleton); ax.scatter(xs, ys, s=0.4, c="deepskyblue", alpha=0.7)
    for l in gres.lesions:
        _, c = severity(l.pct)
        ax.scatter([l.col], [l.row], s=260, facecolors="none", edgecolors=c, lw=2.4)
        ax.text(l.col + 8, l.row, f"{l.pct:.0f}%", color=c, fontsize=10, fontweight="bold")
    ax.axis("off"); fig.tight_layout()
    return fig


def profile_figure(profiles, threshold):
    les = sorted((p for p in profiles if (p["pct"] > threshold).any()), key=lambda p: -p["pct"].max())[:2]
    if not les:
        return None
    fig, axes = plt.subplots(len(les), 1, figsize=(6.5, 2.3 * len(les)), squeeze=False)
    for ax, p in zip(axes[:, 0], les):
        s = np.arange(p["length"])
        ax.plot(s, p["r"] * 2, color="steelblue", lw=1.8, label="o'lchangan diametr")
        ax.plot(s, p["ref"] * 2, "--", color="gray", label="referens diametr")
        ax.fill_between(s, 0, p["r"] * 2, where=p["pct"] > threshold, color="#c0392b", alpha=0.25)
        ax.set_title(f"Tomir #{p['path_id']} — max torayish {p['pct'].max():.0f}%", fontsize=9)
        ax.set_xlabel("masofa (px)"); ax.set_ylabel("diametr (px)"); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ------------------------------ sidebar ------------------------------
st.sidebar.title("🩺 Stenoz detektori")
source = st.sidebar.radio("Ma'lumot manbai",
                          ["Rentgen — namunalar", "MRT — rasm yuklash"])
ai_ok = dlstenosis.available()

st.sidebar.markdown("---")
if source.startswith("Rentgen") and ai_ok:
    method = st.sidebar.radio("Aniqlash usuli",
                              ["AI detektor (U-Net)", "Geometrik (izohlanadigan)"])
    use_ai = method.startswith("AI")
    conf = st.sidebar.slider("AI ishonch chegarasi", 0.1, 0.9, 0.5, 0.05)
    f1 = dlstenosis.val_f1()
    if f1:
        st.sidebar.caption(f"Model: ARCADE stenosis · test F1≈0.64 · sensitivity≈0.96")
else:
    use_ai = False
    conf = 0.5
    if source.startswith("MRT"):
        st.sidebar.info("AI modellari rentgen uchun o'qitilgan — MRT'da "
                        "geometrik usul ishlatiladi.")

with st.sidebar.expander("Geometrik sozlamalar"):
    threshold = st.slider("Stenoz chegarasi (%)", 30, 90, 50, 5)
    win = st.slider("Referens oynasi (px)", 4, 25, 10, 1)
    gap = st.slider("Chetlanish (px)", 0, 8, 3, 1)
    r_ref_floor = st.slider("Min. referens radius", 1.0, 5.0, 2.0, 0.5)
det = dict(threshold=float(threshold), win=int(win), gap=int(gap), r_ref_floor=float(r_ref_floor))


# ------------------------------ rasmni olish ------------------------------
st.title("Qon tomir stenozi detektori")
st.caption("AI (U-Net) bilan stenozni to'g'ridan-to'g'ri aniqlash + geometrik izohlash")

photo = None; gt_boxes = None
if source.startswith("Rentgen"):
    files, meta = load_samples()
    if files:
        c1, c2 = st.columns([1, 3])
        pick = c1.button("🎲  Tasodifiy namuna", use_container_width=True)
        if "sample" not in st.session_state or pick:
            st.session_state.sample = random.choice(files)
        fn = st.session_state.sample
        c2.markdown(f"**Namuna:** `{fn}` · ARCADE koronar angiografiya")
        photo = dataio.load_gray(SAMPLES / fn)
        gt_boxes = meta.get(fn, {}).get("boxes")
else:
    up = st.file_uploader("MRA / angiografiya rasmini yuklang",
                          type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if up is not None:
        photo = np.array(Image.open(up).convert("L"))
    else:
        st.info("Rasm yuklang.")


# ------------------------------ natija ------------------------------
if photo is not None:
    if use_ai:
        res = ai_detect(photo, float(conf))
        if res.has_stenosis:
            st.markdown(
                f"<div style='padding:14px 18px;border-radius:10px;background:#c0392b1a;"
                f"border-left:6px solid #c0392b'><span style='font-size:1.5em;font-weight:700;"
                f"color:#c0392b'>🔴 STENOZ ANIQLANDI</span><br>{len(res.detections)} ta o'choq · "
                f"eng yuqori ishonch: <b>{res.max_conf:.0%}</b></div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div style='padding:14px 18px;border-radius:10px;background:#27ae601a;"
                "border-left:6px solid #27ae60'><span style='font-size:1.5em;font-weight:700;"
                "color:#27ae60'>🟢 STENOZ ANIQLANMADI</span></div>", unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**AI aniqlash xaritasi**")
            st.pyplot(ai_figure(photo, res, gt_boxes))
            st.caption("🔥 stenoz issiqlik xaritasi · ⭕ o'choq markazi (ishonch) · 🟩 GT (kardiolog)")
        with c2:
            if res.detections:
                st.markdown("**Aniqlangan o'choqlar**")
                st.table([{"ishonch": f"{d.confidence:.0%}",
                           "joy (x,y)": f"({d.col:.0f}, {d.row:.0f})",
                           "hajm (px)": d.area} for d in res.detections])
        with st.expander("🔬 Geometrik izoh (tomir + diametr profili)"):
            mask = vessel_mask(photo, use_dl=True)
            gres = pipeline.analyze_mask(mask, **det)
            gc1, gc2 = st.columns(2)
            gc1.pyplot(geom_figure(photo, gres))
            profs = pipeline.compute_profiles(mask, win=int(win), gap=int(gap), r_ref_floor=float(r_ref_floor))
            pf = profile_figure(profs, float(threshold))
            if pf: gc2.pyplot(pf)
            else: gc2.info("Chegaradan oshiq torayish topilmadi.")
    else:
        # geometrik usul (MRT yoki tanlangan)
        vdark = source.startswith("Rentgen")
        mask, _ = segment.segment_vessels(photo, vessel_dark=vdark)
        gres = pipeline.analyze_mask(mask, **det)
        if gres.has_stenosis:
            sev, col = severity(gres.max_pct)
            st.markdown(
                f"<div style='padding:14px 18px;border-radius:10px;background:{col}1a;"
                f"border-left:6px solid {col}'><span style='font-size:1.5em;font-weight:700;color:{col}'>"
                f"🔴 STENOZ ANIQLANDI</span><br>Eng katta torayish: <b>{gres.max_pct:.0f}%</b> "
                f"({sev})</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='padding:14px 18px;border-radius:10px;background:#27ae601a;"
                        "border-left:6px solid #27ae60'><span style='font-size:1.5em;font-weight:700;"
                        "color:#27ae60'>🟢 STENOZ ANIQLANMADI</span></div>", unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.pyplot(geom_figure(photo, gres))
        profs = pipeline.compute_profiles(mask, win=int(win), gap=int(gap), r_ref_floor=float(r_ref_floor))
        pf = profile_figure(profs, float(threshold))
        if pf: c2.pyplot(pf)
        else: c2.info("Chegaradan oshiq torayish topilmadi.")

st.markdown("---")
st.caption("⚠️ Tadqiqot / namoyish vositasi. Klinik tashxis uchun mo'ljallanmagan.")
