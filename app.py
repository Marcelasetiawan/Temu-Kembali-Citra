"""Aplikasi temu kembali citra X-ray dada anak (Streamlit).

Semua angka, model, dan gambar dibaca dari folder codeocean/results, yaitu hasil menjalankan notebook
di codeocean/code (01 → 04). Jika notebook dijalankan ulang, dashboard ikut berubah.

Jalankan dari folder project:  .venv\\Scripts\\python -m streamlit run app.py
"""
import base64
import datetime
import io
import json
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ---------------------------------------------------------------- lokasi hasil notebook
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "codeocean" / "results"          # hasil notebook 01–04
DATA_DIR = OUT / "data"                       # pembagian data, ringkasan, dan gambar demo
CACHE_DIR = OUT / "cache"                     # cache citra (hanya ada di komputer yang menjalankan notebook 01)
RUNS_DIR = OUT / "runs"

# Pengaturan yang sama dengan notebook 00_Fungsi_Bersama.ipynb
CLASSES = ["Normal", "Bacteria", "Virus"]
SCENARIOS = {"s1_original": ("original", False), "s2_augment": ("original", True),
             "s3_clahe_augment": ("clahe", True)}
SCENARIO_LABELS = {"s1_original": "Skenario 1 (Original)", "s2_augment": "Skenario 2 (Augmentasi)",
                   "s3_clahe_augment": "Skenario 3 (CLAHE + Augmentasi)"}
MODEL_LABELS = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet121"}
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Ukuran cache dan pengaturan CLAHE dibaca dari hasil notebook 01
_INFO = json.loads((DATA_DIR / "prepare_info.json").read_text())
CACHE_SIZE = _INFO["ukuran_cache"]
CLAHE = cv2.createCLAHE(clipLimit=_INFO["clahe_clip_limit"], tileGridSize=tuple(_INFO["clahe_grid"]))


def build_transform(augment, train):
    """Transformasi uji (sama dengan notebook): resize, abu-abu 3 kanal, normalisasi ImageNet."""
    return transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.Grayscale(3),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class RetrievalNet(nn.Module):
    """Arsitektur yang sama dengan notebook: backbone CNN → embedding → Dropout → Dense 3 kelas."""

    def __init__(self, arch, num_classes=len(CLASSES), pretrained=False):
        super().__init__()
        pool = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        if arch == "mobilenet_v2":
            m = models.mobilenet_v2(weights=None)
            self.backbone, dim = nn.Sequential(m.features, *pool), m.classifier[1].in_features
        elif arch == "efficientnet_b0":
            m = models.efficientnet_b0(weights=None)
            self.backbone, dim = nn.Sequential(m.features, *pool), m.classifier[1].in_features
        else:
            m = models.densenet121(weights=None)
            self.backbone, dim = nn.Sequential(m.features, nn.ReLU(inplace=True), *pool), m.classifier.in_features
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.embed(x))


def run_dir(scenario, arch, tag=""):
    return RUNS_DIR / (f"{scenario}__{arch}" + (f"__{tag}" if tag else ""))

LABEL_ID = {"Normal": "Normal", "Bacteria": "Pneumonia Bakteri", "Virus": "Pneumonia Virus"}
LABEL_PENDEK = {"Normal": "Normal", "Bacteria": "Bakteri", "Virus": "Virus"}
WARNA = {"Normal": "#16A34A", "Bacteria": "#EA580C", "Virus": "#7C3AED"}
WARNA_MODEL = {"MobileNetV2": "#475569", "EfficientNet-B0": "#C8962E", "DenseNet121": "#7B1C2E"}
WARNA_SKEN = {"Skenario 1 (Original)": "#A8A29E", "Skenario 2 (Augmentasi)": "#7B1C2E",
              "Skenario 3 (CLAHE + Augmentasi)": "#C8962E"}
SKEN_PENDEK = {"Skenario 1 (Original)": "S1 Original", "Skenario 2 (Augmentasi)": "S2 Augmentasi",
               "Skenario 3 (CLAHE + Augmentasi)": "S3 CLAHE + Aug"}
URUT_MODEL = ["MobileNetV2", "EfficientNet-B0", "DenseNet121"]
URUT_SKEN = list(SCENARIO_LABELS.values())
MARUN = "#7B1C2E"
FIG = OUT / "figures"
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
         "November", "Desember"]

# Ikon garis sederhana (gaya Lucide) untuk kartu statistik.
IKON = {
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/>'
             '<path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
             '<line x1="12" y1="16" x2="12.01" y2="16"/>',
    "dot": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="3"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "refresh": '<path d="M3 12a9 9 0 0 1 15-6.7L21 8"/><path d="M21 3v5h-5"/>'
               '<path d="M21 12a9 9 0 0 1-15 6.7L3 16"/><path d="M3 21v-5h5"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
              '<polyline points="2 12 12 17 22 12"/>',
    "trophy": '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "archive": '<rect x="2" y="3" width="20" height="5" rx="1"/><path d="M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"/>'
               '<line x1="10" y1="12" x2="14" y2="12"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/>'
               '<line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
               '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
}

# Warna latar kartu (seperti dashboard contoh): nama -> (latar, bingkai)
# Semua kartu memakai satu warna (krem hangat + bingkai marun muda) agar tampilan seragam.
_KREM = ("rgba(255,251,247,.96)", "#EAD7CC")
TINT = {n: _KREM for n in ("rose", "slate", "gold", "teal", "white")}


def _sel(kelas):
    """Selector CSS untuk container yang berisi penanda .card-marker (dengan kelas warna tertentu)."""
    m = f".card-marker{kelas}"
    return (f'[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > '
            f'[data-testid="stElementContainer"] {m}),'
            f'[data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > '
            f'[data-testid="stElementContainer"] {m})')


CSS_KARTU = "\n".join(f"{_sel('.t-' + n)} {{background:{bg}; border-color:{bd};}}" for n, (bg, bd) in TINT.items())

ASSETS = Path(__file__).parent / "assets"
# logo sebagai data URI agar bisa dipakai di HTML (sidebar dan halaman pembuka)
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode((ASSETS / "logo.svg").read_bytes()).decode()
# ilustrasi X-ray dada (dipakai di kartu hero dan halaman pembuka)
LATAR_URI = "data:image/jpeg;base64," + base64.b64encode((ASSETS / "latar_xray.jpg").read_bytes()).decode()
# motif latar halaman: paru-paru kecil dan tanda plus medis, sangat samar
_MOTIF = ('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120">'
          '<g fill="none" stroke="#7B1C2E" stroke-opacity=".055" stroke-width="1.6" stroke-linecap="round">'
          '<path d="M30 14v9M30 23c-2 3-5 4-8 4M30 23c2 3 5 4 8 4"/>'
          '<path d="M24 18c-7 1-12 9-12 18 0 7 4 11 9 11 4 0 6-3 6-8V22c0-3-1-4-3-4z"/>'
          '<path d="M36 18c7 1 12 9 12 18 0 7-4 11-9 11-4 0-6-3-6-8V22c0-3 1-4 3-4z"/>'
          '<path d="M90 78v16M82 86h16"/></g>'
          '<g fill="#C8962E" fill-opacity=".16"><circle cx="90" cy="30" r="2"/><circle cx="30" cy="90" r="2"/></g></svg>')
MOTIF_URI = "data:image/svg+xml;base64," + base64.b64encode(_MOTIF.encode()).decode()
st.set_page_config(page_title="Temu Kembali X-Ray Pneumonia Anak", page_icon=Image.open(ASSETS / "logo.png"),
                   layout="wide", initial_sidebar_state="collapsed")   # menu samping tertutup; dibuka lewat panah
# Seluruh CSS dibungkus tanda kurung agar .replace() di bawah berlaku untuk semua potongan teks yang disambung dengan +,
# bukan hanya potongan terakhir (sebelumnya __MOTIF__/__LATAR__ di potongan pertama tidak pernah diganti).
st.markdown(("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&display=swap');
/* ---------- area utama: gambar X-ray redup di belakang lapisan krem transparan + motif paru-paru samar ---------- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 95% 8%, rgba(123,28,46,.10), transparent 380px),
    radial-gradient(circle at 5% 100%, rgba(200,150,46,.12), transparent 420px),
    url("__MOTIF__") 0 0/120px 120px,
    linear-gradient(160deg, rgba(248,239,234,.70) 0%, rgba(243,228,224,.55) 55%, rgba(239,220,217,.66) 100%),
    url("__LATAR__") right center/cover no-repeat,
    #EFDCD9;
  background-attachment:fixed;}
html {font-size:17px;}
[data-testid="stHeader"] {background:transparent;}
/* ikon toolbar (pojok kanan atas) berada di atas pita header marun, jadi putih */
[data-testid="stHeader"] button, [data-testid="stHeader"] svg, [data-testid="stHeader"] span {color:#FFFFFF !important;}
/* jarak atas memberi ruang untuk toolbar Streamlit (Share, menu) di pojok kanan atas */
.block-container {padding:3.6rem clamp(1rem, 3vw, 3rem) 3rem; max-width:100%;}
.serif {font-family:'Playfair Display', Georgia, 'Times New Roman', serif;}
[data-testid="stImage"] img {max-width:100%; height:auto;}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display:none;}

/* ---------- sidebar merah marun, menu berkelompok ---------- */
section[data-testid="stSidebar"] {box-shadow:4px 0 24px rgba(58,10,21,.35);
  background:radial-gradient(circle at 20% 100%, rgba(200,150,46,.18), transparent 320px),
             linear-gradient(180deg,#6A1627 0%,#4A0F1C 55%,#2E0710 100%);}
section[data-testid="stSidebar"] * {color:#FFFFFF;}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:1rem;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.15rem;}
section[data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.22); margin:.8rem 0;}
section[data-testid="stSidebar"] .stButton button {
  justify-content:flex-start; padding:.6rem 1rem; min-height:2.9rem; font-weight:500;
  border-radius:12px; border:none; box-shadow:none;}
section[data-testid="stSidebar"] .stButton button p {font-size:1.02rem;}
section[data-testid="stSidebar"] .stButton button[kind="secondary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {background:transparent;}
section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {background:rgba(255,255,255,.12);}
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {background:#FFFFFF; font-weight:700;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] *,
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] * {color:#7B1C2E !important;}
/* logo + nama aplikasi dinaikkan sebaris dengan tombol panah tutup sidebar (kanan atas) */
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0; margin-top:-68px;}
.brand {display:flex; gap:14px; align-items:center; margin-bottom:1.1rem; padding:0 3rem 1.1rem 0; min-height:58px;
  border-bottom:1px solid rgba(244,210,122,.25);}
.brand-logo {width:58px; height:58px; border-radius:50%; flex:none; box-shadow:0 0 0 2px rgba(244,210,122,.45),
  0 6px 16px rgba(0,0,0,.3);}
.brand b {font-family:'Playfair Display', Georgia, serif; font-size:1.1rem; white-space:nowrap; font-weight:700; letter-spacing:.01em;}
.brand span {font-size:.85rem; color:#F4D27A !important;}
.side-label {font-size:.7rem; font-weight:800; letter-spacing:.08em; opacity:.8; margin:0; padding:.9rem 0 .9rem .2rem; line-height:1;}
/* kelompok menu yang bisa dilipat: nama kelompok + panah kecil */
section[data-testid="stSidebar"] [data-testid="stExpander"] details {border:none; background:transparent; border-radius:0;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {padding:.75rem .2rem .35rem .2rem;
  justify-content:flex-start; gap:.3rem; width:fit-content;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary > span {flex:none; width:auto;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {font-size:.8rem; font-weight:800;
  letter-spacing:.1em; color:#F4D27A !important;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {color:#F4D27A !important;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {width:1rem; height:1rem; opacity:.85;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover p,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover svg {opacity:1; color:#FFFFFF; fill:#FFFFFF;}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {padding:0 0 .2rem 0;}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {gap:.15rem;}
.side-card {border:1px solid rgba(244,210,122,.3); background:rgba(255,255,255,.06); border-radius:14px;
  padding:1rem 1.15rem; font-size:.92rem; line-height:1.6;}
.side-card small {opacity:.75;} .side-card b {font-size:1.1rem; color:#F4D27A !important;}

/* ---------- header: pita marun penuh selebar halaman, garis emas di bawahnya ---------- */
/* margin negatif menghapus padding .block-container agar pita menempel ke tepi atas, kiri, dan kanan.
   padding atas besar memberi ruang untuk tombol panah sidebar dan toolbar Streamlit di atas pita. */
.tb {container-type:inline-size; container-name:pita; position:relative; overflow:hidden;
  margin:-4.6rem calc(-1 * clamp(1rem, 3vw, 3rem)) 1.6rem; padding:4.2rem clamp(1rem, 3vw, 3rem) 1.4rem;
  border-bottom:3px solid #C8962E; box-shadow:0 8px 24px rgba(74,15,28,.18);
  background:radial-gradient(circle at 100% 0%, rgba(244,210,122,.18), transparent 320px),
             linear-gradient(100deg,#4A0F1C 0%,#6E1628 55%,#7E1A2F 100%);}
.topbar {display:flex; justify-content:space-between; align-items:center; gap:1.5rem; position:relative;}
.topbar > div:first-child {flex:1 1 auto; min-width:0;}
.topbar h2 {margin:0; padding:0; font-family:'Playfair Display', Georgia, serif; font-size:2.2rem; font-weight:700;
  color:#FFFFFF; line-height:1.15;}
.topbar p {margin:.3rem 0 0 0; color:rgba(255,255,255,.88); font-size:1rem;}
.topbar .kanan {flex:none; display:flex; align-items:center; gap:.75rem; color:#FFFFFF; font-size:.88rem;
  border:1px solid rgba(244,210,122,.55); background:rgba(255,255,255,.06); border-radius:999px;
  padding:.5rem 1.3rem .5rem .55rem;}
.topbar .kanan img {width:44px; height:44px; border-radius:50%; flex:none; box-shadow:0 0 0 2px rgba(244,210,122,.5);}
.topbar .kanan b {font-size:.95rem; display:block;}
.topbar .kanan span {color:#F4D27A;}
@container pita (max-width: 760px) {
  .tb .topbar {flex-direction:column; align-items:flex-start; gap:.8rem;}
  .tb .topbar h2 {font-size:1.6rem;}
}
/* tombol panah tutup sidebar (di dalam sidebar gelap).
   Logo + nama aplikasi dinaikkan sebaris dengan tombol ini, jadi tombol harus berada di lapisan paling atas
   dan kotak .brand tidak boleh menangkap klik; tanpa ini klik jatuh ke logo dan sidebar tidak bisa ditutup. */
[data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"] {position:relative; z-index:20;}
.brand {pointer-events:none;}
[data-testid="stSidebarCollapseButton"] {display:block !important; visibility:visible !important;}
[data-testid="stSidebarCollapseButton"] button {
  background:rgba(255,255,255,.12); border:1px solid rgba(244,210,122,.45); border-radius:10px;
  width:2.3rem; height:2.3rem; display:flex; align-items:center; justify-content:center; transition:background .15s;}
[data-testid="stSidebarCollapseButton"] button:hover {background:rgba(255,255,255,.25);}
[data-testid="stSidebarCollapseButton"] button * {color:#FFFFFF !important;}
/* tombol panah buka sidebar (di atas latar krem) */
[data-testid="stSidebarCollapsedControl"] button {
  background:#6E1628; border:1px solid rgba(244,210,122,.7); border-radius:10px; width:2.3rem; height:2.3rem;
  display:flex; align-items:center; justify-content:center; box-shadow:0 4px 12px rgba(74,15,28,.25);}
[data-testid="stSidebarCollapsedControl"] button:hover {background:#8A1F35;}
[data-testid="stSidebarCollapsedControl"] button * {color:#FFFFFF !important;}
/* tombol "Halaman pembuka": melayang di kiri atas, di sebelah tombol panah sidebar */
.st-key-ke_pembuka {position:fixed; top:var(--pembuka-top, 1.5rem); left:4.6rem; z-index:1000001; width:auto !important;}
.st-key-ke_pembuka button {background:#6E1628; border:1px solid rgba(244,210,122,.7); border-radius:10px;
  min-height:2.3rem; height:2.3rem; padding:0 .85rem; box-shadow:0 4px 12px rgba(74,15,28,.25);}
.st-key-ke_pembuka button:hover {background:#8A1F35; border-color:#F4D27A;}
.st-key-ke_pembuka button, .st-key-ke_pembuka button * {color:#FFFFFF !important; font-size:.85rem;}
/* saat sidebar terbuka, tombol ini disembunyikan (di sidebar sudah ada tombol yang sama) */
body:has(section[data-testid="stSidebar"][aria-expanded="true"]) .st-key-ke_pembuka {display:none;}

/* ---------- kartu (container dengan penanda .card-marker) ---------- */
""" + _sel("") + """ {border:1px solid #EAD7CC; border-radius:18px; padding:1.2rem 1.35rem;
  background:rgba(255,251,247,.90); box-shadow:0 6px 20px rgba(94,18,34,.07);}
""" + CSS_KARTU + """
[data-testid="stElementContainer"]:has(.card-marker) {display:none;}

/* kotak "Cara memakai halaman ini": merah marun agar mudah terlihat */
[data-testid="stElementContainer"]:has(.petunjuk-marker) {display:none;}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] details {
  border:1px solid #7B1C2E; border-radius:10px; overflow:hidden; background:#FFFFFF;
  box-shadow:0 4px 14px rgba(94,18,34,.15);}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] summary {
  background:#7B1C2E;}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] summary:hover {
  background:#951F36;}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] summary,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] summary * {
  color:#FFFFFF !important; font-weight:700;}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .petunjuk-marker) > [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  padding-top:.9rem;}
/* kolom yang berisi kartu turun ke baris baru bila layar sempit (tidak berdesakan) */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .card-marker) {flex-wrap:wrap; row-gap:1rem;}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has(.card-marker) {min-width:min(100%, 300px);}
.card-title {font-family:'Playfair Display', Georgia, serif; font-weight:700; font-size:1.3rem; color:#2B1218; margin:0 0 .2rem 0;}
.card-sub {color:#7A5A61; font-size:.84rem; margin:0 0 .6rem 0;}

/* ---------- hero ---------- */
.hero {position:relative; overflow:hidden; border-radius:22px; padding:2.2rem clamp(1.3rem, 3vw, 2.6rem) 2rem;
  margin-bottom:1.4rem; color:#FFFFFF; box-shadow:0 14px 34px rgba(58,10,21,.28); border:1px solid rgba(244,210,122,.25);
  background:linear-gradient(90deg, #2A060E 0%, rgba(42,6,14,.94) 34%, rgba(58,10,21,.55) 62%, rgba(58,10,21,.05) 100%),
             url("__LATAR__") right center/cover no-repeat, #4A0F1C;}
.hero-label, .hero small {display:inline-block; font-size:.72rem; font-weight:800; letter-spacing:.14em; color:#F4D27A;
  border:1px solid rgba(244,210,122,.5); border-radius:999px; padding:.35rem .9rem; margin-bottom:1rem;}
.hero h1 {font-family:'Playfair Display', Georgia, serif; color:#FFFFFF; font-size:clamp(1.7rem, 3.1vw, 2.9rem);
  font-weight:700; line-height:1.18; margin:0 0 .8rem 0; padding:0; max-width:880px;}
.hero h1 em {font-style:normal; color:#F4D27A;}
.hero p {margin:0 0 1.4rem 0; color:rgba(255,255,255,.88); max-width:680px; font-size:1.05rem; line-height:1.65;}
.hero-angka {display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:.9rem; max-width:740px;}
.hero-angka div {background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); border-radius:14px;
  padding:.85rem 1rem; backdrop-filter:blur(4px);}
.hero-angka b {display:block; font-size:1.9rem; font-weight:800; color:#F4D27A; line-height:1.15;}
.hero-angka span {font-size:.86rem; color:rgba(255,255,255,.78);}
.hero-ket {position:absolute; right:1.6rem; bottom:1rem; font-size:.74rem; color:#F4D27A; opacity:.9;}
.chip {display:inline-block; background:rgba(255,255,255,.1); border:1px solid rgba(244,210,122,.45); color:#FFFFFF;
  font-size:.76rem; font-weight:700; padding:3px 10px; border-radius:999px; margin:0 .35rem .35rem 0;}

/* ---------- kartu angka ---------- */
.stat {border:1px solid #EAD7CC; border-radius:20px; padding:1.4rem 1.6rem 1.5rem; height:calc(100% - .9rem); margin-bottom:.9rem;
  background:rgba(255,251,247,.90); box-shadow:0 6px 20px rgba(94,18,34,.07);}
.stat-top {display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem;}
.stat-label {color:#5A3A41; font-size:1rem; font-weight:600; padding-top:.2rem;}
.stat-icon {width:54px; height:54px; border-radius:14px; background:#7B1C2E; display:flex; align-items:center; justify-content:center; flex:none;}
.stat-value {font-size:2.5rem; font-weight:800; color:#1F1114; margin:.4rem 0 .1rem 0; line-height:1.1;}
.stat-value.kecil {font-size:1.6rem; padding:.5rem 0 .3rem 0;}
.stat-sub {color:#6B4A51; font-size:.92rem; margin:.2rem 0 .8rem 0;}
.bar {height:8px; background:rgba(123,28,46,.10); border-radius:999px; overflow:hidden;}
.bar div {height:100%; border-radius:999px; background:#7B1C2E;}
[data-testid="stHorizontalBlock"]:has(.stat) {flex-wrap:wrap; row-gap:1rem;}
[data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="column"],
[data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="stColumn"] {min-width:210px;}

/* ---------- kotak angka kecil ---------- */
.minis {display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:.8rem; margin:.4rem 0 1rem 0;}
.mini {background:#F8EEE8; border:1px solid #EAD7CC; border-radius:10px; padding:.75rem .95rem;}
.mini span {display:block; color:#4A2A31; font-size:.82rem;}
.mini b {display:block; color:#7B1C2E; font-size:1.65rem; font-weight:800; line-height:1.2;}
.mini i {font-style:normal; font-size:.74rem; background:rgba(123,28,46,.08); color:#7B1C2E; border-radius:4px; padding:1px 6px;}

/* ---------- daftar batang (peringkat) ---------- */
.bl-row {display:grid; grid-template-columns:minmax(120px, 1.3fr) 2fr 52px; gap:.7rem; align-items:center; padding:.28rem 0;}
.bl-lab {font-size:.88rem; color:#2B1218;} .bl-lab small {color:#8A6A71; font-size:.72rem;}
.bl-bar {height:9px; background:rgba(0,0,0,.07); border-radius:3px; overflow:hidden;}
.bl-bar div {height:100%; border-radius:3px;}
.bl-val {text-align:right; font-weight:700; font-size:.86rem; color:#2B1218;}
.legend {font-size:.78rem; color:#7A5A61; margin:.5rem 0 1rem 0;}
.legend span {display:inline-block; width:9px; height:9px; border-radius:2px; margin:0 .25rem 0 .6rem;}

/* ---------- langkah cara kerja ---------- */
.steps {display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:.8rem; margin-bottom:1rem;}
.step {border:1px solid #EAD7CC; border-radius:14px; padding:1rem 1.05rem; background:#F8EEE8;}
.step b {display:flex; align-items:center; justify-content:center; width:34px; height:34px; border-radius:50%;
  background:#7B1C2E; color:#FFFFFF; font-size:1rem; font-weight:800; margin-bottom:.5rem;}
.step strong {display:block; color:#5E1222; margin:.2rem 0 .3rem 0;}
.step p {margin:0; color:#5A3A41; font-size:.82rem; line-height:1.5;}

/* ---------- kartu model ---------- */
.models {display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:.8rem; margin-bottom:1rem;}
.mcard {border:1px solid #EAD7CC; border-radius:14px; padding:1rem 1.1rem; background:#F8EEE8;}
.mcard h4 {margin:0 0 .4rem 0; padding:0; font-size:1.05rem; color:#7B1C2E;}
.mcard ul {margin:0 0 .5rem 1rem; padding:0; font-size:.86rem; color:#3B2228;}
.mcard p {margin:0; font-size:.8rem; color:#7A5A61;}

.badge {display:inline-block; padding:2px 10px; border-radius:999px; color:#fff; font-size:.78rem; font-weight:600;}
.small {color:#6B4A51; font-size:.82rem;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {color:#7B1C2E;}
.stTabs [data-baseweb="tab-highlight"] {background:#7B1C2E;}
h3.judul {font-size:1.45rem; font-weight:800; color:#2B1218; margin:1.2rem 0 .3rem 0; padding:0 0 .4rem 0;
  border-bottom:2px solid rgba(123,28,46,.25);}

@media (max-width: 900px) {
  .stat-value {font-size:2rem;}
  .hero {background:linear-gradient(90deg, rgba(42,6,14,.95), rgba(42,6,14,.8)), url("__LATAR__") right center/cover, #4A0F1C;}
  .hero-ket {display:none;}
}
@media (max-width: 640px) {
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
  .bl-row {grid-template-columns:1fr 1fr 46px;}
}
</style>
""").replace("__MOTIF__", MOTIF_URI).replace("__LATAR__", LATAR_URI), unsafe_allow_html=True)


# ---------------------------------------------------------------- format angka
def pct(v, d=1):
    """0,812 -> '81,2%'"""
    return f"{v * 100:.{d}f}%".replace(".", ",")


def num(n):
    """5824 -> '5.824'"""
    return f"{int(n):,}".replace(",", ".")


def kom(v, d=1):
    """81.16 -> '81,2'"""
    return f"{v:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- model dan data
SEED_TAG = {42: "", 7: "seed7", 123: "seed123"}
BEST = json.loads((OUT / "best_run.json").read_text())
NAMA_TERBAIK = f"{MODEL_LABELS[BEST['model']]} Skenario {list(SCENARIOS).index(BEST['scenario']) + 1}"


@st.cache_data
def ringkasan():
    """Rata-rata 3 seed untuk 9 kombinasi (sama dengan Tabel IX artikel)."""
    r = pd.read_csv(OUT / "extra" / "seed_summary.csv")
    r["Kode"] = r["Model"] + " · " + r["Skenario"].map(SKEN_PENDEK)
    return r


@st.cache_data
def baca_split():
    return pd.read_csv(DATA_DIR / "split_summary.csv").set_index("split")


@st.cache_data
def pilihan_model():
    """Kombinasi model x skenario yang filenya tersedia. Untuk tiap kombinasi dipakai seed dengan macro F1
    validasi tertinggi (cara yang sama dengan pemilihan proposed model); data uji tidak dipakai memilih."""
    runs = pd.read_csv(OUT / "extra" / "seed_runs.csv")
    ring = ringkasan().set_index(["Skenario", "Model"])
    sk_key = {v: k for k, v in SCENARIO_LABELS.items()}
    md_key = {v: k for k, v in MODEL_LABELS.items()}
    hasil = {}
    for (sk, md), g in runs.groupby(["Skenario", "Model"]):
        scen, arch = sk_key[sk], md_key[md]
        seed = int(g.loc[g["Val Macro F1"].idxmax(), "seed"])
        d = run_dir(scen, arch, SEED_TAG[seed])
        if (d / "best.pt").exists() and (d / "gallery.npz").exists():
            r = ring.loc[(sk, md)]
            hasil[(scen, arch)] = {"tag": SEED_TAG[seed], "seed": seed, "val": r["Val Macro F1 mean"],
                                   "f1": r["Macro F1 mean"], "map": r["mAP mean"]}
    if (BEST["scenario"], BEST["model"]) not in hasil:          # cadangan: minimal model terbaik tersedia
        hasil[(BEST["scenario"], BEST["model"])] = {"tag": BEST.get("tag", ""), "seed": BEST.get("seed"),
                                                     "val": np.nan, "f1": np.nan, "map": np.nan}
    return hasil


def seed_terpilih(scen, arch):
    """Tag dan seed run yang dipakai aplikasi untuk satu kombinasi (seed dengan F1 validasi tertinggi)."""
    runs = pd.read_csv(OUT / "extra" / "seed_runs.csv")
    g = runs[(runs["Skenario"] == SCENARIO_LABELS[scen]) & (runs["Model"] == MODEL_LABELS[arch])]
    seed = int(g.loc[g["Val Macro F1"].idxmax(), "seed"])
    return SEED_TAG[seed], seed


@st.cache_data
def hasil_run(scen, arch, tag):
    """Confusion matrix, metrik per kelas, dan riwayat pelatihan satu run."""
    d = run_dir(scen, arch, tag)
    cm = pd.read_csv(d / "confusion_matrix.csv", index_col=0)
    per = pd.read_csv(d / "per_class.csv")
    hist = pd.read_csv(d / "history.csv")
    return cm, per, hist


@st.cache_data
def config_run(scen, arch, tag):
    """Pengaturan pelatihan yang tersimpan saat model dilatih (config.json)."""
    return json.loads((run_dir(scen, arch, tag) / "config.json").read_text())


@st.cache_data
def info_data():
    """Ringkasan pembersihan data yang disimpan oleh notebook 01."""
    return _INFO


@st.cache_resource
def info_arsitektur():
    """Jumlah parameter, panjang embedding, dan dropout dihitung langsung dari arsitektur model."""
    hasil = {}
    for arch_ in MODEL_LABELS:
        m = RetrievalNet(arch_, pretrained=False)
        hasil[MODEL_LABELS[arch_]] = {"param": sum(p.numel() for p in m.parameters()) / 1e6,
                                      "embed": m.head[-1].in_features, "dropout": m.head[0].p}
        del m
    return hasil


@st.cache_data
def info_seed():
    """Seed dan jumlah run pelatihan yang tercatat di seed_runs.csv."""
    runs = pd.read_csv(OUT / "extra" / "seed_runs.csv")
    return sorted(runs["seed"].unique().tolist(), key=lambda s: (s != 42, s)), len(runs)


@st.cache_data
def rentang_f1_kelas():
    """Rentang F1 per kelas dari run yang dipakai aplikasi (min, max) dalam persen."""
    per = []
    for (scen, arch_), cfg in pilihan_model().items():
        p = pd.read_csv(run_dir(scen, arch_, cfg["tag"]) / "per_class.csv").set_index("class")["f1"]
        per.append(p)
    df = pd.DataFrame(per) * 100
    return {c: (df[c].min(), df[c].max()) for c in CLASSES}


@st.cache_resource(max_entries=3)   # paling banyak 3 model di memori agar server gratis tidak kehabisan RAM
def load_system(scenario, arch, tag):
    d = run_dir(scenario, arch, tag)
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    model = RetrievalNet(arch, pretrained=False)
    # bobot dibaca ke CPU dulu agar tetap bisa dijalankan di server tanpa GPU
    model.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    g = np.load(d / "gallery.npz", allow_pickle=True)
    emb = g["emb"].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return model, device, emb, g["label"], g["cache_name"]


@st.cache_data
def contoh_uji(n=4):
    """Beberapa citra data uji per kelas (tidak ada di galeri) untuk demo tanpa unggah file."""
    df = pd.read_csv(DATA_DIR / "splits.csv")
    df = df[df["split"] == "test"]
    rows = []
    for c in CLASSES:
        for r in df[df["label"] == c].head(n).itertuples():
            # raw_path ditulis di Windows (pakai "\"); diganti "/" agar nama file juga benar di server Linux
            rows.append({"nama": Path(r.raw_path.replace("\\", "/")).name, "label": c, "cache_name": r.cache_name})
    return pd.DataFrame(rows)


# Versi online tidak memiliki data/cache (terlalu besar untuk GitHub); gambar diambil dari data/demo
# yang dibuat oleh notebook 03. Embedding tetap dari gallery.npz, jadi hasilnya sama.
DEMO_DIR = DATA_DIR / "demo"


def path_galeri(sub, name):
    p = CACHE_DIR / sub / name
    return p if p.exists() else DEMO_DIR / "galeri" / (Path(name).stem + ".jpg")


def path_contoh(name):
    p = CACHE_DIR / "original" / name
    return p if p.exists() else DEMO_DIR / "contoh" / name


def preprocess(pil_img, cache_sub):
    img = cv2.resize(np.array(pil_img.convert("L")), (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)
    if cache_sub == "clahe":
        img = CLAHE.apply(img)
    return Image.fromarray(img)


# ---------------------------------------------------------------- komponen tampilan
def card(parent=None, warna="white"):
    """Kartu berbingkai: container biasa yang diberi penanda untuk CSS (warna: rose, slate, gold, teal, white)."""
    c = (parent or st).container()
    c.markdown(f'<span class="card-marker t-{warna}"></span>', unsafe_allow_html=True)
    return c


def judul_kartu(judul, sub=None, parent=None):
    (parent or st).markdown(f'<div class="card-title">{judul}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else ""),
                            unsafe_allow_html=True)


def figur(path, caption=None):
    """Gambar figur di tengah, lebar ±70% di layar lebar; di layar sempit kolom bertumpuk jadi selebar layar."""
    _, tengah, _ = st.columns([1, 5, 1])
    tengah.image(str(path), caption=caption, use_container_width=True)


def badge(c):
    return f'<span class="badge" style="background:{WARNA[c]}">{LABEL_ID[c]}</span>'


def tanggal():
    d = datetime.date.today()
    return f"{HARI[d.weekday()]}, {d.day} {BULAN[d.month - 1]} {d.year}"


def stat_card(label, value, sub, ikon, warna, persen, kecil=False):
    svg = (f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{IKON[ikon]}</svg>')
    # latar dan bingkai = warna kartu yang dibuat transparan (akhiran hex 12 ≈ 7%, 40 ≈ 25%)
    # semua kartu angka satu warna (marun); parameter warna dibiarkan agar pemanggil lama tetap jalan
    return (f'<div class="stat"><div class="stat-top"><div class="stat-label">{label}</div>'
            f'<div class="stat-icon">{svg}</div></div>'
            f'<div class="stat-value{" kecil" if kecil else ""}">{value}</div><div class="stat-sub">{sub}</div>'
            f'<div class="bar"><div style="width:{persen:.1f}%"></div></div></div>')


def baris_kartu(kartu, kolom=4):
    for start in range(0, len(kartu), kolom):
        cols = st.columns(kolom)
        for col, k in zip(cols, kartu[start:start + kolom]):
            col.markdown(stat_card(*k), unsafe_allow_html=True)
    st.write("")


def minis(items):
    """Kotak angka kecil: daftar (label, nilai, catatan)."""
    html = "".join(f'<div class="mini"><span>{a}</span><b>{b}</b>' + (f"<i>{c}</i>" if c else "") + "</div>"
                   for a, b, c in items)
    st.markdown(f'<div class="minis">{html}</div>', unsafe_allow_html=True)


def barlist(rows, parent=None):
    """Daftar batang horizontal: (label, keterangan kecil, nilai 0-1, warna)."""
    html = "".join(f'<div class="bl-row"><div class="bl-lab">{lab} <small>[{tag}]</small></div>'
                   f'<div class="bl-bar"><div style="width:{v * 100:.1f}%;background:{w}"></div></div>'
                   f'<div class="bl-val">{pct(v)}</div></div>' for lab, tag, v, w in rows)
    (parent or st).markdown(html, unsafe_allow_html=True)


def legenda(pasangan, awal="Warna batang:"):
    isi = "".join(f'<span style="background:{w}"></span>{n}' for n, w in pasangan)
    return f'<div class="legend">{awal}{isi}</div>'


def topbar(judul, sub):
    st.markdown(f"""<div class="tb"><div class="topbar"><div><h2>{judul}</h2><p>{sub}</p></div>
<div class="kanan"><img src="{LOGO_URI}" alt=""><div><b>Informatika · Universitas Muhammadiyah Malang</b>
<span>{tanggal()}</span></div></div></div></div>""",
                unsafe_allow_html=True)
    # tombol kembali ke halaman pembuka; posisinya diatur CSS (.st-key-ke_pembuka) di kiri atas
    if st.button("Halaman pembuka", key="ke_pembuka", icon=":material/arrow_back:"):
        st.session_state.masuk = False
        st.rerun()


def gaya(ch, tinggi=300):
    """Gaya seragam untuk grafik Altair."""
    return (ch.properties(height=tinggi, background="transparent", padding={"left": 12, "right": 8, "top": 5, "bottom": 5})
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#5A3A41", titleColor="#5A3A41", gridColor="#EBDADD", domainColor="#D9C3C8",
                            labelFontSize=11, titleFontSize=11)
            .configure_legend(labelColor="#3B2228", titleColor="#3B2228", orient="top", labelFontSize=11))


# ---------------------------------------------------------------- model aktif
# Model aktif disimpan di session_state biasa (bukan kunci widget), supaya tetap tersimpan saat pindah halaman
# dan kotak pilihan selalu menampilkan model yang benar-benar dipakai.
TERSEDIA = pilihan_model()
st.session_state.setdefault("pilih_model", BEST["model"])
st.session_state.setdefault("pilih_skenario", BEST["scenario"])
if (st.session_state.pilih_skenario, st.session_state.pilih_model) not in TERSEDIA:
    st.session_state.pilih_model, st.session_state.pilih_skenario = BEST["model"], BEST["scenario"]
scenario, arch = st.session_state.pilih_skenario, st.session_state.pilih_model


def ganti_model():
    """Dipanggil saat kotak pilihan berubah: salin pilihan widget ke model aktif."""
    st.session_state.pilih_model = st.session_state.sb_model
    st.session_state.pilih_skenario = st.session_state.sb_skenario


def petunjuk(isi):
    """Kotak lipat 'Cara memakai halaman ini' di bawah judul setiap halaman."""
    c = st.container()
    c.markdown('<span class="petunjuk-marker"></span>', unsafe_allow_html=True)   # penanda untuk warna merah (CSS)
    with c.expander("Cara memakai halaman ini", icon=":material/help:"):
        st.markdown(isi)


# ---------------------------------------------------------------- halaman pembuka
# Ditampilkan sekali di awal setiap sesi, sebelum model dimuat (jadi terbuka cepat).
IKON_PEMBUKA = {
    "cari": '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "banyak": IKON["image"],
    "umpan": IKON["refresh"],
}


def halaman_pembuka():
    s = baca_split()
    ring = ringkasan()
    top = ring.loc[ring["Macro F1 mean"].idxmax()]
    st.markdown("""<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
[data-testid="stAppViewContainer"] {background:url("__MOTIF__") 0 0/120px 120px, linear-gradient(160deg,#FBF4F0,#F3E4E0);}
[data-testid="stHeader"] button, [data-testid="stHeader"] svg, [data-testid="stHeader"] span {color:#7B1C2E !important;}
.block-container {padding:0 !important; max-width:100% !important;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {gap:0;}
[data-testid="stHorizontalBlock"]:has(.pb-kiri) {gap:0;}
/* kolom kanan: isi di tengah secara vertikal */
[data-testid="stHorizontalBlock"]:has(.pb-kiri) > [data-testid="stColumn"]:nth-child(2) {
  box-sizing:border-box; padding:3rem clamp(1.5rem, 6vw, 6rem);}
[data-testid="stHorizontalBlock"]:has(.pb-kiri) > [data-testid="stColumn"]:nth-child(2) > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {
  min-height:calc(100vh - 6rem); justify-content:center; gap:.9rem;}
[data-testid="stHorizontalBlock"]:has(.pb-kiri) .stButton button {min-height:3rem; border-radius:12px; font-weight:700; font-size:1rem;}

/* panel kiri */
.pb-kiri {position:relative; overflow:hidden; min-height:100vh; box-sizing:border-box; color:#FFFFFF;
  display:flex; flex-direction:column; justify-content:space-between; padding:2.4rem clamp(1.5rem, 5vw, 4.5rem);
  background:
    linear-gradient(90deg, rgba(42,6,14,.96) 0%, rgba(42,6,14,.85) 45%, rgba(58,10,21,.35) 100%),
    url("__LATAR__") 70% center/cover no-repeat, #3A0A15;}
.pb-besar {position:absolute; right:-40px; bottom:-30px; width:300px; opacity:.07; transform:rotate(-12deg);
  animation:melayang 7s ease-in-out infinite;}
@keyframes melayang {0%,100% {transform:rotate(-12deg) translateY(0);} 50% {transform:rotate(-9deg) translateY(-14px);}}
.pb-merek {display:flex; align-items:center; gap:.8rem; position:relative; z-index:1;}
.pb-merek img {width:48px; height:48px; border-radius:12px; box-shadow:0 6px 18px rgba(0,0,0,.25);}
.pb-merek b {font-family:'Playfair Display', Georgia, serif; font-size:1.2rem; display:block;} .pb-merek span {font-size:.8rem; opacity:.8;}
.pb-isi {position:relative; z-index:1; max-width:620px; padding:2.5rem 0;}
.pb-label {display:inline-block; font-size:.72rem; font-weight:800; letter-spacing:.14em; color:#F4D27A;
  border:1px solid rgba(244,210,122,.45); border-radius:999px; padding:.3rem .8rem; margin-bottom:1.1rem;}
.pb-isi h1 {font-family:'Playfair Display', Georgia, serif; color:#FFFFFF; font-size:clamp(1.7rem, 2.5vw, 2.45rem); font-weight:700; line-height:1.18; margin:0 0 .8rem 0; padding:0;}
.pb-isi h1 em {font-style:normal; color:#F4D27A;}
.pb-isi p {color:rgba(255,255,255,.85); font-size:1.02rem; line-height:1.65; margin:0 0 1.6rem 0;}
.pb-angka {display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:.8rem; max-width:560px;}
.pb-angka div {background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.16); border-radius:14px;
  padding:.85rem 1rem; backdrop-filter:blur(4px);}
.pb-angka b {display:block; font-size:1.55rem; font-weight:800; color:#FFFFFF; line-height:1.15;}
.pb-angka span {font-size:.76rem; color:rgba(255,255,255,.75);}
.pb-kaki {position:relative; z-index:1; font-size:.78rem; opacity:.7;}

/* panel kanan */
.pb-kanan-logo {width:64px; height:64px; border-radius:16px; box-shadow:0 10px 24px rgba(123,28,46,.25);}
.pb-kanan h2 {font-family:'Playfair Display', Georgia, serif; font-size:2.2rem; font-weight:700; color:#2B1218; margin:1rem 0 .3rem 0; padding:0;}
.pb-kanan > p {color:#7A5A61; margin:0 0 1.4rem 0; line-height:1.6;}
.pb-fitur {display:flex; gap:.9rem; align-items:flex-start; padding:.75rem .9rem; border-radius:12px;
  background:rgba(255,255,255,.75); border:1px solid #EBD3D3; margin-bottom:.6rem; box-shadow:0 4px 14px rgba(123,28,46,.06);}
.pb-fitur i {flex:none; width:38px; height:38px; border-radius:10px; background:#7B1C2E; display:flex;
  align-items:center; justify-content:center;}
.pb-fitur b {display:block; color:#2B1218; font-size:.95rem;} .pb-fitur span {color:#7A5A61; font-size:.83rem;}
.pb-catatan {color:#9A7A81; font-size:.78rem; text-align:center; margin:.2rem 0 0 0;}
@media (max-width: 640px) {
  .pb-kiri {min-height:auto;}
  [data-testid="stHeader"] button, [data-testid="stHeader"] svg, [data-testid="stHeader"] span {color:#FFFFFF !important;}
  [data-testid="stHorizontalBlock"]:has(.pb-kiri) > [data-testid="stColumn"]:nth-child(2) > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {min-height:auto;}
  .pb-angka b {font-size:1.2rem;}
}
</style>""".replace("__MOTIF__", MOTIF_URI).replace("__LATAR__", LATAR_URI), unsafe_allow_html=True)

    kiri, kanan = st.columns([1.15, 1], gap="small")
    kiri.markdown(f"""<div class="pb-kiri">
<div class="pb-merek"><img src="{LOGO_URI}" alt="logo"><div><b>X-Ray Pneumonia</b><span>Temu Kembali Citra Anak</span></div></div>
<div class="pb-isi">
<div class="pb-label">CONTENT-BASED IMAGE RETRIEVAL</div>
<h1>Temu Kembali Citra X-Ray Dada Berbasis Konten untuk Pendukung Diagnosis <em>Pneumonia Bakteri dan Virus pada Anak</em> Menggunakan Fine-Tuning CNN dan Relevance Feedback</h1>
<p>Cari kasus X-ray lama yang paling mirip beserta diagnosisnya sebagai pembanding bagi tenaga kesehatan.
Dibangun dengan fine-tuning CNN (MobileNetV2, EfficientNet-B0, DenseNet121) dan relevance feedback Rocchio.</p>
<div class="pb-angka">
<div><b>{num(s.loc['Total', 'Total'])}</b><span>X-ray dada anak</span></div>
<div><b>{len(TERSEDIA)}</b><span>model CNN siap pakai</span></div>
<div><b>{pct(top['Macro F1 mean'])}</b><span>macro F1 model terbaik</span></div>
</div></div>
<div class="pb-kaki">© 2026 Informatika · Universitas Muhammadiyah Malang · Final Project Temu Kembali Citra</div>
</div>""", unsafe_allow_html=True)

    def fitur(ikon, judul, isi):
        svg = (f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{IKON_PEMBUKA[ikon]}</svg>')
        return f'<div class="pb-fitur"><i>{svg}</i><div><b>{judul}</b><span>{isi}</span></div></div>'

    with kanan:
        st.markdown(f"""<div class="pb-kanan"><img class="pb-kanan-logo" src="{LOGO_URI}" alt="logo">
<h2>Selamat datang</h2>
<p>Unggah X-ray dada anak, lihat kasus yang paling mirip dari arsip {num(s.loc['train', 'Total'])} X-ray berlabel,
lalu perbaiki hasilnya dengan umpan balik Anda.</p>
{fitur("cari", "Cari kasus mirip", "Satu X-ray → 10 kasus termirip lengkap dengan diagnosisnya")}
{fitur("banyak", "Uji banyak foto", "Periksa hingga 30 X-ray sekaligus dan unduh hasilnya (CSV)")}
{fitur("umpan", "Umpan balik Rocchio", "Tandai hasil yang cocok, pencarian diperbaiki otomatis")}
</div>""", unsafe_allow_html=True)
        if st.button("Masuk ke Dashboard", icon=":material/arrow_forward:", type="primary", use_container_width=True,
                     key="pb_masuk"):
            st.session_state.update(masuk=True, page="dashboard")
            st.rerun()
        if st.button("Langsung cari kasus mirip", icon=":material/image_search:", use_container_width=True,
                     key="pb_cari"):
            st.session_state.update(masuk=True, page="cari")
            st.rerun()
        st.markdown('<p class="pb-catatan">Alat bantu pembanding kasus, bukan pengganti diagnosis dokter.</p>',
                    unsafe_allow_html=True)


if not st.session_state.get("masuk", False):
    halaman_pembuka()
    st.stop()


CFG = TERSEDIA[(scenario, arch)]
model, device, g_emb, g_lab, g_names = load_system(scenario, arch, CFG["tag"])
cache_sub, _ = SCENARIOS[scenario]
IS_BEST = (scenario, arch) == (BEST["scenario"], BEST["model"])
RING = ringkasan()
TERBAIK = RING[(RING["Model"] == MODEL_LABELS[BEST["model"]]) & (RING["Skenario"] == SCENARIO_LABELS[BEST["scenario"]])].iloc[0]


def pilih_model_ui():
    """Kotak pilihan model + skenario (dipakai di halaman Cari dan Uji banyak foto)."""
    arch_ops = sorted({a for _, a in TERSEDIA}, key=list(MODEL_LABELS).index)
    scen_ops = sorted({s for s, _ in TERSEDIA}, key=list(SCENARIO_LABELS).index)
    st.selectbox("Model CNN", arch_ops, index=arch_ops.index(arch), key="sb_model", on_change=ganti_model,
                 format_func=lambda a: MODEL_LABELS[a] + ("  ⭐ terbaik" if a == BEST["model"] else ""))
    st.selectbox("Skenario", scen_ops, index=scen_ops.index(scenario), key="sb_skenario", on_change=ganti_model,
                 format_func=lambda s: SCENARIO_LABELS[s] + ("  ⭐ terbaik" if s == BEST["scenario"] else ""))
    if (st.session_state.sb_skenario, st.session_state.sb_model) not in TERSEDIA:
        st.warning("File model untuk kombinasi ini tidak tersedia. Dipakai model terbaik.")
    elif not np.isnan(CFG["f1"]):
        st.caption(f"{MODEL_LABELS[arch]} · macro F1 uji {pct(CFG['f1'])} · mAP {pct(CFG['map'])} · rata-rata 3 seed"
                   + (" · ⭐ model terbaik" if IS_BEST else ""))


# ---------------------------------------------------------------- menu samping
MENU = [
    ("UTAMA", [("dashboard", "Dashboard", ":material/home:")]),
    ("PENGUJIAN", [("cari", "Cari kasus mirip", ":material/image_search:"),
                   ("batch", "Uji banyak foto", ":material/photo_library:")]),
    ("MODEL", [("model", "Model yang dipakai", ":material/model_training:"),
               ("performa", "Performa model", ":material/leaderboard:"),
               ("skenario", "Perbandingan skenario", ":material/compare:"),
               ("umpan", "Umpan balik", ":material/autorenew:")]),
    ("DATA", [("dataset", "Dataset & proses", ":material/dataset:")]),
    ("BANTUAN", [("panduan", "Panduan penggunaan", ":material/menu_book:"),
                 ("tentang", "Tentang sistem", ":material/info:")]),
]
HALAMAN_ADA = {k for _, isi in MENU for k, _, _ in isi}
st.session_state.setdefault("page", "dashboard")
if st.session_state.page not in HALAMAN_ADA:          # nama halaman lama (mis. "beranda") diarahkan ke Dashboard
    st.session_state.page = "dashboard"


def pindah(page):
    st.session_state.page = page
    st.rerun()


with st.sidebar:
    st.markdown(f"""<div class="brand"><img class="brand-logo" src="{LOGO_URI}" alt="logo">
<div><b>X-Ray Pneumonia</b><br><span>Temu Kembali Citra Anak</span></div></div>""", unsafe_allow_html=True)
    for grup, isi in MENU:
        # tiap kelompok menu bisa dilipat lewat tanda panah di samping namanya
        with st.expander(grup, expanded=True):
            for key, label, icon in isi:
                if st.button(label, key=f"menu_{key}", icon=icon, use_container_width=True,
                             type="primary" if st.session_state.page == key else "secondary"):
                    pindah(key)
    st.divider()
    if st.button("Kembali ke halaman pembuka", key="menu_pembuka", icon=":material/arrow_back:", use_container_width=True):
        st.session_state.masuk = False
        st.rerun()
    st.markdown(f"""<div class="side-card"><small>Model aktif</small><br><b>{MODEL_LABELS[arch]}</b><br>
{SCENARIO_LABELS[scenario]}<br><small>Arsip: {num(len(g_lab))} X-ray berlabel</small></div>
<p style="font-size:.76rem;opacity:.8;margin:.8rem 0 0 0">Alat bantu pembanding kasus, bukan pengganti diagnosis dokter.</p>""",
                unsafe_allow_html=True)


# ================================================================ halaman: dashboard
def halaman_dashboard():
    topbar("Dashboard", "Gambaran umum dataset, model, dan performa temu kembali X-ray dada anak")
    petunjuk("""Halaman ini hanya berisi **ringkasan**; tidak ada yang perlu diisi.
- **Kartu baris atas**: jumlah X-ray di dataset dan pembagiannya per kelas.
- **Kartu baris bawah**: ukuran arsip pencarian, jumlah model yang dilatih, model terbaik, dan *macro F1* uji
  model terbaik (rata-rata 3 seed).
- **Pembagian data** dan **Peringkat 9 model** di bawahnya, lalu **Cara kerja sistem** dalam 5 langkah.
- Klik tombol **Lihat …** pada tiap kotak untuk membuka halaman yang lebih rinci.""")
    s = baca_split()
    st.markdown(f"""<div class="hero"><div class="hero-label">CONTENT-BASED IMAGE RETRIEVAL · PNEUMONIA ANAK</div>
<h1>Temukan kasus X-ray dada anak yang paling mirip: <em>normal</em>, <em>pneumonia bakteri</em>, atau <em>pneumonia virus</em></h1>
<p>Sistem ini mencari X-ray lama yang paling mirip dengan X-ray yang diperiksa, lengkap dengan diagnosisnya, sebagai
pembanding bagi tenaga kesehatan. Tersedia {len(TERSEDIA)} model CNN hasil <i>fine-tuning</i> dari bobot ImageNet,
dan hasil pencarian dapat diperbaiki dengan umpan balik Rocchio.</p>
<div class="hero-angka">
<div><b>{num(s.loc['Total', 'Total'])}</b><span>X-ray dada anak</span></div>
<div><b>{len(TERSEDIA)}</b><span>model CNN siap pakai</span></div>
<div><b>{pct(TERBAIK['Macro F1 mean'])}</b><span>macro F1 model terbaik</span></div>
<div><b>{pct(TERBAIK['mAP mean'])}</b><span>mAP temu kembali</span></div>
</div>
<div class="hero-ket">Ilustrasi: X-ray dada · area pneumonia</div>
</div>""", unsafe_allow_html=True)

    t = s.loc["Total"]
    tot = t["Total"]
    terbaik = MODEL_LABELS[BEST["model"]]
    seeds, n_runs = info_seed()
    ars = info_arsitektur()
    baris_kartu([
        ("Total X-ray", num(tot), "dataset Kermany dkk. (2018)", "image", MARUN, 100),
        ("Normal", num(t["Normal"]), f"{kom(t['Normal'] / tot * 100)}% dari total", "shield", WARNA["Normal"],
         t["Normal"] / tot * 100),
        ("Pneumonia Bakteri", num(t["Bacteria"]), f"{kom(t['Bacteria'] / tot * 100)}% dari total", "alert",
         WARNA["Bacteria"], t["Bacteria"] / tot * 100),
        ("Pneumonia Virus", num(t["Virus"]), f"{kom(t['Virus'] / tot * 100)}% dari total", "dot", WARNA["Virus"],
         t["Virus"] / tot * 100),
        ("Arsip pencarian", num(s.loc["train", "Total"]), f"data latih · {num(s.loc['train', 'Pasien'])} pasien",
         "archive", "#C8962E", s.loc["train", "Total"] / tot * 100),
        ("Model dilatih", num(n_runs), f"{RING['Model'].nunique()} CNN × {RING['Skenario'].nunique()} skenario × "
         f"{len(seeds)} seed", "layers", "#475569", 100),
        ("Model terbaik", terbaik, f"{SKEN_PENDEK[TERBAIK['Skenario']]} · F1 validasi {pct(TERBAIK['Val Macro F1 mean'])}",
         "trophy", "#BE4B62", TERBAIK["Val Macro F1 mean"] * 100, True),
        ("Macro F1 uji terbaik", pct(TERBAIK["Macro F1 mean"]),
         f"mAP {pct(TERBAIK['mAP mean'])} · {num(s.loc['test', 'Total'])} citra uji", "target", "#0F766E",
         TERBAIK["Macro F1 mean"] * 100),
    ])

    kiri, kanan = st.columns([1, 1.15], gap="medium")
    with card(kiri, "slate"):
        judul_kartu("Pembagian data", "Dibagi per pasien 70/15/15, sehingga foto dari anak yang sama hanya ada di satu bagian")
        bagian = pd.DataFrame({"Bagian": ["Latih (arsip)", "Validasi", "Uji"],
                               "Jumlah": [s.loc[k, "Total"] for k in ("train", "val", "test")],
                               "Pasien": [s.loc[k, "Pasien"] for k in ("train", "val", "test")]})
        warna_bag = [MARUN, "#C8962E", "#475569"]
        a, b = st.columns([1, 1.1])
        donat = alt.Chart(bagian).mark_arc(innerRadius=62, outerRadius=105, stroke="#fff", strokeWidth=2).encode(
            theta="Jumlah:Q", color=alt.Color("Bagian:N", scale=alt.Scale(domain=list(bagian["Bagian"]), range=warna_bag),
                                              legend=None),
            tooltip=["Bagian", alt.Tooltip("Jumlah:Q", format=","), alt.Tooltip("Pasien:Q", format=",")])
        tengah = alt.Chart(pd.DataFrame({"t": [num(tot)]})).mark_text(fontSize=26, fontWeight="bold",
                                                                     color="#1F1114").encode(text="t:N")
        a.altair_chart(gaya(alt.layer(donat, tengah), 230), use_container_width=True, theme=None)
        b.markdown("<br>" + "".join(
            f'<div class="bl-row" style="grid-template-columns:1fr auto"><div class="bl-lab">'
            f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:{w};margin-right:6px"></span>'
            f'{r.Bagian}</div><div class="bl-val" style="text-align:right">{num(r.Jumlah)} · {kom(r.Jumlah / tot * 100)}%'
            f'<br><small style="font-weight:400;color:#8A6A71">{num(r.Pasien)} pasien</small></div></div>'
            for r, w in zip(bagian.itertuples(), warna_bag)), unsafe_allow_html=True)

    with card(kanan, "gold"):
        judul_kartu("Peringkat 9 model", "Macro F1 data uji, rata-rata 3 seed (3 CNN × 3 skenario)")
        urut = RING.sort_values("Macro F1 mean", ascending=False)
        barlist([(r["Model"], SKEN_PENDEK[r["Skenario"]], r["Macro F1 mean"], WARNA_MODEL[r["Model"]])
                 for _, r in urut.iterrows()])
        st.markdown(legenda([(m, WARNA_MODEL[m]) for m in URUT_MODEL]), unsafe_allow_html=True)

    st.write("")
    with card(warna="rose"):
        judul_kartu("Cara kerja sistem")
        langkah = [("#475569", "Input X-ray", "Unggah X-ray dada anak atau pilih contoh dari data uji."),
                   ("#C8962E", "Pra-proses", "Diubah ke abu-abu 256×256, lalu 224×224 untuk CNN. Skenario 3 diberi CLAHE."),
                   ("#16A34A", "Ekstraksi ciri", "CNN hasil fine-tuning mengubah gambar menjadi embedding "
                    f"({num(min(a['embed'] for a in ars.values()))}–{num(max(a['embed'] for a in ars.values()))} angka)."),
                   ("#BE4B62", "Cari termirip", f"Embedding dibandingkan dengan {num(len(g_lab))} X-ray arsip memakai cosine similarity."),
                   ("#0F766E", "Umpan balik", "Pengguna menandai hasil yang cocok; kueri diperbaiki dengan algoritma Rocchio.")]
        st.markdown('<div class="steps">' + "".join(
            f'<div class="step"><b>{i}</b><strong>{j}</strong><p>{p}</p></div>'
            for i, (w, j, p) in enumerate(langkah, 1)) + "</div>", unsafe_allow_html=True)

    st.write("")
    with card(warna="slate"):
        judul_kartu("Model yang digunakan")
        rujukan = {"MobileNetV2": "Sandler dkk. (2018)", "EfficientNet-B0": "Tan & Le (2019)",
                   "DenseNet121": "Huang dkk. (2017)"}
        info = {m: (f"{kom(ars[m]['param'])} juta parameter", f"embedding {num(ars[m]['embed'])}", rujukan[m])
                for m in URUT_MODEL}
        html = ""
        for i, m in enumerate(URUT_MODEL, 1):
            g = RING[RING["Model"] == m]
            top = g.loc[g["Macro F1 mean"].idxmax()]
            html += (f'<div class="mcard"><h4>{"I II III".split()[i - 1]}. {m}</h4>'
                     f'<ul><li>{info[m][0]}</li><li>{info[m][1]}</li><li>{info[m][2]}</li><li>bobot awal ImageNet</li></ul>'
                     f'<p>Macro F1 uji tertinggi: <b>{pct(top["Macro F1 mean"])}</b> ({SKEN_PENDEK[top["Skenario"]]})</p></div>')
        st.markdown(f'<div class="models">{html}</div>', unsafe_allow_html=True)
        st.write("")
        if st.button("Lihat penjelasan lengkap", icon=":material/arrow_forward:", key="dash_model"):
            pindah("model")

    st.write("")
    kiri, kanan = st.columns([1.2, 1], gap="medium")
    with card(kiri, "rose"):
        judul_kartu("Macro F1 uji per skenario", "Pengaruh augmentasi dan CLAHE pada setiap model (rata-rata 3 seed)")
        d = RING.assign(Nilai=RING["Macro F1 mean"] * 100)
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=11).encode(
            y=alt.Y("Model:N", sort=URUT_MODEL, title=None),
            yOffset=alt.YOffset("Skenario:N", sort=URUT_SKEN),
            x=alt.X("Nilai:Q", scale=alt.Scale(domain=[0, 100]), title="Macro F1 (%)"),
            color=alt.Color("Skenario:N", scale=alt.Scale(domain=URUT_SKEN, range=list(WARNA_SKEN.values())), title=None),
            tooltip=["Model", "Skenario", alt.Tooltip("Nilai:Q", format=".1f", title="Macro F1 (%)")])
        st.altair_chart(gaya(ch, 260), use_container_width=True, theme=None)

    with card(kanan, "teal"):
        tag, seed = seed_terpilih(BEST["scenario"], BEST["model"])
        cm, per, _ = hasil_run(BEST["scenario"], BEST["model"], tag)
        judul_kartu("Kinerja per kelas model terbaik",
                    f"{terbaik} {SKEN_PENDEK[TERBAIK['Skenario']]} (seed {seed}, model yang dipakai aplikasi) "
                    f"pada {num(cm.values.sum())} citra uji")
        barlist([(LABEL_ID[r["class"]], "F1", r["f1"], WARNA[r["class"]]) for _, r in per.iterrows()])
        benar = int(np.trace(cm.values))
        tukar = int(cm.loc["Bacteria", "Virus"] + cm.loc["Virus", "Bacteria"])
        minis([("Prediksi benar", f"{num(benar)} / {num(cm.values.sum())}", pct(benar / cm.values.sum())),
               ("Bakteri ↔ virus tertukar", f"{tukar} citra", "kesalahan terbanyak")])
        if st.button("Lihat performa semua model", icon=":material/arrow_forward:", key="dash_perf"):
            pindah("performa")


# ================================================================ halaman: cari kasus mirip
def rocchio(q, relevant, nonrelevant, alpha, beta, gamma):
    """q' = α·q + β·rata-rata(relevan) − γ·rata-rata(tidak relevan), lalu dinormalisasi L2."""
    v = alpha * q
    if len(relevant):
        v = v + beta * g_emb[relevant].mean(0)
    if len(nonrelevant):
        v = v - gamma * g_emb[nonrelevant].mean(0)
    return v / np.linalg.norm(v)


def embed_gambar(imgs):
    """Daftar PIL -> (embedding ternormalisasi, probabilitas kelas) dengan model aktif."""
    tf = build_transform(augment=False, train=False)
    x = torch.stack([tf(preprocess(im, cache_sub)) for im in imgs]).to(device)
    with torch.no_grad():
        e = model.embed(x)
        prob = model.head(e).softmax(1).cpu().numpy()
    e = e.cpu().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True), prob


def halaman_cari():
    topbar("Cari kasus mirip", "Masukkan satu X-ray, lihat kasus termirip beserta diagnosisnya, lalu tandai yang cocok")
    petunjuk(f"""1. **Pilih model** (boleh dilewati). Bawaan: {NAMA_TERBAIK} ⭐, model terbaik penelitian. Mengganti
   model atau skenario memulai pencarian baru.
2. **Masukkan X-ray** di kotak *1 · X-ray*:
   - **Pilih contoh foto**: 12 X-ray dari data uji (4 per kelas). Foto ini tidak ada di arsip, jadi diagnosis aslinya
     ikut ditampilkan sebagai pembanding.
   - **Unggah file sendiri**: X-ray dada **anak** tampak depan, format JPG/JPEG/PNG. Foto diubah otomatis menjadi
     hitam-putih dan diperkecil; pada Skenario 3 juga diberi CLAHE (penajaman kontras).
3. **Baca perkiraan sistem** di kotak *2*: kelas dengan persentase tertinggi adalah tebakan model. Kalimat di bawahnya
   menunjukkan berapa dari kasus termirip yang diagnosisnya sama.
4. **Lihat kasus termirip** di kotak *3*: foto dari arsip {num(len(g_lab))} X-ray latih, diurutkan dari yang paling mirip.
   **Kemiripan** mendekati 1 berarti sangat mirip.
5. **Beri umpan balik**: centang **Cocok ✓** pada foto yang menurut Anda sesuai, lalu klik **Cari ulang dengan umpan
   balik**. Foto yang tidak dicentang dianggap tidak cocok. Bisa diulang beberapa putaran.
6. Klik **Kembali ke pencarian awal** untuk membatalkan semua umpan balik.

**Pengaturan** (opsional): jumlah foto yang ditampilkan (5–20) dan bobot umpan balik Rocchio. Bawaan α = 1 (pencarian
awal), β = 0,75 (foto yang dicentang), γ = 0,25 (foto yang tidak dicentang); sebaiknya tidak diubah.""")
    kiri, kanan = st.columns([1, 2], gap="medium")

    with kiri:
        with card(warna="rose"):
            judul_kartu("1 · X-ray")
            sumber = st.radio("Sumber gambar", ["Pilih contoh foto", "Unggah file sendiri"], horizontal=True,
                              label_visibility="collapsed")
            query_img, query_id, label_asli = None, None, None
            if sumber == "Unggah file sendiri":
                up = st.file_uploader("Unggah X-ray dada (JPG/PNG)", type=["jpg", "jpeg", "png"])
                if up:
                    query_img, query_id = Image.open(up), f"up_{up.file_id}"
            else:
                ex = contoh_uji()
                pilihan = st.selectbox("Contoh dari data uji (tidak ada di arsip)", ex.index,
                                       format_func=lambda i: f"{LABEL_ID[ex.loc[i, 'label']]} · {ex.loc[i, 'nama']}")
                row = ex.loc[pilihan]
                query_img = Image.open(path_contoh(row["cache_name"]))
                query_id, label_asli = f"ex_{row['cache_name']}", row["label"]
        with card(warna="rose"):
            judul_kartu("Model")
            pilih_model_ui()
            with st.expander("Pengaturan", icon=":material/tune:"):
                k = st.slider("Jumlah foto mirip yang ditampilkan", 5, 20, 10, step=5)
                st.caption("Bobot umpan balik (algoritma Rocchio)")
                alpha = st.number_input("α · bobot pencarian awal", 0.0, 2.0, 1.0, 0.05)
                beta = st.number_input("β · bobot foto yang ditandai cocok", 0.0, 2.0, 0.75, 0.05)
                gamma = st.number_input("γ · bobot foto yang tidak ditandai", 0.0, 2.0, 0.25, 0.05)

    if query_img is None:
        with kanan:
            with card(warna="teal"):
                st.markdown("#### :material/add_photo_alternate: Belum ada X-ray")
                st.caption("Pilih contoh foto atau unggah X-ray di sebelah kiri untuk memulai.")
        return

    query = preprocess(query_img, cache_sub)
    e_all, p_all = embed_gambar([query_img])
    e, prob = e_all[0], p_all[0]

    # Kueri disimpan per gambar agar putaran umpan balik tidak hilang saat halaman dimuat ulang.
    query_id = f"{scenario}|{arch}|{query_id}"             # ganti model = mulai pencarian baru
    if st.session_state.get("query_id") != query_id:
        st.session_state.update(query_id=query_id, q=e, round=0)
    sims = g_emb @ st.session_state.q
    top = np.argsort(-sims)[:k]
    rnd = st.session_state["round"]

    with kanan:
        with card(warna="teal"):
            judul_kartu("2 · Perkiraan sistem")
            a, b = st.columns([1, 2], gap="medium")
            a.image(query, caption="X-ray yang dicari", use_container_width=True)
            with b:
                if label_asli:
                    st.markdown(f"Diagnosis asli: {badge(label_asli)}", unsafe_allow_html=True)
                utama = int(np.argmax(prob))
                st.markdown(f"Perkiraan sistem: {badge(CLASSES[utama])} &nbsp; **{pct(prob[utama])}**",
                            unsafe_allow_html=True)
                for c in np.argsort(-prob):
                    st.progress(float(prob[c]), text=f"{LABEL_ID[CLASSES[c]]}: {pct(prob[c])}")
                votes = np.bincount(g_lab[top], minlength=len(CLASSES))
                st.caption(f"Dari {k} kasus termirip, {votes.max()} berdiagnosis "
                           f"{LABEL_ID[CLASSES[votes.argmax()]]}.")

    with card():
        judul = f"3 · {k} kasus paling mirip dari arsip"
        if rnd:
            judul += f" · setelah {rnd} kali umpan balik"
        judul_kartu(judul, "Centang ✓ foto yang menurut Anda cocok, lalu klik <b>Cari ulang</b>. "
                           "Foto yang tidak dicentang dianggap tidak cocok.")
        n_kol = 5
        marked = []
        for start in range(0, len(top), n_kol):
            cols = st.columns(n_kol)
            for j, idx in enumerate(top[start:start + n_kol]):
                with cols[j]:
                    st.image(str(path_galeri(cache_sub, g_names[idx])), use_container_width=True)
                    mirip = f"{sims[idx]:.3f}".replace(".", ",")
                    st.markdown(f"**#{start + j + 1}** {badge(CLASSES[g_lab[idx]])}<br>"
                                f'<span class="small">Kemiripan {mirip}</span>', unsafe_allow_html=True)
                    marked.append(st.checkbox("Cocok ✓", key=f"rel_{scenario}_{arch}_{rnd}_{idx}"))

        b1, b2, _ = st.columns([2, 2, 3])
        if b1.button("Cari ulang dengan umpan balik", icon=":material/refresh:", type="primary",
                     use_container_width=True):
            marked = np.array(marked)
            st.session_state.q = rocchio(st.session_state.q, top[marked], top[~marked], alpha, beta, gamma)
            st.session_state["round"] = rnd + 1
            st.rerun()
        if b2.button("Kembali ke pencarian awal", icon=":material/undo:", use_container_width=True):
            st.session_state.update(q=e, round=0)
            st.rerun()


# ================================================================ halaman: uji banyak foto
MAKS_BATCH = 30


def thumb(img):
    """Gambar kecil sebagai data URI untuk kolom gambar tabel."""
    im = img.convert("L").copy()
    im.thumbnail((72, 72))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def halaman_batch():
    topbar("Uji banyak foto", "Periksa beberapa X-ray sekaligus dan unduh hasilnya sebagai tabel")
    petunjuk(f"""1. Pilih sumber foto: **12 contoh data uji** (diagnosis asli diketahui, jadi ketepatan bisa dihitung) atau
   **Unggah beberapa file** (maksimal {MAKS_BATCH} X-ray JPG/JPEG/PNG sekaligus; tahan Ctrl untuk memilih banyak file).
2. Pilih model bila perlu (bawaan: model terbaik), lalu klik **Proses**.
3. Tabel hasil berisi untuk setiap foto: **perkiraan sistem** beserta keyakinannya, **diagnosis mayoritas dari 10 kasus
   termirip**, dan **kemiripan tertinggi**. Untuk contoh data uji ada juga kolom **diagnosis asli** dan **sesuai?**.
4. Klik **Unduh hasil (CSV)** untuk menyimpan tabel. Untuk melihat foto termirip satu per satu, gunakan menu
   **Cari kasus mirip**.""")
    kiri, kanan = st.columns([1, 2.2], gap="medium")
    with kiri:
        with card(warna="rose"):
            judul_kartu("1 · Foto X-ray")
            sumber = st.radio("Sumber", ["12 contoh data uji", "Unggah beberapa file"], label_visibility="collapsed")
            daftar = []          # (nama, PIL, label asli atau None)
            if sumber == "Unggah beberapa file":
                ups = st.file_uploader("X-ray dada anak (JPG/PNG)", type=["jpg", "jpeg", "png"],
                                       accept_multiple_files=True)
                if len(ups) > MAKS_BATCH:
                    st.warning(f"Hanya {MAKS_BATCH} file pertama yang diproses.")
                daftar = [(u.name, Image.open(u), None) for u in ups[:MAKS_BATCH]]
            else:
                ex = contoh_uji()
                daftar = [(r.nama, Image.open(path_contoh(r.cache_name)), r.label) for r in ex.itertuples()]
                st.caption("4 foto per kelas dari data uji. Foto ini tidak ada di arsip pencarian.")
        with card(warna="rose"):
            judul_kartu("2 · Model")
            pilih_model_ui()
            proses = st.button("Proses", icon=":material/play_arrow:", type="primary", use_container_width=True,
                               disabled=not daftar)

    kunci = (scenario, arch, sumber, tuple(n for n, _, _ in daftar))
    if proses:
        hasil = []
        for i in range(0, len(daftar), 16):
            potong = daftar[i:i + 16]
            e, prob = embed_gambar([im for _, im, _ in potong])
            sims = e @ g_emb.T
            for (nama, im, asli), s_row, p in zip(potong, sims, prob):
                top = np.argsort(-s_row)[:10]
                votes = np.bincount(g_lab[top], minlength=len(CLASSES))
                utama = int(np.argmax(p))
                hasil.append({"Foto": thumb(im), "Nama file": nama,
                              "Diagnosis asli": LABEL_ID[asli] if asli else "–",
                              "Perkiraan sistem": LABEL_ID[CLASSES[utama]], "Keyakinan (%)": round(float(p[utama]) * 100, 1),
                              "Mayoritas 10 termirip": f"{LABEL_ID[CLASSES[votes.argmax()]]} ({votes.max()}/10)",
                              "Kemiripan tertinggi": round(float(s_row[top[0]]), 3),
                              "Sesuai?": ("✓" if CLASSES[utama] == asli else "✗") if asli else "–"})
        st.session_state.batch = (kunci, pd.DataFrame(hasil))

    with kanan:
        simpan = st.session_state.get("batch")
        if not simpan or simpan[0] != kunci:
            with card(warna="teal"):
                st.markdown("#### :material/photo_library: Belum diproses")
                st.caption("Pilih sumber foto dan model di sebelah kiri, lalu klik **Proses**.")
            return
        df = simpan[1]
        with card(warna="teal"):
            judul_kartu("3 · Hasil", f"{MODEL_LABELS[arch]} · {SCENARIO_LABELS[scenario]}")
            jml = df["Perkiraan sistem"].value_counts()
            item = [("Jumlah foto", str(len(df)), None)]
            item += [(LABEL_ID[c], str(int(jml.get(LABEL_ID[c], 0))), "perkiraan") for c in CLASSES]
            if (df["Sesuai?"] != "–").any():
                benar = int((df["Sesuai?"] == "✓").sum())
                item.append(("Tebakan sesuai", f"{benar} / {len(df)}", pct(benar / len(df))))
            minis(item)
            st.dataframe(df, use_container_width=True, hide_index=True, column_config={
                "Foto": st.column_config.ImageColumn("Foto", width="small"),
                "Keyakinan (%)": st.column_config.ProgressColumn("Keyakinan", min_value=0, max_value=100, format="%.1f%%"),
                "Kemiripan tertinggi": st.column_config.NumberColumn(format="%.3f")})
            st.download_button("Unduh hasil (CSV)", df.drop(columns="Foto").to_csv(index=False).encode("utf-8"),
                               file_name="hasil_uji_banyak_foto.csv", mime="text/csv", icon=":material/download:")


# ================================================================ halaman: model yang dipakai
DESKRIPSI = {
    "MobileNetV2": ("Sandler dkk. (2018)",
                    "Memakai blok <i>inverted residual</i> dengan konvolusi <i>depthwise separable</i>, sehingga ringan "
                    "dan cepat. Model terbaik pada penelitian Benmalek dkk. (2025), sehingga dipakai sebagai baseline."),
    "EfficientNet-B0": ("Tan & Le (2019)",
                        "Menyeimbangkan kedalaman, lebar, dan resolusi jaringan (<i>compound scaling</i>). Model terbaik "
                        "kedua pada Benmalek dkk. dan pernah dipakai bersama CLAHE pada X-ray dada."),
    "DenseNet121": ("Huang dkk. (2017)",
                    "Setiap lapisan menerima ciri dari semua lapisan sebelumnya (<i>dense connection</i>), sehingga ciri "
                    "dipakai ulang secara efisien. Banyak dipakai sebagai pengekstrak ciri pada CBIR medis."),
}
def ilmiah(x):
    """0.0001 -> '1e-4'"""
    m, e = f"{x:.0e}".split("e")
    return f"{m}e{int(e)}"


def halaman_model():
    ars = info_arsitektur()
    PARAM = {m: (ars[m]["param"], ars[m]["embed"]) for m in URUT_MODEL}
    cfg = config_run(BEST["scenario"], BEST["model"], BEST["tag"])
    dat = info_data()
    seeds, _ = info_seed()
    s = baca_split()
    topbar("Model yang dipakai", "Tiga CNN pretrained ImageNet, masing-masing di-fine-tune dengan tiga skenario data latih")
    petunjuk("""- **Kartu atas**: tiga arsitektur CNN beserta jumlah parameter dan panjang embedding-nya. Batang di bawah
  kartu = *macro F1* uji tertinggi model tersebut.
- **Skenario eksperimen**: perbedaan Skenario 1, 2, dan 3.
- **Konfigurasi pelatihan**: pengaturan yang sama untuk semua model.
- **Tab per model**: penjelasan singkat dan hasil di ketiga skenario (rata-rata ± simpangan baku 3 seed).""")
    kartu = []
    for m, ik, w in zip(URUT_MODEL, ["cpu", "layers", "trophy"], [WARNA_MODEL[m] for m in URUT_MODEL]):
        g = RING[RING["Model"] == m]
        kartu.append((m, f"{kom(PARAM[m][0])} jt", f"parameter · embedding {num(PARAM[m][1])}", ik, w,
                      g["Macro F1 mean"].max() * 100))
    kartu.append(("Skenario data latih", str(len(URUT_SKEN)), "Original · Augmentasi · CLAHE + Aug", "sliders", "#BE4B62", 100))
    baris_kartu(kartu)
    st.caption("Batang di bawah kartu model = macro F1 uji tertinggi model itu dari ketiga skenario.")

    with card(warna="teal"):
        judul_kartu("Skenario eksperimen")
        c = st.columns(3)
        c[0].markdown(f"**Skenario 1 · Original**  \nModel dilatih dengan foto latih asli ({num(s.loc['train', 'Total'])} "
                      "foto), hanya diubah ukurannya menjadi 224×224.")
        c[1].markdown("**Skenario 2 · Augmentasi**  \nSetiap epoch, foto latih diubah acak: diputar ±10°, digeser ±5%, "
                      "diperbesar/diperkecil 0,9–1,1×, terang dan kontras ±20%. Tidak dibalik kiri-kanan karena letak "
                      "jantung tidak simetris.")
        c[2].markdown("**Skenario 3 · CLAHE + Augmentasi**  \nSeperti Skenario 2, tetapi semua foto (latih, validasi, uji, "
                      f"dan kueri) diberi CLAHE (clip limit {kom(dat['clahe_clip_limit'])}; grid "
                      f"{dat['clahe_grid'][0]}×{dat['clahe_grid'][1]}) untuk menajamkan kontras lokal.")
        st.caption(f"Ketiga skenario memakai data validasi ({num(s.loc['val', 'Total'])} foto) dan data uji "
                   f"({num(s.loc['test', 'Total'])} foto) yang sama. Augmentasi hanya untuk data latih.")

    st.write("")
    with card(warna="gold"):
        judul_kartu("Konfigurasi pelatihan", "Sama untuk semua model dan skenario")
        konf = pd.DataFrame([
            ("Bobot awal", "ImageNet (transfer learning), seluruh lapisan ikut dilatih (fine-tuning)"),
            ("Kepala klasifikasi", f"Global Average Pooling → Dropout {kom(ars[URUT_MODEL[0]]['dropout'])} → "
                                   f"Dense {len(CLASSES)} kelas"),
            ("Ukuran masukan", "224 × 224 piksel, abu-abu diulang 3 kanal, normalisasi ImageNet"),
            ("Optimizer", f"{cfg['optimizer']}, learning rate {ilmiah(cfg['lr'])}, weight decay "
                          f"{ilmiah(cfg['weight_decay'])}, scheduler {cfg['scheduler']}"),
            ("Batch · epoch", f"{cfg['batch']} · maksimum {cfg['epochs_max']} epoch, early stopping "
                              f"(patience {cfg['patience']})"),
            ("Loss", "Weighted cross-entropy (bobot kelas " + " · ".join(
                f"{LABEL_ID[c].replace('Pneumonia ', '')} {kom(w, 2)}" for c, w in zip(CLASSES, cfg["class_weights"])) + ")"),
            ("Pemilihan epoch & model", "Macro F1 data validasi tertinggi (data uji tidak dipakai memilih)"),
            ("Pengulangan", f"{len(seeds)} seed ({', '.join(map(str, seeds))}) untuk setiap kombinasi"),
            ("Perangkat", cfg["device"]),
        ], columns=["Pengaturan", "Nilai"])
        st.dataframe(konf, use_container_width=True, hide_index=True)

    st.markdown('<h3 class="judul">Hasil per model</h3>', unsafe_allow_html=True)
    tabs = st.tabs([f"{'I II III'.split()[i]}. {m}" for i, m in enumerate(URUT_MODEL)])
    for tab, m in zip(tabs, URUT_MODEL):
        with tab:
            a, b = st.columns([1, 2.1], gap="medium")
            with card(a, "white"):
                judul_kartu(m, DESKRIPSI[m][0])
                st.markdown(DESKRIPSI[m][1], unsafe_allow_html=True)
                st.markdown(f"- **{kom(PARAM[m][0])} juta** parameter\n- Embedding **{num(PARAM[m][1])}** angka")
            with card(b, "white"):
                g = RING[RING["Model"] == m].set_index("Skenario").loc[URUT_SKEN].reset_index()
                t = pd.DataFrame({
                    "Skenario": g["Skenario"],
                    "Akurasi": g["Akurasi mean"] * 100,
                    "Macro F1": g["Macro F1 mean"] * 100,
                    "± (std)": g["Macro F1 std"] * 100,
                    "F1 validasi": g["Val Macro F1 mean"] * 100,
                    "P@10": g["P@10 mean"] * 100,
                    "mAP": g["mAP mean"] * 100})
                judul_kartu("Hasil di setiap skenario", "Data uji 915 citra, rata-rata 3 seed (%)")
                st.dataframe(t, use_container_width=True, hide_index=True, column_config={
                    "Akurasi": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                    "Macro F1": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                    "± (std)": st.column_config.NumberColumn(format="%.1f"),
                    "F1 validasi": st.column_config.NumberColumn(format="%.1f"),
                    "P@10": st.column_config.NumberColumn(format="%.1f"),
                    "mAP": st.column_config.NumberColumn(format="%.1f")})
                terbaik = g.loc[g["Macro F1 mean"].idxmax(), "Skenario"]
                st.caption(f"Macro F1 tertinggi {m}: {SKEN_PENDEK[terbaik]}.")
    c1, c2, c3, _ = st.columns([1, 1, 1, 0.6])
    if c1.button("Coba di Cari kasus mirip", icon=":material/image_search:", use_container_width=True):
        pindah("cari")
    if c2.button("Coba di Uji banyak foto", icon=":material/photo_library:", use_container_width=True):
        pindah("batch")
    if c3.button("Bandingkan performa", icon=":material/leaderboard:", use_container_width=True):
        pindah("performa")


# ================================================================ halaman: performa model
METRIK = {"Macro F1": "Macro F1", "Akurasi": "Akurasi", "Macro AUC": "Macro AUC", "P@10": "P@10", "mAP": "mAP",
          "F1 validasi": "Val Macro F1"}


def halaman_performa():
    topbar("Performa model", "Seluruh angka dihitung pada 915 citra uji (rata-rata 3 seed). "
                             "Model terbaik dipilih berdasarkan macro F1 data validasi.")
    petunjuk(f"""1. **Kotak atas**: ringkasan model terbaik ({NAMA_TERBAIK}).
2. **Metrik**: pilih ukuran yang ingin dibandingkan; grafik menampilkan 9 model, garis tipis = ± simpangan baku 3 seed.
3. **Tabel peringkat**: semua metrik, diurutkan menurut F1 validasi (aturan pemilihan model terbaik).
4. **Detail model**: pilih model dan skenario untuk melihat confusion matrix, kinerja per kelas, dan kurva pelatihan
   run yang dipakai aplikasi.""")
    minis([("Model terbaik", MODEL_LABELS[BEST["model"]], SKEN_PENDEK[TERBAIK["Skenario"]]),
           ("Akurasi uji", pct(TERBAIK["Akurasi mean"]), None),
           ("Macro F1 uji", pct(TERBAIK["Macro F1 mean"]), f"± {kom(TERBAIK['Macro F1 std'] * 100)}"),
           ("F1 validasi", pct(TERBAIK["Val Macro F1 mean"]), "dasar pemilihan"),
           ("mAP temu kembali", pct(TERBAIK["mAP mean"]), None),
           ("P@10", pct(TERBAIK["P@10 mean"]), "tanpa umpan balik")])

    metrik = st.radio("Metrik", list(METRIK), horizontal=True)
    kol = METRIK[metrik]
    d = RING.assign(Nilai=RING[f"{kol} mean"] * 100, Std=RING[f"{kol} std"] * 100)
    d["Bawah"], d["Atas"] = d["Nilai"] - d["Std"], d["Nilai"] + d["Std"]
    with card(warna="slate"):
        judul_kartu(f"{metrik} per model", "Rata-rata 3 seed; garis hitam = ± simpangan baku")
        dasar = alt.Chart(d).encode(y=alt.Y("Model:N", sort=URUT_MODEL, title=None),
                                    yOffset=alt.YOffset("Skenario:N", sort=URUT_SKEN))
        batang = dasar.mark_bar(cornerRadiusEnd=3, height=13).encode(
            x=alt.X("Nilai:Q", scale=alt.Scale(domain=[0, 100]), title=f"{metrik} (%)"),
            color=alt.Color("Skenario:N", scale=alt.Scale(domain=URUT_SKEN, range=list(WARNA_SKEN.values())), title=None),
            tooltip=["Model", "Skenario", alt.Tooltip("Nilai:Q", format=".1f"), alt.Tooltip("Std:Q", format=".1f", title="± std")])
        galat = dasar.mark_rule(color="#1F1114", strokeWidth=1.2).encode(x="Bawah:Q", x2="Atas:Q")
        label = dasar.mark_text(align="left", dx=4, fontSize=10, color="#3B2228").encode(
            x="Atas:Q", text=alt.Text("Nilai:Q", format=".1f"))
        st.altair_chart(gaya(batang + galat + label, 330), use_container_width=True, theme=None)

    st.write("")
    with card(warna="rose"):
        judul_kartu("Tabel peringkat", "Diurutkan menurut F1 validasi. Data uji 915 citra: selisih 1 citra = 0,11 poin akurasi.")
        t = RING.sort_values("Val Macro F1 mean", ascending=False)
        tabel = pd.DataFrame({"Model": t["Model"], "Skenario": t["Skenario"].map(SKEN_PENDEK),
                              "F1 validasi": t["Val Macro F1 mean"] * 100, "Akurasi": t["Akurasi mean"] * 100,
                              "Macro F1": t["Macro F1 mean"] * 100, "± F1": t["Macro F1 std"] * 100,
                              "Macro AUC": t["Macro AUC mean"] * 100, "P@10": t["P@10 mean"] * 100,
                              "mAP": t["mAP mean"] * 100})
        f = lambda: st.column_config.NumberColumn(format="%.1f")
        st.dataframe(tabel, use_container_width=True, hide_index=True, column_config={
            "F1 validasi": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "Akurasi": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "Macro F1": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "± F1": f(), "Macro AUC": f(), "P@10": f(), "mAP": f()})

    st.markdown('<h3 class="judul">Detail model</h3>', unsafe_allow_html=True)
    a, b = st.columns([2, 1.3])
    m_key = a.selectbox("Model", list(MODEL_LABELS), index=list(MODEL_LABELS).index(BEST["model"]),
                        format_func=lambda k: MODEL_LABELS[k], key="det_model")
    s_key = b.radio("Skenario", list(SCENARIO_LABELS), index=list(SCENARIO_LABELS).index(BEST["scenario"]),
                    format_func=lambda k: SKEN_PENDEK[SCENARIO_LABELS[k]], horizontal=True, key="det_sken")
    tag, seed = seed_terpilih(s_key, m_key)
    cm, per, hist = hasil_run(s_key, m_key, tag)
    n = int(cm.values.sum())

    kiri, kanan = st.columns(2, gap="medium")
    with card(kiri, "teal"):
        judul_kartu("Confusion matrix (data uji)", f"Run seed {seed} (yang dipakai aplikasi). Baris = diagnosis asli, "
                                                   "kolom = perkiraan model.")
        long = cm.rename(index=LABEL_PENDEK, columns=LABEL_PENDEK).reset_index(names="Aktual").melt(
            "Aktual", var_name="Prediksi", value_name="Jumlah")
        urut = list(LABEL_PENDEK.values())
        dasar = alt.Chart(long).encode(x=alt.X("Prediksi:N", sort=urut, axis=alt.Axis(orient="top", labelAngle=0)),
                                       y=alt.Y("Aktual:N", sort=urut))
        kotak = dasar.mark_rect(stroke="#fff", strokeWidth=2).encode(
            color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#FBE4E8", "#7B1C2E"]), legend=None),
            tooltip=["Aktual", "Prediksi", "Jumlah"])
        teks = dasar.mark_text(fontSize=18, fontWeight="bold").encode(
            text="Jumlah:Q", color=alt.condition(alt.datum.Jumlah > float(cm.values.max() * 0.45), alt.value("#FFFFFF"),
                                                 alt.value("#3B2228")))
        st.altair_chart(gaya(kotak + teks, 270), use_container_width=True, theme=None)
        benar = int(np.trace(cm.values))
        st.caption(f"Diagonal = prediksi benar ({benar} dari {n} citra).")

    with card(kanan, "gold"):
        judul_kartu("Kinerja per kelas", "Presisi, recall, dan F1 setiap kelas")
        pk = per.assign(Kelas=per["class"].map(LABEL_PENDEK)).melt(
            "Kelas", ["precision", "recall", "f1"], var_name="Metrik", value_name="Nilai")
        pk["Metrik"] = pk["Metrik"].map({"precision": "Presisi", "recall": "Recall", "f1": "F1"})
        pk["Nilai"] *= 100
        ch = alt.Chart(pk).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("Kelas:N", sort=list(LABEL_PENDEK.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Metrik:N", sort=["Presisi", "Recall", "F1"]),
            y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 100]), title="%"),
            color=alt.Color("Metrik:N", scale=alt.Scale(domain=["Presisi", "Recall", "F1"],
                                                        range=["#C8962E", "#475569", "#7B1C2E"]), title=None),
            tooltip=["Kelas", "Metrik", alt.Tooltip("Nilai:Q", format=".1f")])
        st.altair_chart(gaya(ch, 200), use_container_width=True, theme=None)
        tukar = int(cm.loc["Bacteria", "Virus"] + cm.loc["Virus", "Bacteria"])
        lewat = int(cm.loc["Bacteria", "Normal"] + cm.loc["Virus", "Normal"])
        minis([("Tepat diagnosis", pct(benar / n), f"{benar}/{n}"),
               ("Bakteri ↔ virus", f"{tukar}", "citra tertukar"),
               ("Pneumonia → normal", f"{lewat}", "terlewat")])

    st.write("")
    with card(warna="rose"):
        best_ep = int(hist.loc[hist["val_macro_f1"].idxmax(), "epoch"])
        judul_kartu("Kurva pelatihan", f"Epoch terbaik = {best_ep} (macro F1 validasi tertinggi); pelatihan berhenti di "
                                       f"epoch {int(hist['epoch'].max())} karena early stopping.")
        a, b = st.columns(2)
        h1 = hist.melt("epoch", ["train_loss", "val_loss"], var_name="Data", value_name="Loss")
        h1["Data"] = h1["Data"].map({"train_loss": "Latih", "val_loss": "Validasi"})
        garis = alt.Chart(h1).mark_line(point=True).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)), y=alt.Y("Loss:Q"),
            color=alt.Color("Data:N", scale=alt.Scale(range=["#C8962E", "#7B1C2E"]), title=None))
        aturan = alt.Chart(pd.DataFrame({"e": [best_ep]})).mark_rule(strokeDash=[4, 3], color="#475569").encode(x="e:Q")
        a.altair_chart(gaya(garis + aturan, 230), use_container_width=True, theme=None)
        h2 = hist.melt("epoch", ["val_acc", "val_macro_f1"], var_name="Metrik", value_name="Nilai")
        h2["Metrik"] = h2["Metrik"].map({"val_acc": "Akurasi validasi", "val_macro_f1": "Macro F1 validasi"})
        h2["Nilai"] *= 100
        garis2 = alt.Chart(h2).mark_line(point=True).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Nilai:Q", title="%", scale=alt.Scale(zero=False)),
            color=alt.Color("Metrik:N", scale=alt.Scale(range=["#475569", "#7B1C2E"]), title=None))
        b.altair_chart(gaya(garis2 + aturan, 230), use_container_width=True, theme=None)


# ================================================================ halaman: perbandingan skenario
def halaman_skenario():
    topbar("Perbandingan skenario", "Pengaruh augmentasi dan CLAHE, serta tiga eksperimen tambahan")
    petunjuk("""- **Kartu atas**: perubahan *macro F1* rata-rata ketiga model dari Skenario 1 → 2 (augmentasi) dan 2 → 3 (CLAHE).
- **Grafik**: macro F1 tiap model di tiap skenario. Titik = rata-rata 3 seed, garis = ± simpangan baku. Sumbu tidak
  dimulai dari 0 agar selisih kecil terlihat.
- **Tabel selisih**: perubahan dalam poin persentase. Positif = naik, negatif = turun.
- **Eksperimen tambahan** (tab di bawah): fitur pretrained tanpa fine-tuning, cara pembagian data, tugas dua kelas, dan
  pembanding dengan protokol Benmalek dkk.""")
    p = RING.pivot(index="Model", columns="Skenario", values="Macro F1 mean").loc[URUT_MODEL, URUT_SKEN] * 100
    d12 = p[URUT_SKEN[1]] - p[URUT_SKEN[0]]
    d23 = p[URUT_SKEN[2]] - p[URUT_SKEN[1]]
    tanda = lambda v: ("" if round(v, 1) == 0 else "+" if v > 0 else "−") + kom(abs(v)) + " poin"
    rata_sk = p.mean()
    sk_top = rata_sk.idxmax()
    baris_kartu([
        ("Augmentasi (S1 → S2)", tanda(d12.mean()), "rata-rata perubahan macro F1 3 model", "sliders", "#7B1C2E",
         50 + d12.mean() * 10, True),
        ("CLAHE (S2 → S3)", tanda(d23.mean()), "rata-rata perubahan macro F1 3 model", "image", "#C8962E",
         50 + d23.mean() * 10, True),
        ("Skenario terbaik", SKEN_PENDEK[sk_top], f"rata-rata macro F1 3 model {kom(rata_sk[sk_top])}%", "trophy",
         "#0F766E", rata_sk[sk_top], True),
    ], kolom=3)

    kiri, kanan = st.columns([1.3, 1], gap="medium")
    with card(kiri, "slate"):
        judul_kartu("Macro F1 uji per skenario", "Titik = rata-rata 3 seed; garis = ± simpangan baku")
        d = RING.assign(Nilai=RING["Macro F1 mean"] * 100, Std=RING["Macro F1 std"] * 100,
                        Sk=RING["Skenario"].map(SKEN_PENDEK))
        d["Bawah"], d["Atas"] = d["Nilai"] - d["Std"], d["Nilai"] + d["Std"]
        urut_sk = [SKEN_PENDEK[s] for s in URUT_SKEN]
        y_min, y_maks = np.floor(d["Bawah"].min()) - 1, np.ceil(d["Atas"].max()) + 1
        dasar = alt.Chart(d).encode(x=alt.X("Sk:N", sort=urut_sk, title=None, axis=alt.Axis(labelAngle=0)),
                                    xOffset=alt.XOffset("Model:N", sort=URUT_MODEL),
                                    color=alt.Color("Model:N", scale=alt.Scale(domain=URUT_MODEL,
                                                                               range=list(WARNA_MODEL.values())), title=None))
        titik = dasar.mark_point(filled=True, size=90).encode(
            y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[float(y_min), float(y_maks)]), title="Macro F1 (%)"),
            tooltip=["Model", "Skenario", alt.Tooltip("Nilai:Q", format=".1f"), alt.Tooltip("Std:Q", format=".1f", title="± std")])
        galat = dasar.mark_rule(strokeWidth=2).encode(y="Bawah:Q", y2="Atas:Q")
        st.altair_chart(gaya(titik + galat, 300), use_container_width=True, theme=None)
    with card(kanan, "rose"):
        judul_kartu("Selisih macro F1 (poin)", "S1 → S2 = efek augmentasi; S2 → S3 = efek CLAHE")
        st.dataframe(pd.DataFrame({"Model": URUT_MODEL, "Augmentasi (S1 → S2)": d12.values.round(1) + 0.0,
                                   "CLAHE (S2 → S3)": d23.values.round(1) + 0.0}),
                     use_container_width=True, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%+.1f") for c in
                                    ["Augmentasi (S1 → S2)", "CLAHE (S2 → S3)"]})
        sel = lambda v: ("" if round(v, 1) == 0 else "+" if v > 0 else "−") + kom(abs(v))
        naik = [f"{m} ({sel(d23[m])})" for m in URUT_MODEL if d23[m] > 0]
        turun = [f"{m} ({sel(d23[m])})" for m in URUT_MODEL if d23[m] <= 0]
        maks_sel = max(d12.abs().max(), d23.abs().max())
        maks_std = RING["Macro F1 std"].max() * 100
        if maks_sel <= 2 * maks_std:
            penutup = (f"Selisih terbesar hanya {kom(maks_sel)} poin, tidak jauh dari simpangan baku antar-seed "
                       f"(sampai {kom(maks_std)} poin), jadi perbedaan antarskenario kecil.")
        else:
            penutup = (f"Selisih terbesar {kom(maks_sel)} poin, jauh di atas simpangan baku antar-seed "
                       f"(sampai {kom(maks_std)} poin), jadi skenario berpengaruh nyata.")
        if naik and turun:
            teks_clahe = f"CLAHE **tidak konsisten**: naik pada {', '.join(naik)}, tetapi turun pada {', '.join(turun)}."
        elif naik:
            teks_clahe = f"CLAHE **menaikkan** macro F1 pada semua model: {', '.join(naik)}."
        else:
            teks_clahe = f"CLAHE **menurunkan** macro F1 pada semua model: {', '.join(turun)}."
        st.markdown(f"""**Kesimpulan**
- Augmentasi mengubah macro F1 antara {sel(d12.min())} dan {sel(d12.max())} poin; perubahan terbesar pada
  {d12.abs().idxmax()} ({sel(d12[d12.abs().idxmax()])}).
- {teks_clahe}
- {penutup}""")

    st.write("")
    with card(warna="white"):
        judul_kartu("Contoh efek CLAHE", "Kiri: X-ray asli · kanan: setelah CLAHE (kontras lokal lebih tajam)")
        if (FIG / "perbandingan_clahe.png").exists():
            figur(FIG / "perbandingan_clahe.png")

    st.markdown('<h3 class="judul">Eksperimen tambahan</h3>', unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Pretrained vs fine-tuning", "Pembagian per pasien vs acak", "Dua kelas (normal vs pneumonia)",
                              "Protokol Benmalek dkk."])
    with t1:
        pre = pd.read_csv(OUT / "extra" / "pretrained_retrieval.csv")
        s1 = RING[RING["Skenario"] == URUT_SKEN[0]].set_index("Model")
        t = pd.DataFrame({"Model": pre["Model"], "mAP pretrained": pre["mAP"] * 100,
                          "mAP fine-tuning (S1)": [s1.loc[m, "mAP mean"] * 100 for m in pre["Model"]],
                          "P@10 pretrained": pre["P@10"] * 100,
                          "P@10 fine-tuning (S1)": [s1.loc[m, "P@10 mean"] * 100 for m in pre["Model"]],
                          "mAP virus pretrained": pre["mAP Virus"] * 100})
        with card(warna="teal"):
            judul_kartu("Fitur pretrained ImageNet tanpa fine-tuning vs setelah fine-tuning",
                        "Data dan protokol sama; fine-tuning = Skenario 1, rata-rata 3 seed (%)")
            st.dataframe(t, use_container_width=True, hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns[1:]})
            st.markdown(f"Tanpa fine-tuning, mAP hanya **{kom(t['mAP pretrained'].min())}–{kom(t['mAP pretrained'].max())}%**. "
                        f"Fine-tuning menaikkannya menjadi **{kom(t['mAP fine-tuning (S1)'].min())}–"
                        f"{kom(t['mAP fine-tuning (S1)'].max())}%**, sehingga fine-tuning sangat diperlukan.")
    with t2:
        lk = pd.read_csv(OUT / "extra" / "leakage_comparison.csv")
        info = json.loads((OUT / "extra" / "leakage_info.json").read_text())
        with card(warna="teal"):
            judul_kartu("Pembagian per pasien (penelitian ini) vs acak per citra", "Skenario 2, seed 42 (%)")
            t = lk.copy()
            for c in t.columns[2:]:
                t[c] = t[c] * 100
            st.dataframe(t, use_container_width=True, hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns[2:]})
            beda = {m: (g.set_index("Pembagian data")["Macro F1"] * 100) for m, g in lk.groupby("Model", sort=False)}
            beda = {m: s.iloc[1] - s.iloc[0] for m, s in beda.items()}       # acak − per pasien
            sel_f1 = ", ".join(f"{m} {'+' if v >= 0 else '−'}{kom(abs(v))} poin" for m, v in beda.items())
            if all(v > 0 for v in beda.values()):
                dampak = "Kebocoran ini menaikkan nilai pada semua model"
            elif any(v > 0 for v in beda.values()):
                dampak = "Akibatnya nilai bisa terlihat lebih tinggi dari kemampuan sebenarnya, walaupun tidak pada semua model"
            else:
                dampak = "Pada percobaan ini kebocoran tidak menaikkan nilai, tetapi tetap membuat evaluasi tidak adil"
            st.markdown(f"Pada pembagian acak, **{info['test_images_with_patient_in_train']} dari {info['test_images']} "
                        f"citra uji ({kom(info['test_images_with_patient_in_train'] / info['test_images'] * 100)}%)** "
                        f"memiliki foto lain dari pasien yang sama di data latih. Perubahan macro F1 dibanding pembagian "
                        f"per pasien: {sel_f1}. {dampak}, sehingga penelitian ini membagi data per pasien.")
    with t3:
        bc = pd.read_csv(OUT / "extra" / "binary_comparison.csv")
        with card(warna="teal"):
            judul_kartu("Tugas dua kelas: normal vs pneumonia",
                        "Prediksi tiga kelas digabung (bakteri + virus = pneumonia) agar setara dengan referensi utama (%)")
            t = bc.copy()
            for c in t.columns[1:]:
                t[c] = t[c] * 100
            ref = pd.DataFrame([{"Model": "Saranya & Chinnadurai (2025), dikutip dari artikel", "Akurasi": 98.60,
                                 "Presisi": 98.49, "Recall": 97.40, "F1": 98.50}])
            t = pd.concat([ref, t], ignore_index=True)
            st.dataframe(t, use_container_width=True, hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns[1:]})
            st.caption("RF = setelah 2 putaran relevance feedback. Nilai referensi tidak memakai pembagian per pasien.")
    with t4:
        bm = pd.read_csv(OUT / "extra" / "benmalek_protocol.csv")
        with card(warna="teal"):
            judul_kartu("Pembanding tiga kelas: protokol Benmalek dkk. (2025)",
                        "Citra latih dibagi acak 80/20 per citra, 227×227, Adam tanpa augmentasi (%)")
            t = bm.copy()
            for c in t.columns[1:]:
                t[c] = t[c] * 100
            ref = pd.DataFrame([{"Model": "Benmalek dkk. (2025), dilaporkan di artikel", "Akurasi": 95.8}])
            t = pd.concat([ref, t], ignore_index=True)
            st.dataframe(t, use_container_width=True, hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns[1:]})
            st.caption(f"Saat protokol tersebut dijalankan ulang, akurasi yang diperoleh {kom(bm['Akurasi'][0] * 100)}%, "
                       f"{'di bawah' if bm['Akurasi'][0] * 100 < ref['Akurasi'][0] else 'di atas'} "
                       f"{kom(ref['Akurasi'][0])}% yang dilaporkan; metode penelitian ini memperoleh "
                       f"{kom(bm['Akurasi'][1] * 100)}% pada pembagian yang sama.")


# ================================================================ halaman: umpan balik
def halaman_umpan():
    topbar("Umpan balik", "Pengaruh relevance feedback Rocchio terhadap hasil temu kembali")
    petunjuk("""- **Kartu atas**: P@10, mAP, dan mAP kelas virus model terbaik sebelum dan sesudah umpan balik.
- **Grafik**: perubahan setiap putaran, untuk model hasil fine-tuning dan fitur pretrained (tanpa fine-tuning).
- **Cara kerja**: rumus Rocchio dan arti α, β, γ.
- Pada evaluasi ini penandaan ✓ **disimulasikan**: foto berdiagnosis sama dengan kueri dianggap cocok, seolah-olah
  dokter selalu menandai dengan benar. Untuk mencoba sendiri, buka menu **Cari kasus mirip**.""")
    rf = pd.read_csv(OUT / "extra" / "relevance_feedback_summary.csv")
    ft = rf[rf["Fitur"] == "Fine-tuned"].reset_index(drop=True)
    kartu = []
    for kol, label, ik, w in [("P@10", "P@10 (10 hasil teratas benar)", "check", "#7B1C2E"),
                              ("mAP", "mAP seluruh urutan", "target", "#C8962E"),
                              ("mAP Virus", "mAP kelas virus", "dot", WARNA["Virus"])]:
        a, b = ft.loc[0, f"{kol} mean"], ft.loc[2, f"{kol} mean"]
        kartu.append((label, f"{pct(a)} → {pct(b)}", f"tanpa → 2 putaran umpan balik (+{kom((b - a) * 100)} poin)",
                      ik, w, b * 100, True))
    kartu.append(("Putaran 1", pct(ft.loc[1, "P@10 mean"]), "P@10 setelah 1 putaran umpan balik", "refresh", "#0F766E",
                  ft.loc[1, "P@10 mean"] * 100, True))
    baris_kartu(kartu)

    kiri, kanan = st.columns([1.3, 1], gap="medium")
    with card(kiri, "slate"):
        judul_kartu("Perubahan setiap putaran", f"{NAMA_TERBAIK} (rata-rata 3 seed) vs fitur pretrained ImageNet")
        d = rf.melt(["Fitur", "Feedback"], ["P@10 mean", "mAP mean"], var_name="Metrik", value_name="Nilai")
        d["Metrik"] = d["Metrik"].str.replace(" mean", "")
        d["Nilai"] *= 100
        d["Fitur"] = d["Fitur"].map({"Fine-tuned": "Fine-tuning", "Pretrained": "Pretrained (tanpa fine-tuning)"})
        urut = ["Tanpa feedback", "Rocchio 1 putaran", "Rocchio 2 putaran"]
        ch = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5).encode(
            x=alt.X("Feedback:N", sort=urut, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Nilai:Q", title="%", scale=alt.Scale(domain=[40, 100])),
            color=alt.Color("Fitur:N", scale=alt.Scale(range=["#7B1C2E", "#A8A29E"]), title=None),
            strokeDash=alt.StrokeDash("Metrik:N", title=None),
            tooltip=["Fitur", "Metrik", "Feedback", alt.Tooltip("Nilai:Q", format=".1f")])
        st.altair_chart(gaya(ch, 300), use_container_width=True, theme=None)
    with card(kanan, "rose"):
        judul_kartu("Cara kerja Rocchio")
        st.latex(r"q' = \alpha\,q + \beta\,\frac{1}{|R|}\sum_{d\in R} d \;-\; \gamma\,\frac{1}{|N|}\sum_{d\in N} d")
        st.markdown("""- **q**: embedding X-ray yang dicari; **q'**: kueri baru.
- **R**: foto yang ditandai cocok ✓; **N**: foto yang tidak ditandai.
- **α = 1**: bobot kueri awal; **β = 0,75**: menarik kueri ke foto yang cocok; **γ = 0,25**: menjauhkan dari foto
  yang tidak cocok.
- Kueri baru dinormalisasi lalu dicari ulang dengan cosine similarity. Satu putaran = satu kali klik **Cari ulang**.""")

    st.write("")
    with card(warna="white"):
        judul_kartu("Contoh hasil temu kembali", "Bingkai hijau = diagnosis sama dengan foto yang dicari, merah = berbeda")
        if (FIG / "contoh_temu_kembali.png").exists():
            figur(FIG / "contoh_temu_kembali.png")


# ================================================================ halaman: dataset & proses
def halaman_dataset():
    topbar("Dataset & proses", "Ringkasan data dan setiap tahap pengolahan: akuisisi, pembersihan, pembagian, "
                               "pra-proses, pelatihan, evaluasi")
    petunjuk("""- **Kotak atas**: jumlah X-ray per kelas, jumlah pasien, dan duplikat yang dihapus.
- **Pembagian data**: jumlah per kelas di data latih, validasi, dan uji.
- **Tahap pengolahan**: urutan proses dari data mentah sampai sistem temu kembali.
- **Galeri visualisasi**: klik nama tab untuk melihat gambar tiap tahap (contoh data, CLAHE, arsitektur, rancangan,
  kurva pelatihan, confusion matrix, dan contoh hasil).""")
    s = baca_split()
    t = s.loc["Total"]
    dat = info_data()
    minis([("Total X-ray", num(t["Total"]), "setelah pembersihan"), ("Normal", num(t["Normal"]), None),
           ("Pneumonia bakteri", num(t["Bacteria"]), None), ("Pneumonia virus", num(t["Virus"]), None),
           ("Pasien", num(t["Pasien"]), "anak usia 1–5 tahun"),
           ("Duplikat dihapus", num(dat["duplikat_dihapus"]), "hash MD5 identik")])

    kiri, kanan = st.columns([1.15, 1], gap="medium")
    with card(kiri, "slate"):
        judul_kartu("Pembagian data (70 / 15 / 15 per pasien)", f"StratifiedGroupKFold (seed {dat['seed_pembagian']}): proporsi kelas terjaga "
                                                               "dan satu pasien hanya ada di satu bagian")
        d = s.loc[["train", "val", "test"], CLASSES].rename(index={"train": "Latih", "val": "Validasi", "test": "Uji"})
        d = d.reset_index(names="Bagian").melt("Bagian", var_name="Kelas", value_name="Jumlah")
        d["Kelas"] = d["Kelas"].map(LABEL_ID)
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=2, height=26).encode(
            y=alt.Y("Bagian:N", sort=["Latih", "Validasi", "Uji"], title=None),
            x=alt.X("sum(Jumlah):Q", title="Jumlah X-ray"),
            color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(LABEL_ID.values()), range=list(WARNA.values())),
                            title=None),
            order=alt.Order("Kelas:N"), tooltip=["Bagian", "Kelas", "Jumlah"])
        st.altair_chart(gaya(ch, 190), use_container_width=True, theme=None)
        tb = s.rename(index={"train": "Latih", "val": "Validasi", "test": "Uji"},
                      columns={"Bacteria": "Bakteri", "Pasien": "Pasien"}).loc[["Latih", "Validasi", "Uji", "Total"]]
        tb.index.name = "Bagian"
        st.dataframe(tb.map(num), use_container_width=True)
    with card(kanan, "gold"):
        judul_kartu("Tahap pengolahan")
        seeds, n_runs = info_seed()
        uk = dat["ukuran_cache"]
        st.markdown(f"""1. **Akuisisi**: {num(dat['citra_mentah'])} X-ray dada anak (Kermany dkk., 2018), JPEG abu-abu.
   Kelas bakteri/virus dan nomor pasien diambil dari nama file.
2. **Pembersihan**: {num(dat['duplikat_dihapus'])} citra identik (hash MD5 sama) dihapus → {num(dat['citra_bersih'])} citra.
3. **Pembagian**: per pasien 70/15/15 agar tidak ada kebocoran data.
4. **Pra-proses**: abu-abu {uk}×{uk} (disimpan sebagai cache), lalu 224×224 dan normalisasi ImageNet. Skenario 3: CLAHE.
5. **Augmentasi** (Skenario 2 dan 3, hanya data latih): rotasi, geser, skala, terang, kontras.
6. **Fine-tuning**: {RING['Model'].nunique()} CNN × {RING['Skenario'].nunique()} skenario × {len(seeds)} seed
   = {n_runs} model.
7. **Evaluasi**: klasifikasi (akurasi, macro F1, AUC) dan temu kembali (P@10, mAP) pada data uji.
8. **Temu kembali**: embedding data latih disimpan sebagai arsip; kueri dicari dengan cosine similarity dan
   diperbaiki dengan Rocchio.""")

    st.markdown('<h3 class="judul">Galeri visualisasi</h3>', unsafe_allow_html=True)
    tag, seed = seed_terpilih(BEST["scenario"], BEST["model"])
    d_best = run_dir(BEST["scenario"], BEST["model"], tag)
    galeri = [("Dataset", [(FIG / "contoh_dataset.png", "Contoh X-ray tiap kelas"),
                           (FIG / "distribusi_kelas.png", "Distribusi kelas")]),
              ("Pra-proses", [(FIG / "perbandingan_clahe.png", "X-ray asli dan setelah CLAHE")]),
              ("Rancangan", [(FIG / "rancangan_penelitian.png", "Rancangan penelitian")]),
              ("Arsitektur", [(FIG / "arsitektur_model1_mobilenetv2.png", "MobileNetV2"),
                              (FIG / "arsitektur_model2_efficientnetb0.png", "EfficientNet-B0"),
                              (FIG / "arsitektur_model3_densenet121.png", "DenseNet121")]),
              ("Pelatihan", [(d_best / "curves.png", f"Kurva pelatihan model terbaik (seed {seed})")]),
              ("Evaluasi", [(d_best / "confusion_matrix.png", f"Confusion matrix model terbaik (seed {seed})"),
                            (FIG / "perbandingan_skenario.png", "Perbandingan skenario")]),
              ("Temu kembali", [(FIG / "contoh_temu_kembali.png", "Contoh hasil temu kembali")])]
    tabs = st.tabs([g for g, _ in galeri])
    for tab, (_, isi) in zip(tabs, galeri):
        with tab:
            for path, cap in isi:
                if path.exists():
                    with card(warna="white"):
                        judul_kartu(cap)
                        figur(path)


# ================================================================ halaman: panduan
def halaman_panduan():
    topbar("Panduan penggunaan", "Langkah memakai sistem, arti angka, dan pertanyaan umum")
    arsip = num(len(g_lab))
    ars = info_arsitektur()
    seeds, _ = info_seed()
    f1k = rentang_f1_kelas()
    embed_teks = ", ".join(f"{num(ars[m]['embed'])} angka untuk {m}" for m in URUT_MODEL)
    rentang = lambda c, d=0: f"{kom(f1k[c][0], d)}–{kom(f1k[c][1], d)}%"
    with card():
        t1, t2, t3, t4, t5 = st.tabs(["Mulai cepat", "Langkah per menu", "Arti angka & istilah",
                                      "Memilih model", "Pertanyaan umum & batasan"])

        with t1:
            st.markdown("""#### Mencari kasus mirip dalam 4 langkah
1. Buka menu **Cari kasus mirip** di sebelah kiri.
2. Di kotak **1 · X-ray**, pilih **Pilih contoh foto** lalu pilih satu foto, atau pilih **Unggah file sendiri**
   lalu unggah X-ray dada anak (JPG/JPEG/PNG).
3. Lihat **2 · Perkiraan sistem** (tebakan diagnosis) dan **3 · Kasus paling mirip dari arsip** (foto lama yang mirip
   beserta diagnosisnya).
4. Centang **Cocok ✓** pada foto yang sesuai, lalu klik **Cari ulang dengan umpan balik**. Ulangi bila perlu.

Untuk memeriksa banyak X-ray sekaligus, gunakan menu **Uji banyak foto**.""")
            if st.button("Buka Cari kasus mirip", icon=":material/arrow_forward:", type="primary"):
                pindah("cari")
            st.info("Sistem ini adalah alat bantu pembanding kasus untuk tenaga kesehatan, bukan pengganti diagnosis "
                    "dokter.", icon=":material/info:")

        with t2:
            st.markdown(f"""#### Utama
- **Dashboard**: ringkasan dataset, peringkat 9 model, cara kerja sistem, dan kinerja model terbaik.

#### Pengujian
**Cari kasus mirip** (satu X-ray):

| Bagian | Yang dilakukan |
|---|---|
| **1 · X-ray** | *Pilih contoh foto*: 12 foto data uji (4 per kelas), diagnosis asli ikut ditampilkan. *Unggah file sendiri*: X-ray dada anak tampak depan, JPG/JPEG/PNG. |
| **Model** | Pilih model CNN dan skenario. Bawaan {NAMA_TERBAIK} ⭐ (terbaik). Mengganti model memulai pencarian baru. |
| **Pengaturan** | Jumlah foto yang ditampilkan (5, 10, 15, atau 20) dan bobot umpan balik α, β, γ. Biarkan nilai bawaan bila ragu. |
| **2 · Perkiraan sistem** | Persentase keyakinan model untuk tiap kelas; kelas tertinggi adalah tebakan. Kalimat di bawahnya: berapa kasus termirip yang diagnosisnya sama. |
| **3 · Kasus paling mirip** | Foto dari arsip, urut dari paling mirip. Tiap foto berisi peringkat, diagnosis, dan nilai kemiripan. |
| **Cocok ✓** | Centang foto yang menurut Anda sesuai. Yang tidak dicentang dianggap tidak cocok. |
| **Cari ulang dengan umpan balik** | Memperbaiki pencarian berdasarkan centang (algoritma Rocchio). Judul kotak 3 menampilkan jumlah putaran. |
| **Kembali ke pencarian awal** | Menghapus semua umpan balik dan kembali ke hasil pertama. |

**Uji banyak foto**: pilih 12 contoh data uji atau unggah hingga 30 X-ray, klik **Proses**, lalu unduh tabel hasilnya (CSV).

#### Model
- **Model yang dipakai**: penjelasan 3 CNN, 3 skenario, konfigurasi pelatihan, dan hasil tiap model.
- **Performa model**: grafik dan tabel peringkat 9 model, lalu confusion matrix, kinerja per kelas, dan kurva
  pelatihan untuk model yang dipilih.
- **Perbandingan skenario**: efek augmentasi dan CLAHE, serta eksperimen tambahan.
- **Umpan balik**: hasil relevance feedback Rocchio dan cara kerjanya.

#### Data
- **Dataset & proses**: jumlah data, pembagian, tahap pengolahan, dan galeri gambar.

#### Bantuan
- **Panduan penggunaan** (halaman ini) dan **Tentang sistem** (judul penelitian dan sumber).""")

        with t3:
            st.markdown(f"""| Istilah | Arti |
|---|---|
| **Arsip** | {arsip} X-ray data latih yang sudah diketahui diagnosisnya. Hasil pencarian selalu diambil dari sini. |
| **Kemiripan** | *Cosine similarity* antara ciri foto yang dicari dan ciri foto arsip. Makin mendekati 1, makin mirip. |
| **Ciri / embedding** | Deretan angka hasil model CNN yang mewakili isi gambar ({embed_teks}). |
| **Perkiraan sistem** | Persentase keyakinan model untuk tiap kelas. Jumlah ketiganya 100%. |
| **Akurasi** | Persentase X-ray uji yang kelasnya ditebak benar. |
| **Macro F1** | Rata-rata F1 ketiga kelas. F1 menggabungkan ketepatan (presisi) dan kelengkapan (recall) tebakan. Dipakai karena jumlah data tiap kelas tidak seimbang. |
| **Macro AUC** | Kemampuan model memisahkan tiap kelas dari kelas lain pada semua ambang; 100% = sempurna. |
| **P@10** | Dari 10 hasil teratas, berapa persen yang diagnosisnya sama dengan foto yang dicari. |
| **mAP** | Ukuran seberapa tinggi foto berdiagnosis sama muncul di seluruh urutan hasil, bukan hanya 10 teratas. |
| **Skenario 1, 2, 3** | Cara melatih model: 1 = foto asli; 2 = ditambah augmentasi (foto latih diputar ±10°, digeser, diperbesar/diperkecil, serta diubah terang dan kontrasnya secara acak; tanpa dibalik kiri-kanan karena letak jantung tidak simetris); 3 = CLAHE (penajaman kontras) + augmentasi. |
| **Seed** | Angka acak awal pelatihan. Tiap model dilatih {len(seeds)} kali (seed {', '.join(map(str, seeds))}); nilai yang ditampilkan adalah rata-ratanya. |
| **Umpan balik (Rocchio)** | Pencarian digeser mendekati foto yang dicentang dan menjauhi yang tidak dicentang: q' = α·q + β·rata-rata(cocok) − γ·rata-rata(tidak cocok). |
| **α, β, γ** | Bobot rumus di atas. Bawaan α = 1, β = 0,75, γ = 0,25. |""")

        with t4:
            tabel = RING[["Skenario", "Model", "Akurasi mean", "Macro F1 mean", "P@10 mean", "mAP mean"]].copy()
            for c in tabel.columns[2:]:
                tabel[c] = tabel[c] * 100
            tabel.columns = ["Skenario", "Model", "Akurasi (%)", "Macro F1 (%)", "P@10 (%)", "mAP (%)"]
            st.markdown("Semua 9 kombinasi model × skenario bisa dipilih di halaman **Cari kasus mirip** dan **Uji banyak "
                        "foto**. Nilai di bawah adalah rata-rata 3 kali pelatihan pada data uji; sel yang disorot adalah "
                        "nilai tertinggi tiap kolom.")
            st.dataframe(tabel.style.highlight_max(subset=tabel.columns[2:], color="#F6D7DD")
                         .format(lambda v: kom(v), subset=tabel.columns[2:]),
                         use_container_width=True, hide_index=True)
            juga_top = [n for c, n in [("Macro F1 mean", "*macro F1* uji"), ("mAP mean", "mAP")]
                        if RING[c].max() == TERBAIK[c]]
            catatan = (f"lalu terbukti juga memiliki {' dan '.join(juga_top)} tertinggi." if juga_top else
                       "walaupun pada data uji ada model lain yang sedikit lebih tinggi.")
            st.markdown(f"""- **Untuk pemakaian biasa**, gunakan bawaan **{MODEL_LABELS[BEST['model']]}
  {SKEN_PENDEK[TERBAIK['Skenario']].split()[0].replace('S', 'Skenario ')} ⭐**. Model ini dipilih
  dengan aturan yang ditetapkan sejak awal: rata-rata *macro F1* data **validasi** tertinggi ({pct(TERBAIK['Val Macro F1 mean'])}),
  {catatan}
- **Selisih antarmodel kecil** (macro F1 {kom(RING['Macro F1 mean'].min() * 100, 0)}–{kom(RING['Macro F1 mean'].max() * 100, 0)}%),
  jadi model lain tetap layak dicoba untuk membandingkan hasil.
- Model yang tampil di aplikasi untuk tiap kombinasi adalah hasil pelatihan (seed) dengan *macro F1* validasi tertinggi.""")

        with t5:
            st.markdown(f"""#### Pertanyaan umum
**Kenapa perkiraan sistem berbeda dengan diagnosis mayoritas foto termirip?**
Keduanya dihitung terpisah: perkiraan berasal dari lapisan klasifikasi model, sedangkan foto termirip berasal dari
perbandingan ciri gambar. Jika keduanya berbeda, kasus tersebut patut diperiksa lebih teliti.

**Kenapa hasilnya berubah saat model diganti?**
Setiap model menghasilkan ciri gambar yang berbeda, sehingga urutan foto termirip juga berbeda.

**Apakah foto yang saya unggah disimpan?**
Tidak. Foto hanya diproses di memori selama halaman dibuka dan tidak disimpan ke arsip.

**Bolehkah mengunggah X-ray orang dewasa atau gambar lain?**
Sistem tetap akan menampilkan hasil, tetapi hasilnya **tidak dapat dipercaya**, karena model hanya dilatih dengan X-ray
dada anak usia 1–5 tahun tampak depan.

**Kenapa aplikasi lambat saat pertama dibuka atau saat ganti model?**
Model perlu dimuat dulu ke memori server, biasanya beberapa detik. Jika aplikasi lama tidak dibuka, server "tidur" dan
butuh 1–3 menit untuk menyala lagi.

#### Batasan sistem
- Membedakan **pneumonia bakteri dan virus** masih sulit: *F1* kelas virus hanya {rentang('Virus')} pada
  {len(TERSEDIA)} model, karena pola keduanya pada X-ray sering mirip. Kelas normal jauh lebih mudah dikenali
  (*F1* {rentang('Normal')}).
- Data berasal dari **satu rumah sakit** (Guangzhou Women and Children's Medical Center), sehingga hasil pada X-ray dari
  alat atau rumah sakit lain bisa berbeda.
- Sistem **tidak menolak** gambar yang bukan X-ray dada; pengguna harus memastikan sendiri foto yang diunggah sesuai.
- Hasil hanya sebagai **pembanding kasus**; keputusan diagnosis tetap di tangan dokter.""")


# ================================================================ halaman: tentang
def halaman_tentang():
    topbar("Tentang sistem", "Judul penelitian, cara kerja, dan sumber")
    petunjuk("""Halaman ini berisi **judul penelitian**, **cara kerja sistem** dalam 4 langkah, dan **sumber utama**
(dataset, referensi, dan model). Tidak ada yang perlu diisi. Untuk langkah memakai aplikasi, buka menu
**Panduan penggunaan**.""")
    st.markdown("""<div class="hero"><small>FINAL PROJECT TEMU KEMBALI CITRA · INFORMATIKA UMM</small>
<h1>Temu Kembali Citra X-Ray Dada Berbasis Konten untuk Pendukung Diagnosis Pneumonia Bakteri dan Virus pada Anak
Menggunakan Fine-Tuning CNN dan Relevance Feedback</h1></div>""", unsafe_allow_html=True)
    c = st.columns(2)
    with card(c[0], "rose"):
        st.markdown("""**Cara kerja**
1. X-ray diubah ukurannya menjadi 224×224 piksel.
2. Model CNN yang sudah dilatih ulang mengambil ciri gambar menjadi deretan angka.
3. Angka itu dibandingkan dengan seluruh arsip (cosine similarity), lalu kasus termirip ditampilkan.
4. Foto yang ditandai cocok dipakai untuk memperbaiki pencarian (algoritma Rocchio).""")
    with card(c[1], "gold"):
        st.markdown("""**Sumber utama**
- Dataset: Kermany dkk., *Cell*, 2018
- Referensi utama: Saranya & Chinnadurai, *Scientific Reports*, 2025
- Pembanding 3 kelas: Benmalek dkk., *Research on Biomedical Engineering*, 2025
- Model: MobileNetV2 (2018), EfficientNet (2019), DenseNet (2017)""")
    st.warning("Sistem ini adalah alat bantu pembanding kasus, bukan pengganti diagnosis dokter.")


{"dashboard": halaman_dashboard, "cari": halaman_cari, "batch": halaman_batch, "model": halaman_model,
 "performa": halaman_performa, "skenario": halaman_skenario, "umpan": halaman_umpan, "dataset": halaman_dataset,
 "panduan": halaman_panduan, "tentang": halaman_tentang}[st.session_state.page]()
