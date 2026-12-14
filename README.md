<p align="center"><img src="assets/logo.png" alt="Logo X-Ray Pneumonia" width="110"></p>

# Temu Kembali Citra X-Ray Dada Anak untuk Pendukung Diagnosis Pneumonia Bakteri dan Virus

**Content-Based Image Retrieval (CBIR) dengan fine-tuning CNN dan relevance feedback Rocchio**

Final project mata kuliah Temu Kembali Citra, Informatika, Universitas Muhammadiyah Malang (2026).

🔗 **Coba aplikasinya:** <https://temukembalicitra.streamlit.app>

Sistem ini menerima satu X-ray dada anak, lalu mencari X-ray lama yang **paling mirip** dari arsip kasus yang sudah
diketahui diagnosisnya: **normal, pneumonia bakteri, atau pneumonia virus**. Hasilnya bisa dipakai tenaga kesehatan
sebagai pembanding kasus. Pengguna juga bisa menandai hasil yang cocok, lalu sistem memperbaiki pencariannya
(*relevance feedback*).

> ⚠️ Sistem ini adalah alat bantu pembanding kasus untuk penelitian dan pembelajaran, **bukan** pengganti diagnosis
> dokter.

![Dashboard](docs/tampilan/01_dashboard.jpg)

---

## Daftar isi

1. [Cara kerja singkat](#1-cara-kerja-singkat)
2. [Hasil utama](#2-hasil-utama)
3. [Mencoba aplikasi tanpa instalasi](#3-mencoba-aplikasi-tanpa-instalasi)
4. [Isi dashboard per menu](#4-isi-dashboard-per-menu)
5. [Struktur folder](#5-struktur-folder)
6. [Menjalankan dashboard di komputer sendiri](#6-menjalankan-dashboard-di-komputer-sendiri)
7. [Mengulang penelitian dari awal](#7-mengulang-penelitian-dari-awal)
8. [Detail metode](#8-detail-metode)
9. [Batasan](#9-batasan)
10. [Referensi dan lisensi data](#10-referensi-dan-lisensi-data)

---

## 1. Cara kerja singkat

```mermaid
flowchart LR
    A[X-ray dada anak] --> B[Pra-proses<br/>abu-abu 256x256 → 224x224<br/>CLAHE untuk Skenario 3]
    B --> C[CNN hasil fine-tuning<br/>MobileNetV2 / EfficientNet-B0 / DenseNet121]
    C --> D[Embedding<br/>keluaran Global Average Pooling]
    D --> E[Cosine similarity<br/>dengan 4.030 X-ray arsip]
    E --> F[10 kasus termirip<br/>+ diagnosisnya]
    F -->|pengguna menandai yang cocok| G[Rocchio<br/>perbarui kueri]
    G --> E
```

| Tahap | Penjelasan |
|---|---|
| **Fine-tuning CNN** | Tiga CNN *pretrained* ImageNet dilatih ulang pada X-ray untuk klasifikasi 3 kelas. Setelah dilatih, keluaran *Global Average Pooling* dipakai sebagai vektor ciri (*embedding*) gambar. |
| **Arsip pencarian** | Embedding 4.030 X-ray data latih disimpan di `gallery.npz` beserta diagnosisnya. |
| **Pencarian** | Embedding X-ray kueri dibandingkan dengan seluruh arsip memakai *cosine similarity*; hasil diurutkan dari yang paling mirip. |
| **Relevance feedback** | Pengguna mencentang hasil yang cocok. Kueri diperbarui dengan rumus Rocchio `q' = α·q + β·rata-rata(cocok) − γ·rata-rata(tidak cocok)` (α = 1; β = 0,75; γ = 0,25), lalu pencarian diulang. |

## 2. Hasil utama

Diuji pada 915 X-ray data uji yang dibagi **per pasien**; nilai adalah rata-rata 3 kali pelatihan (seed 42, 7, 123).
Model terbaik dipilih berdasarkan *macro F1* data **validasi** (data uji tidak dipakai memilih):
**DenseNet121 + CLAHE + augmentasi (Skenario 3)**, macro F1 validasi 84,5%.

| Ukuran | Hasil |
|---|---|
| Akurasi 3 kelas | 80,6 ± 1,7% |
| Macro F1 3 kelas | 80,8 ± 1,0% |
| mAP temu kembali | 83,7 ± 2,3% (fitur pretrained tanpa fine-tuning: 52,5%) |
| P@10 tanpa → dengan 2 putaran relevance feedback | 80,3% → 86,3% |
| mAP tanpa → dengan 2 putaran relevance feedback | 83,7% → 87,6% |
| Normal vs pneumonia (pembanding Saranya & Chinnadurai, 2025) | akurasi 97,7%, presisi 99,0%, recall 97,9%, F1 98,5% |

Hasil semua kombinasi (macro F1 uji, rata-rata 3 seed):

| Model | Skenario 1 (Original) | Skenario 2 (Augmentasi) | Skenario 3 (CLAHE + Augmentasi) |
|---|---|---|---|
| MobileNetV2 | 80,2% | 80,3% | 79,8% |
| EfficientNet-B0 | 79,5% | 82,0% | 80,5% |
| DenseNet121 | 80,5% | 80,5% | **80,8%** ⭐ |

⭐ = model terbaik menurut data validasi. Selisih antarkombinasi kecil (sekitar 1–2 poin, setara simpangan baku
antar-seed). Semua angka di atas berasal dari notebook di [`codeocean/code/`](codeocean/code/); rinciannya ada di
folder [`codeocean/results/extra/`](codeocean/results/extra/).

## 3. Mencoba aplikasi tanpa instalasi

1. Buka <https://temukembalicitra.streamlit.app>. Jika aplikasi lama tidak dibuka, server "tidur" dan butuh
   1–3 menit untuk menyala lagi; klik tombol **"Yes, get this app back up!"** bila muncul.
2. Unduh contoh X-ray dari folder [`contoh_foto_uji/`](contoh_foto_uji/). Isinya 15 X-ray data uji (5 normal,
   5 pneumonia bakteri, 5 pneumonia virus) yang **tidak ada** di arsip pencarian:

   | Kelas | File |
   |---|---|
   | Normal | `normal_1.jpeg` … `normal_5.jpeg` |
   | Pneumonia bakteri | `bakteri_1.jpeg` … `bakteri_5.jpeg` |
   | Pneumonia virus | `virus_1.jpeg` … `virus_5.jpeg` |

3. Unggah satu foto di menu **Cari kasus mirip**, atau beberapa foto sekaligus di menu **Uji banyak foto**.
   Aplikasi juga sudah menyediakan 12 contoh data uji bawaan, jadi bisa dicoba tanpa mengunggah apa pun.

## 4. Isi dashboard per menu

### 4.0 Halaman pembuka

Saat aplikasi pertama kali dibuka, muncul halaman pembuka berisi logo, judul penelitian, ringkasan angka (jumlah
X-ray, jumlah model, macro F1 terbaik), dan tiga fitur utama. Klik **Masuk ke Dashboard** untuk masuk ke dashboard,
atau **Langsung cari kasus mirip** untuk langsung ke halaman pencarian.

![Halaman pembuka](docs/tampilan/00_halaman_pembuka.jpg)

Setelah masuk, menu ada di samping kiri dan dikelompokkan menjadi **Utama, Pengujian, Model, Data,** dan **Bantuan**. Setiap kelompok
bisa dilipat lewat tanda panah di samping namanya. Di bagian atas setiap halaman ada kotak merah
**"Cara memakai halaman ini"** yang berisi petunjuk singkat. Kotak **Model aktif** di bawah menu menunjukkan model
yang sedang dipakai.

### 4.1 Utama › Dashboard

Ringkasan seluruh sistem dalam satu halaman.

- **8 kartu angka**: total X-ray (5.824), jumlah per kelas, ukuran arsip pencarian (4.030), jumlah model yang dilatih
  (27 = 3 CNN × 3 skenario × 3 seed), model terbaik, dan macro F1 uji model terbaik.
- **Pembagian data**: diagram donat latih/validasi/uji beserta jumlah pasien.
- **Peringkat 9 model**: macro F1 uji setiap kombinasi model × skenario, diurutkan dari yang tertinggi.
- **Cara kerja sistem**: 5 langkah dari input X-ray sampai umpan balik.
- **Model yang digunakan**: ringkasan 3 CNN (jumlah parameter, panjang embedding, hasil terbaik).
- **Macro F1 uji per skenario** dan **kinerja per kelas model terbaik** (F1 tiap kelas, jumlah prediksi benar, jumlah
  bakteri ↔ virus yang tertukar).

### 4.2 Pengujian › Cari kasus mirip

Halaman utama untuk mencari kasus mirip dari **satu** X-ray.

![Cari kasus mirip](docs/tampilan/02_cari_kasus_mirip.jpg)

| Bagian | Fungsi |
|---|---|
| **1 · X-ray** | Pilih **Pilih contoh foto** (12 X-ray data uji, diagnosis aslinya ikut ditampilkan) atau **Unggah file sendiri** (JPG/JPEG/PNG, X-ray dada anak tampak depan). |
| **Model** | Pilih model CNN dan skenario. Bawaan: model terbaik ⭐ (DenseNet121 Skenario 3). Kesembilan kombinasi bisa dipilih; mengganti model memulai pencarian baru. |
| **Pengaturan** | Jumlah foto yang ditampilkan (5–20) dan bobot Rocchio α, β, γ. Sebaiknya biarkan nilai bawaan. |
| **2 · Perkiraan sistem** | X-ray setelah pra-proses, persentase keyakinan model untuk tiap kelas, dan berapa dari kasus termirip yang diagnosisnya sama. |
| **3 · Kasus paling mirip** | Foto dari arsip, urut dari yang paling mirip, lengkap dengan diagnosis dan nilai kemiripan (mendekati 1 = sangat mirip). |
| **Cocok ✓** | Centang foto yang menurut Anda sesuai. Foto yang tidak dicentang dianggap tidak cocok. |
| **Cari ulang dengan umpan balik** | Menjalankan Rocchio lalu mencari ulang. Bisa diulang beberapa putaran; jumlah putaran tampil di judul kotak 3. |
| **Kembali ke pencarian awal** | Menghapus semua umpan balik. |

### 4.3 Pengujian › Uji banyak foto

Memeriksa **beberapa** X-ray sekaligus dan mengunduh hasilnya.

![Uji banyak foto](docs/tampilan/03_uji_banyak_foto.jpg)

1. Pilih **12 contoh data uji** atau **Unggah beberapa file** (maksimal 30 X-ray; tahan Ctrl untuk memilih banyak file).
2. Pilih model bila perlu, lalu klik **Proses**.
3. Tabel hasil berisi untuk setiap foto: gambar kecil, nama file, **perkiraan sistem** dan keyakinannya,
   **diagnosis mayoritas dari 10 kasus termirip**, dan **kemiripan tertinggi**. Untuk contoh data uji ada juga
   **diagnosis asli** dan kolom **sesuai?** (✓/✗).
4. Kotak di atas tabel merangkum jumlah perkiraan per kelas dan jumlah tebakan yang sesuai.
5. Klik **Unduh hasil (CSV)** untuk menyimpan tabel.

### 4.4 Model › Model yang dipakai

Penjelasan tiga CNN dan cara melatihnya.

![Model yang dipakai](docs/tampilan/04_model_yang_dipakai.jpg)

- **Kartu model**: MobileNetV2 (2,2 juta parameter, embedding 1.280), EfficientNet-B0 (4,0 juta, 1.280), DenseNet121
  (7,0 juta, 1.024).
- **Skenario eksperimen**: perbedaan Skenario 1 (original), 2 (augmentasi), dan 3 (CLAHE + augmentasi).
- **Konfigurasi pelatihan**: optimizer, learning rate, batch, epoch, early stopping, bobot kelas, perangkat.
- **Tab per model**: penjelasan singkat arsitektur dan tabel hasil di ketiga skenario (akurasi, macro F1 ± simpangan
  baku, F1 validasi, P@10, mAP).

### 4.5 Model › Performa model

Perbandingan kinerja 9 model secara rinci.

![Performa model](docs/tampilan/05_performa_model.jpg)

- **Kotak atas**: ringkasan model terbaik (akurasi, macro F1, F1 validasi, mAP, P@10).
- **Pilihan metrik**: Macro F1, Akurasi, Macro AUC, P@10, mAP, atau F1 validasi. Grafik batang menampilkan 9 model;
  garis tipis = ± simpangan baku 3 seed.
- **Tabel peringkat**: semua metrik, diurutkan berdasarkan F1 validasi (aturan pemilihan model terbaik).
- **Detail model**: pilih model dan skenario untuk melihat **confusion matrix**, presisi/recall/F1 per kelas, dan
  **kurva pelatihan** (loss serta akurasi/F1 validasi per epoch, dengan garis epoch terbaik).

### 4.6 Model › Perbandingan skenario

Pengaruh augmentasi dan CLAHE, serta eksperimen pendukung.

![Perbandingan skenario](docs/tampilan/06_perbandingan_skenario.jpg)

- **Kartu atas**: rata-rata perubahan macro F1 karena augmentasi (S1 → S2) dan CLAHE (S2 → S3).
- **Grafik titik** macro F1 per skenario dan **tabel selisih** per model, beserta kesimpulannya.
- **Contoh efek CLAHE** pada X-ray normal, bakteri, dan virus.
- **4 tab eksperimen tambahan**:
  - *Pretrained vs fine-tuning*: fitur ImageNet tanpa fine-tuning hanya mencapai mAP 52–54%.
  - *Pembagian per pasien vs acak*: efek kebocoran data bila satu pasien muncul di data latih dan uji.
  - *Dua kelas (normal vs pneumonia)*: pembanding dengan Saranya & Chinnadurai (2025).
  - *Protokol Benmalek dkk.*: hasil saat protokol Benmalek dkk. (2025) dijalankan ulang.

### 4.7 Model › Umpan balik

Hasil evaluasi relevance feedback Rocchio.

![Umpan balik](docs/tampilan/07_umpan_balik.jpg)

- **Kartu atas**: P@10, mAP, dan mAP kelas virus sebelum dan sesudah 2 putaran umpan balik.
- **Grafik per putaran**: perbandingan model hasil fine-tuning dengan fitur pretrained tanpa fine-tuning.
- **Cara kerja Rocchio**: rumus dan arti α, β, γ.
- **Contoh hasil temu kembali**: bingkai hijau = diagnosis sama dengan kueri, merah = berbeda.

Pada evaluasi ini penandaan "cocok" disimulasikan: hasil yang diagnosisnya sama dengan kueri dianggap cocok.

### 4.8 Data › Dataset & proses

Ringkasan data dan setiap tahap pengolahan.

![Dataset & proses](docs/tampilan/08_dataset_proses.jpg)

- **Kotak atas**: jumlah X-ray per kelas, jumlah pasien (3.117), dan duplikat yang dihapus (32).
- **Pembagian data**: grafik dan tabel jumlah per kelas di data latih, validasi, dan uji.
- **Tahap pengolahan**: 8 langkah dari akuisisi data sampai sistem temu kembali.
- **Galeri visualisasi** (7 tab): contoh dataset dan distribusi kelas, efek CLAHE, rancangan penelitian, arsitektur
  3 model, kurva pelatihan, confusion matrix, dan contoh hasil temu kembali.

### 4.9 Bantuan › Panduan penggunaan

![Panduan penggunaan](docs/tampilan/09_panduan.jpg)

Lima tab: **Mulai cepat** (4 langkah mencari kasus mirip), **Langkah per menu**, **Arti angka & istilah**
(kemiripan, macro F1, P@10, mAP, skenario, seed, Rocchio), **Memilih model** (tabel 9 model), dan
**Pertanyaan umum & batasan**.

### 4.10 Bantuan › Tentang sistem

Judul penelitian, cara kerja sistem dalam 4 langkah, dan sumber utama (dataset, referensi, model).

![Tentang sistem](docs/tampilan/10_tentang.jpg)

## 5. Struktur folder

```
├── app.py                     aplikasi dashboard Streamlit (membaca hasil dari codeocean/results)
├── requirements.txt           library untuk dashboard (PyTorch CPU; dipakai Streamlit Cloud)
├── requirements-gpu.txt       library untuk menjalankan notebook dengan GPU (PyTorch CUDA 12.4)
├── .streamlit/config.toml     tema warna dan pengaturan server Streamlit
├── assets/                    logo aplikasi (logo.svg dan logo.png)
├── codeocean/                 kode penelitian (notebook) dan hasilnya; juga isi capsule Code Ocean
│   ├── code/
│   │   ├── 00_Fungsi_Bersama.ipynb             pengaturan dan semua fungsi (model, pelatihan, evaluasi, Rocchio)
│   │   ├── 01_Persiapan_Data.ipynb             label, hapus duplikat, pembagian per pasien, cache citra
│   │   ├── 02_Pelatihan_Model.ipynb            fine-tuning 27 model dan pemilihan model terbaik
│   │   ├── 03_Evaluasi_dan_Temu_Kembali.ipynb  evaluasi model terbaik dan relevance feedback
│   │   ├── 04_Eksperimen_Pendukung.ipynb       pretrained, kebocoran data, Saranya, Benmalek, folder bawaan
│   │   ├── run                                 script Code Ocean: menjalankan notebook 01 → 04
│   │   └── requirements.txt                    library untuk Code Ocean
│   └── results/
│       ├── data/              pembagian data, ringkasannya, dan gambar demo untuk dashboard online
│       ├── runs/<skenario>__<model>[__seedN]/   hasil tiap pelatihan
│       ├── extra/             rangkuman 3 seed dan hasil eksperimen pendukung
│       ├── figures/           gambar untuk laporan dan dashboard
│       └── best_run.json      model terbaik yang dipakai dashboard
├── contoh_foto_uji/           15 X-ray untuk mencoba dashboard
├── docs/tampilan/             tangkapan layar dashboard untuk README ini
└── referensi/referensi.bib    daftar pustaka (BibTeX)
```

Isi folder satu run di `codeocean/results/runs/`:

| File | Isi |
|---|---|
| `best.pt` | bobot model pada epoch terbaik |
| `gallery.npz` | embedding arsip (data latih), label, dan nama file |
| `config.json` | pengaturan pelatihan (epoch, lr, bobot kelas, seed, perangkat, waktu) |
| `metrics.json` | metrik klasifikasi dan temu kembali pada data uji |
| `history.csv` | loss dan akurasi/F1 per epoch |
| `per_class.csv`, `confusion_matrix.csv` | metrik per kelas dan confusion matrix |
| `curves.png`, `confusion_matrix.png` | grafik kurva pelatihan dan confusion matrix |

Bobot `best.pt` dan `gallery.npz` hanya disertakan untuk **9 run yang dipakai dashboard**: untuk tiap kombinasi
model × skenario, seed dengan macro F1 validasi tertinggi (±240 MB). Bobot run lain tidak diunggah karena besar,
tetapi semua metriknya tetap ada di `codeocean/results/`.

## 6. Menjalankan dashboard di komputer sendiri

Cara ini **tidak perlu mengunduh dataset dan tidak perlu GPU**. Semua yang dibutuhkan dashboard sudah ada di
repositori.

**Kebutuhan:** Python 3.11 dan Git.

```bash
# 1. Unduh repositori
git clone https://github.com/Marcelasetiawan/Temu-Kembali-Citra.git
cd Temu-Kembali-Citra

# 2. Buat lingkungan Python
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell: .venv\Scripts\Activate.ps1)
# source .venv/bin/activate       # Linux / macOS

# 3. Instal library (PyTorch versi CPU)
pip install -r requirements.txt

# 4. Jalankan dashboard
python -m streamlit run app.py
```

Dashboard terbuka di <http://localhost:8501>.

**Catatan:**

- Pemantauan file dimatikan (`fileWatcherType = "none"` di `.streamlit/config.toml`) supaya aplikasi tidak error di
  Streamlit Cloud. Akibatnya, setiap kali `app.py` diubah, hentikan server (**Ctrl + C**) lalu jalankan lagi.
- Semua angka, model, dan gambar di dashboard dibaca dari `codeocean/results/`. Jika notebook dijalankan ulang,
  dashboard ikut berubah tanpa mengubah `app.py`.
- Jika folder `codeocean/results/cache/` ada (hasil notebook 01), dashboard memakai gambar dari sana. Jika tidak,
  dashboard memakai gambar ringan di `codeocean/results/data/demo/`. Embedding tetap dari `gallery.npz`, jadi hasil
  pencariannya sama.

### Deploy ke Streamlit Community Cloud

1. Masuk ke <https://share.streamlit.io> dengan akun GitHub.
2. **Create app** → pilih repositori ini, branch `main`, main file `app.py`.
3. Di **Advanced settings**, pilih Python **3.11**, lalu **Deploy**.
4. Setiap kali ada perubahan yang di-push, buka **Manage app → ⋮ → Reboot app** supaya versi baru dimuat.

## 7. Mengulang penelitian dari awal

### 7.1 Instal library (dengan GPU)

Disarankan memakai GPU NVIDIA. Penelitian ini memakai RTX 4050 Laptop 6 GB; pelatihan 27 model memakan waktu sekitar
3 jam, ditambah ±30 menit untuk eksperimen pendukung.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124
pip install jupyter
```

### 7.2 Unduh dataset

Dataset X-ray dada anak Kermany dkk. (2018), ±1,2 GB:
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) atau
[Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2). Ekstrak ke folder utama sehingga strukturnya:

```
data pneumonia/chest_xray/train/NORMAL/      train/PNEUMONIA/
data pneumonia/chest_xray/val/NORMAL/        val/PNEUMONIA/
data pneumonia/chest_xray/test/NORMAL/       test/PNEUMONIA/
```

### 7.3 Jalankan notebook

Seluruh penelitian ada dalam notebook di folder `codeocean/code/`. Buka notebook di Jupyter atau VS Code, lalu
jalankan **berurutan** (Run All). Notebook 00 tidak perlu dijalankan sendiri, karena dipanggil otomatis oleh
notebook lain lewat `%run 00_Fungsi_Bersama.ipynb`.

| Urutan | Notebook | Isi | Hasil di `codeocean/results/` |
|---|---|---|---|
| – | `00_Fungsi_Bersama.ipynb` | Pengaturan penelitian dan semua fungsi: dataset, model, pelatihan, evaluasi klasifikasi, evaluasi temu kembali, Rocchio | – |
| 1 | `01_Persiapan_Data.ipynb` | Label 3 kelas dari nama file, hapus 32 duplikat, pembagian per pasien 70/15/15, cache citra 256×256 (asli dan CLAHE), gambar contoh data dan rancangan penelitian | `data/`, `cache/`, `figures/` |
| 2 | `02_Pelatihan_Model.ipynb` | Fine-tuning 3 CNN × 3 skenario × 3 seed (27 model), rangkuman 3 seed, pemilihan model terbaik, gambar arsitektur dan perbandingan skenario | `runs/`, `extra/seed_*.csv`, `best_run.json` |
| 3 | `03_Evaluasi_dan_Temu_Kembali.ipynb` | Confusion matrix, metrik klasifikasi dan temu kembali model terbaik, contoh hasil temu kembali, relevance feedback Rocchio, gambar demo untuk dashboard online | `extra/relevance_feedback*.csv`, `data/demo/` |
| 4 | `04_Eksperimen_Pendukung.ipynb` | Fitur pretrained tanpa fine-tuning, uji kebocoran data, tugas dua kelas (Saranya), reproduksi Benmalek, folder bawaan Kaggle | `extra/` |

Catatan:

- Run yang sudah selesai (ada `metrics.json`) dilewati, jadi notebook 02 bisa dilanjutkan bila terhenti. Untuk melatih
  ulang dari nol, hapus folder `codeocean/results/runs/`.
- Pelatihan memakai `cudnn.deterministic = True` dan seed tetap, sehingga hasilnya dapat diulang dengan angka yang sama
  pada perangkat yang sama.
- Nama skenario: `s1_original`, `s2_augment`, `s3_clahe_augment`. Nama model: `mobilenet_v2`, `efficientnet_b0`,
  `densenet121`.

### 7.4 Menjalankan di Code Ocean

Folder `codeocean/` sudah disusun mengikuti aturan capsule Code Ocean:

1. Unggah isi `codeocean/code/` ke folder **code** capsule.
2. Lampirkan dataset `chest_xray` ke folder **data** capsule (notebook mencari folder yang berisi `train/` dan `test/`).
3. Di menu **Environment**, tambahkan library dari `codeocean/code/requirements.txt`. Pilih mesin dengan GPU agar
   pelatihan tidak terlalu lama.
4. Klik **Reproducible Run**. Script `run` menjalankan notebook 01 → 04, dan notebook yang sudah dijalankan beserta
   semua hasilnya tersimpan di folder **results**.

## 8. Detail metode

### Dataset dan pembagian data

| Bagian | Normal | Bakteri | Virus | Total | Pasien |
|---|---|---|---|---|---|
| Latih (arsip pencarian) | 1.101 | 1.909 | 1.020 | 4.030 | 2.173 |
| Validasi | 243 | 426 | 210 | 879 | 471 |
| Uji | 235 | 425 | 255 | 915 | 473 |
| **Total** | **1.579** | **2.760** | **1.485** | **5.824** | **3.117** |

- Dari 5.856 citra asli, 32 citra identik (hash MD5 sama) dihapus.
- Data dibagi **per pasien** dengan `StratifiedGroupKFold` (seed 42): proporsi kelas terjaga dan foto dari satu pasien
  hanya ada di satu bagian.
- Nomor pasien kelas pneumonia diambil dari nama file (`person23_bacteria_105.jpeg` → pasien 23). Dataset tidak
  menyediakan nomor pasien untuk kelas normal, sehingga citra normal dikelompokkan berdasarkan kode di nama file
  (`IM-0011-0001.jpeg` dan `IM-0011-0001-0001.jpeg` → kelompok `IM-0011`). Pengelompokan ini adalah asumsi; karena
  hampir setiap kode hanya memiliki satu citra, kelas normal pada praktiknya terbagi per citra.

### Pra-proses dan skenario

| Skenario | Perlakuan |
|---|---|
| 1 · Original | Abu-abu 256×256 → 224×224, normalisasi ImageNet |
| 2 · Augmentasi | Seperti Skenario 1, ditambah augmentasi acak pada data latih: rotasi ±10°, geser ±5%, skala 0,9–1,1, kecerahan dan kontras ±20%. Tidak ada flip kiri-kanan karena letak jantung tidak simetris. |
| 3 · CLAHE + Augmentasi | Seperti Skenario 2, tetapi semua citra diberi CLAHE (clip limit 2,0; grid 8×8) |

### Pelatihan

| Pengaturan | Nilai |
|---|---|
| Bobot awal | ImageNet; seluruh lapisan ikut dilatih |
| Kepala klasifikasi | Global Average Pooling → Dropout 0,3 → Dense 3 kelas |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4, cosine annealing |
| Batch / epoch | 32 / maksimum 20, early stopping (patience 5) |
| Loss | Weighted cross-entropy (bobot kelas Normal 1,22 · Bakteri 0,70 · Virus 1,32) |
| Pemilihan epoch dan model | Macro F1 data validasi tertinggi |
| Pengulangan | 3 seed (42, 7, 123) |

### Metrik

- **Klasifikasi**: akurasi, presisi, recall, F1, specificity, AUC per kelas, serta macro F1 dan macro AUC.
- **Temu kembali** (kueri = data uji, arsip = data latih, relevan = diagnosis sama): P@1, P@5, P@10, mAP@10, mAP.

### Percobaan tambahan: folder bawaan Kaggle

Konfigurasi proposed model juga dilatih pada folder `train` bawaan dan diuji pada folder `test` bawaan (notebook 04,
seed 42). Hasilnya akurasi 89,8%, macro F1 89,0%, dan mAP 74,7%. Namun 290 dari 618 citra uji (47%) berasal dari
nomor pasien yang juga ada di folder `train`, sehingga penelitian ini memakai pembagian per pasien.

## 9. Batasan

- Membedakan **pneumonia bakteri dan virus** masih sulit: F1 kelas virus sekitar 65–69%, sedangkan kelas normal
  sekitar 94–96% (9 model yang dipakai dashboard). Kesalahan terbanyak adalah bakteri dan virus yang tertukar.
- Data berasal dari **satu rumah sakit** (Guangzhou Women and Children's Medical Center) dengan pasien anak usia
  1–5 tahun, sehingga hasil pada X-ray dari alat, rumah sakit, atau kelompok usia lain bisa berbeda.
- Sistem tidak menolak gambar yang bukan X-ray dada; pengguna harus memastikan sendiri foto yang diunggah sesuai.
- Evaluasi relevance feedback memakai penandaan yang disimulasikan, belum diuji dengan pengguna (dokter) sungguhan.

## 10. Referensi dan lisensi data

- D. S. Kermany *et al.*, "Identifying medical diagnoses and treatable diseases by image-based deep learning,"
  *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.
- E. Saranya and M. Chinnadurai, "Medical application driven content based medical image retrieval system for
  enhanced analysis of X-ray images," *Scientific Reports*, vol. 15, 2025, doi: 10.1038/s41598-025-14282-8.
- Model: MobileNetV2 (Sandler dkk., 2018), EfficientNet (Tan & Le, 2019), DenseNet (Huang dkk., 2017).

Daftar lengkap ada di [`referensi/referensi.bib`](referensi/referensi.bib).

Gambar X-ray di `codeocean/results/data/demo/` dan `contoh_foto_uji/` berasal dari dataset Kermany dkk. (Mendeley Data, lisensi
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
