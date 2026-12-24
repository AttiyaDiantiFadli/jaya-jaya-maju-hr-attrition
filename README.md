# Proyek Akhir: Menyelesaikan Permasalahan Human Resources

## Business Understanding

**Jaya Jaya Maju** adalah perusahaan multinasional yang berdiri sejak tahun
2000 dan kini memiliki lebih dari 1.000 karyawan yang tersebar di seluruh
penjuru negeri. Meski sudah tumbuh besar, perusahaan masih kesulitan mengelola
sumber daya manusia. Salah satu masalah utamanya adalah **tingginya attrition
rate** (rasio jumlah karyawan yang keluar terhadap total karyawan) yang
menembus lebih dari 10%.

Attrition yang tinggi menggerus produktivitas, menaikkan biaya rekrutmen dan
pelatihan ulang, serta mengancam retensi pengetahuan organisasi. Manajer
departemen HR meminta bantuan untuk **mengidentifikasi faktor-faktor yang
mempengaruhi tingginya attrition rate** dan **membuat business dashboard**
agar beliau dapat memonitor faktor-faktor tersebut secara berkala.

### Permasalahan Bisnis

Berdasarkan latar belakang di atas, permasalahan bisnis yang akan diselesaikan
melalui proyek ini adalah:

1. **Tingginya attrition rate karyawan** yang berdampak pada stabilitas
   operasional dan biaya pengelolaan SDM.
2. **Belum diketahuinya faktor-faktor utama** yang berkaitan dengan keluarnya
   karyawan, sehingga upaya intervensi HR belum tepat sasaran.
3. **Belum tersedianya alat monitoring** untuk memantau attrition beserta
   faktor pendorongnya secara rutin.
4. **Belum adanya sistem early warning** yang dapat membantu mengidentifikasi
   karyawan berisiko keluar sebelum mereka benar-benar mengundurkan diri.

### Cakupan Proyek

Proyek dikerjakan mengikuti alur data science penuh:

1. **Pengumpulan & pemahaman data** - memuat dataset karyawan Jaya Jaya Maju
   dan memahami karakteristik serta kualitasnya.
2. **Data Preparation** - menangani nilai hilang, membuang kolom tak
   informatif, encoding & scaling, split data, dan penanganan *class
   imbalance*.
3. **Exploratory Data Analysis (EDA)** - menganalisis distribusi attrition dan
   hubungannya dengan fitur demografi, kepuasan kerja, kompensasi, dan
   operasional (termasuk uji statistik Chi-square & Mann-Whitney).
4. **Modeling & Evaluation** - membangun model prediksi attrition (Random
   Forest) dan mengevaluasinya dengan metrik yang relevan untuk kelas tidak
   seimbang (ROC-AUC, recall, precision, F1).
5. **Business Dashboard** - visualisasi interaktif untuk membantu HR memantau
   faktor-faktor attrition.
6. **Kesimpulan & Rekomendasi Action Items** - rangkuman temuan dan langkah
   nyata yang bisa dijalankan HR.

### Persiapan

**Sumber data:** Dataset kepegawaian Jaya Jaya Maju yang disediakan Dicoding.

- Tautan repositori: https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee
- File: `employee_data.csv` (1.470 baris x 35 kolom; 412 baris tanpa label
  `Attrition`, sisanya 1.058 karyawan berlabel).

**Setup environment:**

- **Versi Python yang digunakan:** Python **3.8.0**
- Library yang dibutuhkan tercantum pada `requirements.txt`
  (numpy, pandas, scipy, matplotlib, seaborn, scikit-learn, joblib,
  SQLAlchemy, jupyter/notebook, dll).

#### 1. Membuat dan mengaktifkan virtual environment

Disarankan menjalankan proyek di dalam *virtual environment* agar dependensi
terisolasi.

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

#### 2. Instalasi dependency

Setelah virtual environment aktif, instal seluruh library dari
`requirements.txt`:

```bash
pip install -r requirements.txt
```

#### 3. Menjalankan notebook

```bash
jupyter notebook notebook.ipynb
```

> Notebook dapat dijalankan di **Google Colab** maupun lokal. Jika dijalankan
> di Colab, unggah `employee_data.csv` ke folder `data/`. Bila file dataset
> tidak ditemukan, cell notebook akan mengunduhnya otomatis dari sumber resmi
> Dicoding.

#### 4. Menjalankan dashboard (Metabase)

Dashboard dibuat dengan **Metabase** dan disimpan pada `metabase.db.mv.db`.
Untuk membukanya:

```bash
docker run -d -p 3000:3000 --name metabase \
  -v "${PWD}:/metabase.db" \
  -v "${PWD}:/data" \
  -e "MB_DB_FILE=/metabase.db/metabase.db" \
  metabase/metabase
```

Lalu buka http://localhost:3000 dan login dengan:

- **Email:** `root@mail.com`
- **Password:** `root123`

Buka dashboard **"Jaya Jaya Maju - HR Attrition Dashboard"**. Seluruh kartu
(KPI + faktor attrition) sudah tersusun di dalamnya.

> Catatan: dashboard melakukan query ke database SQLite
> `attiya_dianti_fadli-dashboard/jaya_jaya_maju.db` yang berada di dalam
> folder submission (di-mount ke `/data`). Pastikan folder submission di-mount
> seperti perintah di atas agar kartu dapat menampilkan data.

#### 5. Menjalankan script prediksi

```bash
# Unduh dataset resmi lalu prediksi (tanpa argumen)
python prediction.py

# Prediksi dengan file CSV tertentu (kolom Attrition akan diabaikan)
python prediction.py employee_data.csv

# Atur threshold & nama output sendiri
python prediction.py employee_data.csv --threshold 0.30 --output hasil.csv
```

- Bila path CSV tidak diberikan, script otomatis mengunduh dataset Jaya Jaya
  Maju dari sumber resmi Dicoding.
- Input: file CSV dengan kolom seperti dataset Jaya Jaya Maju (kolom
  `Attrition` boleh tidak ada - script dirancang untuk *scoring* karyawan
  aktif).
- Output: `prediction_result.csv` berisi `EmployeeId`, `attrition_proba`,
  `attrition_pred`, dan `risk_level` (Rendah/Sedang/Tinggi), terurut dari
  risiko tertinggi.
- Model dimuat dari `model/attrition_model.joblib` (pipeline lengkap:
  preprocessing + classifier) dengan threshold dari `model/threshold.txt`.

**Struktur submission:**

```
submission/
├───model/
│   ├───attrition_model.joblib      # pipeline model Random Forest
│   └───threshold.txt               # threshold final (0.25)
├───attiya_dianti_fadli-dashboard/
│   ├───attiya_dianti_fadli-dashboard.png  # screenshot business dashboard
│   └───jaya_jaya_maju.db           # database SQLite untuk dashboard
├───notebook.ipynb                  # notebook utama (sudah dijalankan)
├───prediction.py                   # script prediksi
├───metabase.db.mv.db               # database Metabase (dashboard + 14 kartu)
├───README.md
└───requirements.txt
```

## Business Dashboard

Business dashboard dibuat untuk membantu manajer HR **memahami data** dan
**memonitor faktor-faktor yang mempengaruhi tingginya attrition rate**.

**Screenshot dashboard:** `attiya_dianti_fadli-dashboard/attiya_dianti_fadli-dashboard.png`

Dashboard menampilkan:

**1. Kartu KPI (ringkasan eksekutif)**

| KPI | Nilai | Keterangan |
|---|---|---|
| Attrition Rate | 16,9% | Target < 10% (di atas ambang) |
| Total Karyawan | 1.058 | 179 keluar, 879 bertahan |
| Attrition saat Lembur | 31,9% | vs 10,8% tidak lembur |
| Rata-rata Gaji Karyawan Keluar | Rp 4.873 | vs Rp 6.983 (bertahan) |

**2. Visualisasi faktor-faktor attrition**

- **Lembur (OverTime)** - faktor risiko terkuat, ~3x lipat.
- **Posisi (JobRole)** - Sales Representative & Lab Technician paling rawan.
- **Masa Kerja (Years at Company)** - karyawan baru (0-2 tahun) paling rentan.
- **Kelompok Usia & Status Pernikahan** - muda & lajang lebih rentan.
- **Faktor kepuasan** - Job Involvement, Work-Life Balance, Environment
  Satisfaction, Job Satisfaction (skor terendah).
- **Gaji bulanan (kuartil)** - gaji rendah paling rentan.
- **Jarak tempuh (Distance from Home)** - makin jauh, makin tinggi attrition.

## Menjalankan Sistem Machine Learning

Model yang dipakai adalah **Random Forest Classifier** dengan
`class_weight="balanced"` untuk menangani kelas yang tidak seimbang (17%
karyawan keluar). Data dibagi **80% train / 20% test secara stratified**.

### Hasil evaluasi (data test, 212 karyawan)

| Metrik | Nilai |
|---|---|
| ROC-AUC | 0,794 |
| Recall (Keluar) | 0,778 |
| Precision (Keluar) | 0,326 |
| F1 (Keluar) | 0,459 |
| Accuracy | 0,689 |

**Threshold 0,25** dipilih (bukan 0,5) karena bagi HR kehilangan karyawan
*(false negative)* jauh lebih mahal daripada memberi perhatian lebih pada
karyawan yang ternyata bertahan. Pada threshold 0,25, **78% karyawan yang
benar-benar keluar berhasil terdeteksi**.

**Contoh hasil:** dari 412 karyawan tanpa label, model menandai **143 karyawan
sebagai berisiko tinggi** sebagai daftar prioritas intervensi HR.

## Conclusion

**1. Attrition rate tinggi terefleksi pada data.** Pada 1.058 karyawan
berlabel, **16,9%** (179 karyawan) keluar - di atas ambang 10% yang dikeluhkan
HR.

**2. Faktor-faktor yang mempengaruhi attrition (temuan utama):**

- **Lembur (OverTime) adalah faktor risiko terkuat.** Karyawan lembur keluar
  pada tingkat **31,9%** vs **10,8%** yang tidak lembur (~3x lipat).
- **Posisi sangat menentukan.** `Sales Representative` 43,1%, `Laboratory
  Technician` 26,1%, sementara `Research Director` hanya 3,2%.
- **Karyawan baru paling rentan.** Masa kerja 0-2 tahun: 30,0%; 11+ tahun:
  8,3%.
- **Usia & status pernikahan.** Usia 18-25 tahun: 38,0%; lajang 26,7% vs
  menikah 13,4%.
- **Kompensasi & kepuasan berpengaruh.** Rata-rata gaji karyawan keluar lebih
  rendah (Rp 4.873 vs Rp 6.983). Job Involvement level 1: 40,0%; Work-Life
  Balance level 1: 32,1%; Environment Satisfaction level 1: 27,3%.
- **Stock option & jarak tempuh.** Tanpa stock option: 25,7% attrition;
  jarak 21+ km: 23,2% (vs 0-5 km 15,4%).
- **Gender & Department tidak signifikan** (p-value > 0,05) sehingga tidak
  dijadikan dasar rekomendasi.

**3. Model:** Random Forest dengan threshold 0,25 mencapai ROC-AUC 0,794 dan
recall kelas `Keluar` 0,778 - layak dipakai sebagai alat *early warning*.

**4. Catatan penting:** Semua temuan bersifat **asosiatif, bukan kausal**.
Beberapa faktor saling tumpang tindih (usia, gaji, level jabatan, masa kerja
bergerak bersamaan), sehingga intervensi sebaiknya memperhatikan kombinasi
faktor.

### Rekomendasi Action Items

1. **Batasi & pantau lembur (OverTime).** Terapkan kebijakan approval lembur
   dan targetkan penurunan lembur di departemen Sales & R&D; tambah headcount
   bila beban kerja bersifat permanen.
2. **Program retensi khusus posisi rawan.** Sales Representative dan
   Laboratory Technician butuh jalur karier jelas, insentif, dan check-in
   manajerial berkala.
3. **Perkuat onboarding & mentoring karyawan baru (0-2 tahun).** Fokus
   penyesuaian ekspektasi dan pendampingan selama 24 bulan pertama.
4. **Tinjau kompensasi & total reward.** Benchmark gaji level 1-2 dan perluas
   program stock option/profit sharing sebagai alat retensi.
5. **Perbaiki pengalaman kerja.** Tingkatkan Job Involvement, Work-Life
   Balance, dan Environment Satisfaction lewat survei rutin dan perbaikan
   kondisi kerja.
6. **Jadikan skor risiko sebagai prioritas intervensi bulanan.** Gunakan daftar
   karyawan berisiko tinggi dari `prediction.py` sebagai antrean percakapan
   retensi (bukan vonis).
7. **Pantau metrik lewat dashboard secara berkala** untuk mengukur dampak
   intervensi terhadap attrition rate dari waktu ke waktu.
