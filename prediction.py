#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prediction.py
=============
Script sederhana untuk menjalankan prediksi risiko attrition karyawan
menggunakan model Random Forest yang telah dilatih (model/attrition_model.joblib).

Cara penggunaan
----------------
    python prediction.py [path_ke_csv] [--threshold 0.25] [--output prediksi.csv]

Contoh:
    python prediction.py                      # unduh dataset resmi lalu prediksi
    python prediction.py employee_data.csv
    python prediction.py employee_data.csv --threshold 0.3 --output hasil.csv

Jika `path_ke_csv` tidak diberikan, script otomatis mengunduh dataset Jaya
Jaya Maju dari sumber resmi Dicoding.

Input
-----
File CSV dengan kolom yang sama seperti dataset Jaya Jaya Maju. Kolom
`Attrition` boleh ada (akan diabaikan) atau tidak ada sama sekali — script ini
dirancang untuk scoring karyawan aktif yang statusnya belum diketahui.

Output
------
File CSV berisi: EmployeeId, attrition_proba (0-1), attrition_pred (0/1),
risk_level (Rendah/Sedang/Tinggi). Nama file default: prediction_result.csv.

Model
-----
`model/attrition_model.joblib` adalah pipeline scikit-learn lengkap
(preprocessing + RandomForestClassifier). Threshold default dibaca dari
`model/threshold.txt` bila ada (0.25), atau override lewat --threshold.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

# Kolom yang dibuang saat training (tidak dipakai model)
DROP_COLS = ["EmployeeId", "EmployeeCount", "Over18", "StandardHours", "Attrition"]

# Sumber data resmi (dipakai bila path CSV tidak diberikan)
DATA_URL = (
    "https://raw.githubusercontent.com/dicodingacademy/"
    "dicoding_dataset/main/employee/employee_data.csv"
)


def download_dataset(dest: str = "employee_data.csv") -> str:
    """Mengunduh dataset resmi Jaya Jaya Maju bila file belum ada."""
    if not os.path.exists(dest):
        import urllib.request
        print(f"[info] Mengunduh dataset dari sumber resmi -> {dest}")
        urllib.request.urlretrieve(DATA_URL, dest)
    return dest


def load_model(path: str):
    """Memuat pipeline model yang sudah dilatih."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model tidak ditemukan di '{path}'. Pastikan folder 'model/' "
            "berisi attrition_model.joblib (sudah disertakan dalam submission)."
        )
    return joblib.load(path)


def read_threshold(model_dir: str, override=None) -> float:
    """Membaca threshold dari file atau argumen."""
    if override is not None:
        return float(override)
    thr_path = os.path.join(model_dir, "threshold.txt")
    if os.path.exists(thr_path):
        try:
            return float(open(thr_path).read().strip())
        except ValueError:
            pass
    return 0.25  # fallback


def risk_level(prob: float, threshold: float) -> str:
    """Skor risiko kategorikal untuk memudahkan HR memprioritaskan."""
    if prob >= max(threshold, 0.5):
        return "Tinggi"
    if prob >= threshold:
        return "Sedang"
    return "Rendah"


def predict(csv_path: str, model_path: str, threshold: float, out_path: str):
    print(f"[1/4] Membaca data          : {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File input tidak ditemukan: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"      Baris: {len(df)} | Kolom: {df.shape[1]}")

    print(f"[2/4] Memuat model          : {model_path}")
    pipeline = load_model(model_path)

    # Pastikan semua fitur yang dibutuhkan model tersedia
    model_features = list(pipeline.named_steps["pre"].feature_names_in_)
    missing = [c for c in model_features if c not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom berikut wajib ada di input tetapi tidak ditemukan: {missing}"
        )

    # Ambil hanya fitur model; buang kolom lain (termasuk target bila ada)
    X = df[model_features].copy()
    print(f"[3/4] Menjalankan prediksi : {len(X)} karyawan "
          f"(threshold={threshold})")

    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    result = pd.DataFrame({
        "EmployeeId": df["EmployeeId"] if "EmployeeId" in df.columns else np.arange(len(df)),
        "attrition_proba": np.round(proba, 4),
        "attrition_pred": pred,
        "risk_level": [risk_level(p, threshold) for p in proba],
    })
    # Urutkan dari risiko tertinggi agar langsung actionable
    result = result.sort_values("attrition_proba", ascending=False).reset_index(drop=True)

    result.to_csv(out_path, index=False)
    print(f"[4/4] Hasil disimpan        : {out_path}")

    n_flag = int(pred.sum())
    print("\n=== Ringkasan Prediksi ===")
    print(f"Total karyawan dinilai        : {len(result)}")
    print(f"Diprediksi keluar (>= {threshold})   : {n_flag} "
          f"({n_flag / len(result) * 100:.1f}%)")
    print("\n5 karyawan dengan risiko tertinggi:")
    print(result.head().to_string(index=False))
    return result


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Prediksi risiko attrition karyawan Jaya Jaya Maju."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=None,
        help="Path ke file CSV karyawan yang akan diprediksi. Bila tidak "
             "diberikan, dataset resmi diunduh otomatis.",
    )
    parser.add_argument(
        "--model",
        default=os.path.join(base_dir, "model", "attrition_model.joblib"),
        help="Path ke model .joblib (default: model/attrition_model.joblib).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Threshold probabilitas (default: dibaca dari model/threshold.txt).",
    )
    parser.add_argument(
        "--output",
        default="prediction_result.csv",
        help="Path file hasil prediksi (default: prediction_result.csv).",
    )
    args = parser.parse_args()

    csv_path = args.input_csv
    if csv_path is None:
        csv_path = download_dataset()

    threshold = read_threshold(os.path.dirname(args.model), args.threshold)
    predict(csv_path, args.model, threshold, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
