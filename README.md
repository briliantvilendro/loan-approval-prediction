# 🏦 Loan Approval Prediction

Machine Learning project untuk memprediksi **status persetujuan pinjaman** berdasarkan karakteristik pemohon, informasi pinjaman, skor kredit, dan aset yang dimiliki.

Project ini mencakup proses end-to-end Machine Learning mulai dari **Exploratory Data Analysis (EDA), data preprocessing, handling class imbalance, model comparison, hyperparameter tuning, hingga feature importance dan sensitivity analysis**.

---

## 📌 Project Overview

Persetujuan pinjaman merupakan salah satu proses penting dalam industri keuangan. Machine Learning dapat digunakan untuk mempelajari pola dari data historis pengajuan pinjaman dan memprediksi kemungkinan suatu pengajuan akan **Approved** atau **Rejected**.

Pada project ini, beberapa model klasifikasi dibandingkan untuk memperoleh model dengan performa terbaik.

Selain membangun model, project ini juga memperhatikan potensi **data leakage**, ketidakseimbangan kelas, serta ketergantungan model terhadap fitur tertentu.

---

## 🎯 Objectives

Project ini memiliki beberapa tujuan:

- Memahami karakteristik data pengajuan pinjaman.
- Melakukan Exploratory Data Analysis (EDA).
- Mengidentifikasi dan menangani permasalahan pada dataset.
- Melakukan preprocessing data tanpa data leakage.
- Mengatasi ketidakseimbangan kelas menggunakan SMOTE.
- Membandingkan beberapa algoritma Machine Learning.
- Melakukan hyperparameter tuning.
- Mengevaluasi performa model menggunakan beberapa metrik.
- Mengidentifikasi fitur yang paling berpengaruh terhadap prediksi.
- Menganalisis sensitivitas model terhadap fitur `skor_kredit`.

---

## 📊 Dataset

Dataset yang digunakan adalah:

`loan_approval_dataset.csv`

Dataset terdiri dari:

- **4,269 baris**
- **13 kolom**

### Features

| Feature | Description |
|---|---|
| `loan_id` | ID pengajuan pinjaman |
| `no_of_dependents` | Jumlah tanggungan |
| `education` | Status pendidikan |
| `self_employed` | Status wirausaha |
| `income_annum` | Pendapatan tahunan |
| `loan_amount` | Jumlah pinjaman |
| `loan_term` | Jangka waktu pinjaman |
| `cibil_score` | Skor kredit |
| `residential_assets_value` | Nilai aset rumah |
| `commercial_assets_value` | Nilai aset komersial |
| `luxury_assets_value` | Nilai aset mewah |
| `bank_asset_value` | Nilai aset bank |
| `loan_status` | Status persetujuan pinjaman |

### Target

Target variable yang digunakan adalah:

`loan_status`

dengan dua kelas:

- `Approved`
- `Rejected`

---

# 🔎 Exploratory Data Analysis

Tahap EDA dilakukan untuk memahami struktur, distribusi, dan hubungan antarvariabel dalam dataset.

Analisis yang dilakukan meliputi:

- Dataset information
- Statistical summary
- Missing value analysis
- Duplicate data analysis
- Outlier analysis
- Target distribution
- Distribution of numerical features
- Relationship between categorical features and target
- Boxplot berdasarkan status pinjaman
- Correlation analysis

### Target Distribution

Distribusi target pada dataset:

| Status | Proportion |
|---|---:|
| Approved | 62.22% |
| Rejected | 37.78% |

Dataset memiliki ketidakseimbangan kelas, sehingga penanganan class imbalance dipertimbangkan pada tahap preprocessing.

---

# ⚙️ Data Preprocessing

Preprocessing dilakukan dengan memperhatikan potensi **data leakage**.

Tahapan utama:

### 1. Menghapus ID

Kolom `loan_id` tidak digunakan sebagai fitur karena hanya berfungsi sebagai identifier.

### 2. Train-Test Split

Dataset dibagi menjadi:

- **75% training data**
- **25% testing data**

Pembagian dilakukan menggunakan `stratify` untuk mempertahankan distribusi target.

### 3. Missing Value Handling

Missing value pada fitur numerik ditangani menggunakan **median imputation**.

Median dihitung hanya berdasarkan data training kemudian diterapkan ke data testing.

### 4. Categorical Encoding

Fitur kategorikal:

- `education`
- `self_employed`

diubah menggunakan **One-Hot Encoding**.

### 5. Handling Class Imbalance

SMOTE digunakan untuk menyeimbangkan kelas pada **training data**.

Distribusi sebelum SMOTE:

```text
Class 0 : 1992
Class 1 : 1209
```

Distribusi setelah SMOTE:

```text
Class 0 : 1992
Class 1 : 1992
```

Data testing tidak dilakukan SMOTE agar tetap merepresentasikan data sebenarnya.

---

# 🤖 Machine Learning Models

Tiga model digunakan untuk melakukan perbandingan:

### 1. Logistic Regression

Digunakan sebagai baseline model karena merupakan algoritma klasifikasi yang sederhana dan mudah diinterpretasikan.

### 2. Random Forest

Random Forest digunakan sebagai model berbasis ensemble yang mampu menangkap hubungan non-linear antarfitur.

### 3. XGBoost

XGBoost digunakan sebagai model boosting untuk dibandingkan dengan Logistic Regression dan Random Forest.

---

# 📈 Model Comparison

Hasil evaluasi pada testing data:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 77.996% | 71.501% | 69.555% | 70.514% | 86.485% |
| Random Forest | 97.753% | 97.030% | 97.030% | 97.030% | 99.812% |
| **XGBoost** | **98.221%** | **98.005%** | **97.277%** | **97.640%** | **99.869%** |

Berdasarkan hasil perbandingan awal, **XGBoost memperoleh performa tertinggi** pada seluruh metrik utama dibandingkan Logistic Regression dan Random Forest baseline.

---

# 🌲 Random Forest Hyperparameter Tuning

Selain perbandingan model, Random Forest juga dilakukan hyperparameter tuning menggunakan:

`RandomizedSearchCV`

dengan:

- 30 kombinasi parameter
- 5-fold cross-validation
- Scoring berdasarkan F1-Score

### Best Parameters

```text
n_estimators     = 300
max_depth        = 20
min_samples_split = 2
min_samples_leaf = 2
max_features     = None
```

Best cross-validation F1-Score:

```text
0.9831
```

---

# 🏆 Tuned Random Forest Performance

Hasil evaluasi Random Forest setelah hyperparameter tuning:

| Metric | Score |
|---|---:|
| Train Accuracy | 99.85% |
| Test Accuracy | 98.31% |
| OOB Score | 98.67% |
| ROC-AUC | 99.88% |
| F1-Score | 97.76% |

Classification report pada testing data menunjukkan performa yang tinggi pada kedua kelas.

```text
              precision    recall  f1-score   support

           0       0.98      0.99      0.99       664
           1       0.98      0.97      0.98       404

    accuracy                           0.98      1068
```

---

# 🔍 Feature Importance

Feature importance dari tuned Random Forest menunjukkan bahwa:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `skor_kredit` | 85.88% |
| 2 | `jangka_waktu_pinjaman` | 6.46% |
| 3 | `jumlah_pinjaman` | 3.11% |
| 4 | `pendapatan_tahunan` | 1.88% |
| 5 | `nilai_aset_mewah` | 0.70% |

Fitur `skor_kredit` memiliki kontribusi yang sangat dominan dibandingkan fitur lainnya.

Permutation importance juga menunjukkan pola yang sama, dengan `skor_kredit` menjadi fitur paling berpengaruh.

---

# 🧪 Sensitivity Analysis

Karena `skor_kredit` memiliki feature importance yang sangat tinggi, dilakukan analisis sensitivitas untuk mengetahui seberapa besar pengaruh fitur tersebut terhadap performa model.

### Dengan `skor_kredit`

```text
Accuracy : 98.31%
F1 Score : 97.76%
```

### Tanpa `skor_kredit`

```text
Accuracy : 58.71%
F1 Score : 33.48%
```

### Perubahan Accuracy

```text
39.61 percentage points
```

Hasil tersebut menunjukkan bahwa performa model sangat bergantung pada keberadaan `skor_kredit`.

Hal ini menjadi insight penting karena model dapat mengalami penurunan performa yang signifikan apabila digunakan pada pemohon yang tidak memiliki histori atau skor kredit.

---

# 💡 Key Insights

Berdasarkan hasil analisis:

1. **Skor kredit merupakan fitur paling dominan** dalam prediksi status pinjaman.
2. Random Forest dan XGBoost memberikan performa jauh lebih baik dibandingkan Logistic Regression.
3. XGBoost memperoleh performa terbaik pada model comparison awal dengan F1-Score sebesar **97.64%** dan ROC-AUC sebesar **99.87%**.
4. Tuned Random Forest juga memberikan performa sangat tinggi dengan Test Accuracy **98.31%** dan ROC-AUC **99.88%**.
5. SMOTE membantu menyeimbangkan distribusi kelas pada training data.
6. Penghapusan `skor_kredit` menyebabkan penurunan Accuracy yang sangat besar, dari **98.31% menjadi 58.71%**.
7. Karena model sangat bergantung pada `skor_kredit`, penggunaan model pada pemohon tanpa histori kredit perlu strategi tambahan.

---

# 🧠 Data Leakage Prevention

Salah satu improvement utama pada project ini adalah memperbaiki proses preprocessing untuk mencegah **data leakage**.

Pada versi yang diperbaiki:

```text
Train-Test Split
       ↓
Imputation → fit pada Train
       ↓
Encoding → fit pada Train
       ↓
SMOTE → hanya Train
       ↓
Model Training
       ↓
Evaluation pada Test
```

Dengan pendekatan tersebut, informasi dari testing data tidak digunakan untuk mempelajari preprocessing maupun proses balancing selama training.

---

# 🛠️ Technologies

Project ini dibuat menggunakan:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Jupyter Notebook

---

# 📁 Project Structure

```text
loan-approval-prediction/
│
├── loan_approval_dataset.csv
├── loan_approval_prediction_improved.ipynb
├── README.md
└── .gitignore
```

---

# 🚀 How to Run

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/loan-approval-prediction.git
```

### 2. Masuk ke Directory

```bash
cd loan-approval-prediction
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost jupyter
```

### 4. Jalankan Jupyter Notebook

```bash
jupyter notebook
```

Kemudian buka:

```text
loan_approval_prediction_improved.ipynb
```

---

# 📚 Learning Outcomes

Melalui project ini, saya mempraktikkan:

- Exploratory Data Analysis
- Data Cleaning
- Outlier Analysis
- Feature Engineering
- Categorical Encoding
- Train-Test Split
- Handling Class Imbalance
- SMOTE
- Classification
- Model Comparison
- Hyperparameter Tuning
- Cross Validation
- Feature Importance
- Permutation Importance
- Sensitivity Analysis
- Data Leakage Prevention
- Model Evaluation

---

# 🔮 Future Improvements

Beberapa pengembangan yang dapat dilakukan:

- Menggunakan cross-validation yang lebih komprehensif untuk seluruh model.
- Melakukan threshold optimization sesuai kebutuhan bisnis.
- Menggunakan explainable AI seperti SHAP.
- Menguji model pada dataset eksternal.
- Mengembangkan model alternatif untuk pemohon tanpa `skor_kredit`.
- Membuat deployment model menggunakan Streamlit atau FastAPI.
- Menambahkan monitoring performa model setelah deployment.

---

# 👤 Author

**Briliant Vilendro Kastilong**

Aspiring Data Scientist | Machine Learning Enthusiast

---

⭐ If you find this project useful, feel free to give this repository a star.
