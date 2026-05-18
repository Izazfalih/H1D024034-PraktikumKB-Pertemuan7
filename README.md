# Klasifikasi Bunga Iris menggunakan Jaringan Syaraf Tiruan
### Praktikum Kecerdasan Buatan — Pertemuan 7

---

## Deskripsi

Proyek ini merupakan implementasi **Jaringan Syaraf Tiruan (JST)** menggunakan **TensorFlow** dan **Keras** untuk mengklasifikasikan spesies bunga Iris berdasarkan fitur morfologinya.

Dataset Iris terdiri dari **150 sampel** dengan **4 fitur** dan **3 kelas** spesies:
| Spesies | Label |
|---------|-------|
| Iris-setosa | 0 |
| Iris-versicolor | 1 |
| Iris-virginica | 2 |

**Fitur yang digunakan:**
- `sepal length` (panjang sepal)
- `sepal width` (lebar sepal)
- `petal length` (panjang petal)
- `petal width` (lebar petal)

---

## Arsitektur Model

```
Input(4 fitur)
    ↓
Dense(1000, ReLU)
    ↓
Dense(500, ReLU)
    ↓
Dense(300, ReLU)
    ↓
Dense(3, Softmax)  ← Output: 3 kelas
```

| Parameter | Nilai |
|-----------|-------|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Metrics | Accuracy |
| Epochs | 50 |
| Batch Size | 32 |
| Split Data | 80% Train / 20% Test |

---

## Hasil Percobaan

| Metrik | Nilai |
|--------|-------|
| **Accuracy** | **96.67%** |
| **Loss** | 0.0648 |
| Prediksi Benar | 29 / 30 sampel |

### Kurva Training (Loss & Accuracy)

![Training Curve](training_curve.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

## Struktur File

```
Pertemuan7/
├── iris_classification.py   # Source code utama
├── training_curve.png       # Grafik loss & accuracy per epoch
├── confusion_matrix.png     # Visualisasi confusion matrix
└── README.md
```

---

## Cara Menjalankan

### 1. Install dependensi
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

### 2. Jalankan program
```bash
python iris_classification.py
```

### 3. Ikuti prompt untuk prediksi data baru
```
Masukkan sepal length (cm): 5.1
Masukkan sepal width  (cm): 3.5
Masukkan petal length (cm): 1.4
Masukkan petal width  (cm): 0.2

→ Prediksi kelas: Iris-setosa
```

---

## Langkah-langkah Percobaan

1. **Import library** — TensorFlow, Keras, Pandas, NumPy, Scikit-learn
2. **Load dataset** — Iris dari UCI ML Repository (via URL)
3. **Encoding label** — String → Numerik menggunakan `LabelEncoder`
4. **Split data** — 80% training, 20% testing (`train_test_split`)
5. **Buat model** — Sequential dengan 4 Dense layer
6. **Kompilasi model** — Optimizer Adam, loss sparse categorical crossentropy
7. **Latih model** — 50 epoch dengan validasi
8. **Evaluasi** — Loss & Accuracy pada data testing
9. **Visualisasi** — Kurva training loss & accuracy
10. **Prediksi** — Output kelas pada data testing
11. **Confusion Matrix** — Visualisasi performa per kelas
12. **Prediksi data baru** — Input interaktif dari pengguna

---

## Teknologi yang Digunakan

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-D00000?style=flat&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)

---

## Informasi

- **Mata Kuliah** : Praktikum Kecerdasan Buatan
- **Pertemuan** : 7 — TensorFlow & Keras (Neural Network)
- **Dataset** : [UCI Iris Dataset](http://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data)
