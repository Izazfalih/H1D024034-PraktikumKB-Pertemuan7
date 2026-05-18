"""
=============================================================
PRAKTIKUM KECERDASAN BUATAN - PERTEMUAN 7
Klasifikasi Spesies Bunga Iris menggunakan JST (TensorFlow & Keras)
=============================================================
"""

# ==============================================================
# LANGKAH 1: Import library yang diperlukan
# ==============================================================
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("  KLASIFIKASI IRIS - JARINGAN SYARAF TIRUAN")
print("  TensorFlow version:", tf.__version__)
print("=" * 60)

# ==============================================================
# LANGKAH 2: Muat dataset Iris dari URL UCI Repository
# ==============================================================
print("\n[LANGKAH 2] Memuat dataset Iris...")

dataset = pd.read_csv(
    'http://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
    header=None,
    sep=','
)

# Menyusun data X (fitur) dan y (label)
X = dataset.iloc[:, :-1].values   # 4 kolom pertama sebagai fitur
y = dataset.iloc[:, -1].values    # Kolom terakhir sebagai label

print(f"  Total sampel : {len(X)}")
print(f"  Jumlah fitur : {X.shape[1]}")
print(f"  Kelas unik   : {np.unique(y)}")
print(f"\nContoh 5 baris pertama:")
print(pd.DataFrame(X, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width']).head())

# LANGKAH 3: Konversi label string menjadi numerik (LabelEncoder)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)  # Mengubah label jadi 0, 1, 2

print(f"  Pemetaan label:")
for i, cls in enumerate(label_encoder.classes_):
    print(f"    {cls} -> {i}")

# LANGKAH 4: Split data training dan testing (80:20)
print("\n[LANGKAH 4] Membagi dataset (80% train, 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"  Data training : {X_train.shape[0]} sampel")
print(f"  Data testing  : {X_test.shape[0]} sampel")

# LANGKAH 5: Membuat model Neural Network Sequential
print("\n[LANGKAH 5] Membuat arsitektur model Neural Network...")

model = Sequential([
    Input(shape=X_train.shape[1:]),
    Dense(1000, activation='relu'),
    Dense(500,  activation='relu'),
    Dense(300,  activation='relu'),
    Dense(3,    activation='softmax')  # 3 kelas output
])

print("\nArsitektur model:")
model.summary()

# LANGKAH 6: Kompilasi model
print("\n[LANGKAH 6] Mengompilasi model...")

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("  Optimizer : Adam")
print("  Loss      : sparse_categorical_crossentropy")
print("  Metrics   : accuracy")

# LANGKAH 7: Melatih model
print("\n[LANGKAH 7] Melatih model (50 epoch)...")

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)

# LANGKAH 8: Evaluasi model pada data testing
print("\n[LANGKAH 8] Evaluasi model pada data testing...")

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n  Loss     : {loss:.4f}")
print(f"  Accuracy : {accuracy * 100:.2f}%")

# LANGKAH 9: Visualisasi kurva training (Loss & Accuracy)
print("\n[LANGKAH 9] Memvisualisasikan kurva pelatihan...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Kurva Pelatihan Model Neural Network - Iris Classification', fontsize=14, fontweight='bold')

# Plot Loss
axes[0].plot(history.history['loss'],     label='Training Loss',   color='royalblue',  linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation Loss', color='tomato',     linewidth=2, linestyle='--')
axes[0].set_title('Loss per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot Accuracy
axes[1].plot(history.history['accuracy'],     label='Training Accuracy',   color='royalblue', linewidth=2)
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', color='tomato',    linewidth=2, linestyle='--')
axes[1].set_title('Accuracy per Epoch')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Grafik disimpan ke: training_curve.png")

# LANGKAH 10: Prediksi pada data testing
print("\n[LANGKAH 10] Melakukan prediksi pada data testing...")

predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)

print(f"\n  Prediksi  : {predicted_classes}")
print(f"  Label Asli: {y_test}")

# Hitung akurasi manual
correct = np.sum(predicted_classes == y_test)
print(f"\n  Prediksi benar : {correct}/{len(y_test)} ({correct/len(y_test)*100:.1f}%)")

# LANGKAH 11: Confusion Matrix
print("\n[LANGKAH 11] Membuat Confusion Matrix...")

cm = confusion_matrix(y_test, predicted_classes)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    linewidths=0.5
)
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('True', fontsize=12)
plt.title('Confusion Matrix - Klasifikasi Iris', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Confusion matrix disimpan ke: confusion_matrix.png")

# LANGKAH 12: Fungsi prediksi data baru (interactive input)
print("\n[LANGKAH 12] Prediksi Data Baru")
print("=" * 60)

def predict_new_data():
    """Fungsi untuk memprediksi spesies bunga berdasarkan input pengguna."""
    print("\n--- Masukkan data bunga iris baru ---")
    try:
        sepal_length = float(input("Masukkan sepal length (cm): "))
        sepal_width  = float(input("Masukkan sepal width  (cm): "))
        petal_length = float(input("Masukkan petal length (cm): "))
        petal_width  = float(input("Masukkan petal width  (cm): "))

        # Membuat data array baru
        new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        # Melakukan prediksi
        prediction = model.predict(new_data, verbose=0)
        predicted_class = prediction.argmax(axis=1)

        # Mengonversi hasil prediksi numerik menjadi label asli
        predicted_label = label_encoder.inverse_transform(predicted_class)

        print(f"\n  Input   : SL={sepal_length}, SW={sepal_width}, PL={petal_length}, PW={petal_width}")
        print(f"  Probabilitas: {dict(zip(label_encoder.classes_, prediction[0].round(4)))}")
        print(f"  Prediksi kelas: {predicted_label[0]}")

    except ValueError:
        print("  [ERROR] Input tidak valid. Harap masukkan angka.")

predict_new_data()

print("\n" + "=" * 60)
print("  PERCOBAAN SELESAI")
print("=" * 60)
