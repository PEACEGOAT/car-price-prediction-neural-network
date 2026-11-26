# Car Price Prediction Using Neural Network

Prediksi harga mobil menggunakan model Neural Network (Deep Learning) berdasarkan spesifikasi dan karakteristik kendaraan. Model dibuat dengan TensorFlow/Keras dan dievaluasi menggunakan RMSE serta MAE.

Seluruh kode ada di satu notebook: `car-price-prediction-neural-network.ipynb`. Notebook membaca dataset dari file `Automobile_data.csv`.

## Dataset

Dataset berisi 205 data mobil dengan 26 kolom, termasuk kolom target `price`. Beberapa atribut yang digunakan antara lain:

- Identitas dan kategori mobil: `make`, `fuel-type`, `aspiration`, `body-style`, `drive-wheels`, dan `engine-location`.
- Dimensi dan bobot: `wheel-base`, `length`, `width`, `height`, dan `curb-weight`.
- Spesifikasi mesin: `engine-type`, `num-of-cylinders`, `engine-size`, `bore`, `stroke`, `horsepower`, dan `peak-rpm`.
- Konsumsi bahan bakar: `city-mpg` dan `highway-mpg`.

Nilai kosong pada data mentah ditandai dengan `?`. Kolom `price` memiliki 4 nilai kosong. Setelah baris dengan harga kosong dihapus, data yang digunakan berjumlah 201 baris.

File `Automobile_data.csv` tidak disertakan di repository ini, jadi perlu disediakan secara terpisah sebelum notebook dijalankan.

## Metode

1. **Pembersihan data:** mengganti tanda `?` menjadi `NaN`, mengubah `price` menjadi numerik, lalu menghapus 4 baris yang tidak memiliki nilai harga.
2. **Imputasi:** mengisi nilai kosong pada kolom numerik dengan median dan kolom kategorikal dengan modus. Setelah proses ini, tidak ada nilai kosong yang tersisa.
3. **Encoding:** mengubah fitur kategorikal menggunakan `pd.get_dummies()` dengan `drop_first=True`.
4. **Pembagian data:** membagi data menjadi 80% training (160 baris) dan 20% testing (41 baris), menggunakan `random_state=42`.
5. **Standardisasi:** menggunakan `StandardScaler` yang di-fit pada data training, lalu diterapkan ke data testing.
6. **Model:** Neural Network dengan tiga hidden layer berisi 128, 64, dan 32 neuron menggunakan aktivasi ReLU. Layer output berisi satu neuron untuk memprediksi harga.
7. **Training:** menggunakan optimizer Adam, loss Mean Squared Error (MSE), metrik MAE, batch size 16, dan maksimal 200 epoch. `EarlyStopping` digunakan dengan pemantauan `val_loss`, patience 20, dan `restore_best_weights=True`.

## Hasil

Pada notebook terdapat dua percobaan model. Percobaan pertama dilakukan sebelum beberapa kolom numerik yang masih bertipe teks dikonversi menjadi angka. Setelah konversi tipe data dan preprocessing ulang, jumlah fitur hasil encoding berkurang dari 259 menjadi 64.

Hasil evaluasi pada data testing:

| Percobaan | Jumlah fitur | RMSE | MAE |
|---|---:|---:|---:|
| Sebelum konversi tipe data | 259 | 7.536,75 | 4.073,59 |
| Setelah konversi tipe data | 64 | 3.219,22 | 2.124,54 |

Model setelah perbaikan preprocessing menghasilkan RMSE 3.219,22 dan MAE 2.124,54. Dibandingkan percobaan pertama, RMSE turun sekitar 57,3% dan MAE turun sekitar 47,8%.

Notebook juga menampilkan grafik training loss dan validation loss, serta scatter plot yang membandingkan harga aktual dengan harga prediksi. Dari evaluasi tersebut, model sudah dapat mempelajari pola harga mobil, tetapi prediksi masih memiliki selisih yang cukup besar pada sebagian data, terutama mobil dengan harga tinggi.

## Keterbatasan

- Dataset hanya berisi 205 baris, dan 201 baris digunakan setelah data dengan `price` kosong dihapus.
- Evaluasi dilakukan dengan satu kali pembagian training dan testing, belum menggunakan cross-validation.
- Imputasi nilai kosong dilakukan sebelum train-test split. Dengan demikian, nilai median dan modus dihitung dari seluruh data, termasuk data yang kemudian masuk ke testing.
- Model menggunakan hasil one-hot encoding dengan 64 fitur, sementara jumlah data relatif sedikit. Hal ini dapat membuat model rentan terhadap overfitting.
- Nilai RMSE dan MAE masih menunjukkan adanya selisih antara harga aktual dan prediksi. Hasil ini belum cukup untuk menyatakan model siap digunakan untuk penentuan harga mobil secara nyata.

## Cara menjalankan

1. Siapkan file `Automobile_data.csv` dan letakkan di lokasi yang sesuai dengan path pada notebook (`/content/Automobile_data.csv` jika menggunakan Google Colab).
2. Install library yang digunakan jika belum tersedia: pandas, NumPy, Matplotlib, scikit-learn, dan TensorFlow.
3. Buka notebook di Google Colab atau Jupyter.
4. Jalankan seluruh sel secara berurutan.

## Struktur repo

```text
car-price-prediction-neural-network/
├── car-price-prediction-neural-network.ipynb
├── Automobile_data.csv
└── README.md
```

Jika dataset tidak ingin disimpan di repository, hapus `Automobile_data.csv` dari contoh struktur repo dan jelaskan cara mendapatkannya pada bagian Dataset.
