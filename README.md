# Sistem Absensi Mahasiswa Berbasis Pengenalan Wajah

## Struktur Folder
- `python_model/convert_model.py` : Script Python (TensorFlow/Keras & OpenCV) untuk membuat dan mengonversi model pengenalan wajah ke format `.tflite`.
- `lib/main.dart` : Kode utama aplikasi mobile Flutter.
- `pubspec.yaml` : Daftar dependensi/library Flutter.
- `assets/` : Folder penyimpanan file `face_recognition.tflite`.

## Cara Menjalankan & Build APK
1. Buat project Flutter baru: `flutter create absensi_wajah`
2. Timpa file `pubspec.yaml` dan `lib/main.dart` dengan file dari folder ini, lalu buat folder `assets`.
3. Masuk ke folder `python_model` dan jalankan `python convert_model.py` (pastikan `tensorflow` dan `opencv-python` sudah terinstal) untuk menghasilkan `assets/face_recognition.tflite`.
4. Jalankan `flutter pub get` di root folder project.
5. Build APK untuk dikirim ke dosen: `flutter build apk --release`
6. File APK hasil build terletak di: `build/app/outputs/flutter-apk/app-release.apk`
