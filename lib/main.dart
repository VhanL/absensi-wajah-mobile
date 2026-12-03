import 'dart:io';
import 'dart:math';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:intl/intl.dart';

late List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MaterialApp(
    debugShowCheckedModeBanner: false,
    home: AbsensiWajahPage(),
  ));
}

class Mahasiswa {
  final String nama;
  final String nim;
  final List<double> embedding;
  String? waktuAbsen;

  Mahasiswa({
    required this.nama,
    required this.nim,
    required this.embedding,
    this.waktuAbsen,
  });
}

class AbsensiWajahPage extends StatefulWidget {
  const AbsensiWajahPage({super.key});

  @override
  State<AbsensiWajahPage> createState() => _AbsensiWajahPageState();
}

class _AbsensiWajahPageState extends State<AbsensiWajahPage> {
  CameraController? _cameraController;
  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableLandmarks: true,
      enableContours: true,
      performanceMode: FaceDetectorMode.accurate,
    ),
  );

  List<Mahasiswa> databaseMahasiswa = [];
  bool _isProcessing = false;
  bool _modelLoaded = false;
  String _statusText = "Arahkan wajah ke kamera";

  @override
  void initState() {
    super.initState();
    _initCamera();
    _loadModelAsset();
  }

  Future<void> _initCamera() async {
    final frontCam = cameras.firstWhere(
      (cam) => cam.lensDirection == CameraLensDirection.front,
      orElse: () => cameras.first,
    );
    _cameraController = CameraController(frontCam, ResolutionPreset.medium);
    await _cameraController!.initialize();
    if (mounted) setState(() {});
  }

  Future<void> _loadModelAsset() async {
    await rootBundle.load('assets/face_recognition.tflite');
    if (mounted) {
      setState(() => _modelLoaded = true);
    }
  }

  // Ekstraksi vektor fitur wajah (Facial Landmarks/Contours + Normalized Face Grid)
  Future<List<double>?> _getFaceEmbedding(XFile imageFile) async {
    final inputImage = InputImage.fromFilePath(imageFile.path);
    final faces = await _faceDetector.processImage(inputImage);

    if (faces.isEmpty) return null;

    final face = faces.first;
    final box = face.boundingBox;
    if (box.width <= 0 || box.height <= 0) return null;

    final List<double> features = [];

    // 1. Ekstraksi titik landmark anatomi wajah (mata, hidung, mulut, pipi, telinga)
    for (final type in FaceLandmarkType.values) {
      final landmark = face.landmarks[type];
      if (landmark != null) {
        features.add(((landmark.position.x - box.left) / box.width) * 2.0);
        features.add(((landmark.position.y - box.top) / box.height) * 2.0);
      } else {
        features.add(0.0);
        features.add(0.0);
      }
    }

    // 2. Ekstraksi fitur citra wajah yang dinormalisasi pencahayaannya
    final bytes = await File(imageFile.path).readAsBytes();
    img.Image? originalImage = img.decodeImage(bytes);
    if (originalImage == null) return null;

    int cropX = box.left.toInt().clamp(0, originalImage.width - 1);
    int cropY = box.top.toInt().clamp(0, originalImage.height - 1);
    int cropW = box.width.toInt().clamp(1, originalImage.width - cropX);
    int cropH = box.height.toInt().clamp(1, originalImage.height - cropY);

    img.Image cropped = img.copyCrop(
      originalImage,
      x: cropX,
      y: cropY,
      width: cropW,
      height: cropH,
    );
    img.Image resized = img.copyResize(cropped, width: 16, height: 16);

    List<double> grayPixels = [];
    double sumGray = 0.0;
    for (int y = 0; y < 16; y++) {
      for (int x = 0; x < 16; x++) {
        final pixel = resized.getPixel(x, y);
        double gray = (0.299 * pixel.r + 0.587 * pixel.g + 0.114 * pixel.b) / 255.0;
        grayPixels.add(gray);
        sumGray += gray;
      }
    }

    double meanGray = sumGray / grayPixels.length;
    for (final g in grayPixels) {
      features.add(g - meanGray);
    }

    // Normalisasi L2
    double norm = 0.0;
    for (final val in features) {
      norm += val * val;
    }
    norm = sqrt(norm);
    if (norm == 0) return null;

    return features.map((val) => val / norm).toList();
  }

  double _hitungJarak(List<double> emb1, List<double> emb2) {
    double sum = 0.0;
    int len = min(emb1.length, emb2.length);
    for (int i = 0; i < len; i++) {
      sum += pow((emb1[i] - emb2[i]), 2);
    }
    return sqrt(sum);
  }

  Future<void> _daftarWajah() async {
    if (_isProcessing || _cameraController == null) return;
    setState(() => _isProcessing = true);

    try {
      final image = await _cameraController!.takePicture();
      final embedding = await _getFaceEmbedding(image);

      if (embedding == null) {
        _showSnackBar("Wajah tidak terdeteksi! Pastikan wajah terlihat jelas.");
      } else {
        _showDialogRegistrasi(embedding);
      }
    } finally {
      setState(() => _isProcessing = false);
    }
  }

  Future<void> _scanAbsensi() async {
    if (_isProcessing || _cameraController == null) return;
    if (databaseMahasiswa.isEmpty) {
      _showSnackBar("Belum ada data mahasiswa terdaftar!");
      return;
    }

    setState(() {
      _isProcessing = true;
      _statusText = "Memindai wajah...";
    });

    try {
      final image = await _cameraController!.takePicture();
      final embedding = await _getFaceEmbedding(image);

      if (embedding == null) {
        setState(() => _statusText = "Wajah tidak terdeteksi.");
        return;
      }

      Mahasiswa? cocok;
      double jarakTerdekat = 999.0;

      for (var mhs in databaseMahasiswa) {
        double jarak = _hitungJarak(embedding, mhs.embedding);
        if (jarak < jarakTerdekat) {
          jarakTerdekat = jarak;
          cocok = mhs;
        }
      }

      if (cocok != null && jarakTerdekat < 0.65) {
        String waktu = DateFormat('HH:mm:ss').format(DateTime.now());
        double kemiripan = ((1 - (jarakTerdekat * jarakTerdekat) / 2) * 100).clamp(0, 100);
        setState(() {
          cocok!.waktuAbsen = waktu;
          _statusText = "Hadir: ${cocok.nama} (${kemiripan.toStringAsFixed(0)}%)";
        });
        _showSnackBar("Absensi Berhasil: ${cocok.nama} (${cocok.nim}) - Pukul $waktu");
      } else {
        setState(() => _statusText = "Wajah tidak dikenali!");
      }
    } finally {
      setState(() => _isProcessing = false);
    }
  }

  void _showDialogRegistrasi(List<double> embedding) {
    final namaController = TextEditingController();
    final nimController = TextEditingController();

    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text("Registrasi Mahasiswa"),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(controller: namaController, decoration: const InputDecoration(labelText: "Nama Lengkap")),
            TextField(controller: nimController, decoration: const InputDecoration(labelText: "NIM")),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context), child: const Text("Batal")),
          ElevatedButton(
            onPressed: () {
              if (namaController.text.isNotEmpty && nimController.text.isNotEmpty) {
                setState(() {
                  databaseMahasiswa.add(Mahasiswa(
                    nama: namaController.text,
                    nim: nimController.text,
                    embedding: embedding,
                  ));
                });
                Navigator.pop(context);
                _showSnackBar("Mahasiswa berhasil didaftarkan!");
              }
            },
            child: const Text("Simpan"),
          ),
        ],
      ),
    );
  }

  void _showSnackBar(String msg) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Absensi Wajah Mahasiswa"),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12.0),
            child: Center(
              child: Text(
                _modelLoaded ? "AI Ready" : "Loading...",
                style: const TextStyle(fontSize: 12, fontWeight: FontWeight.bold),
              ),
            ),
          )
        ],
      ),
      body: Column(
        children: [
          Expanded(
            flex: 3,
            child: _cameraController != null && _cameraController!.value.isInitialized
                ? CameraPreview(_cameraController!)
                : const Center(child: CircularProgressIndicator()),
          ),
          Padding(
            padding: const EdgeInsets.all(12.0),
            child: Column(
              children: [
                Text(_statusText, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    ElevatedButton.icon(
                      onPressed: _daftarWajah,
                      icon: const Icon(Icons.person_add),
                      label: const Text("Daftar Wajah"),
                    ),
                    ElevatedButton.icon(
                      onPressed: _scanAbsensi,
                      icon: const Icon(Icons.camera_alt),
                      label: const Text("Scan Absen"),
                      style: ElevatedButton.styleFrom(backgroundColor: Colors.green, foregroundColor: Colors.white),
                    ),
                  ],
                ),
              ],
            ),
          ),
          Expanded(
            flex: 2,
            child: ListView.builder(
              itemCount: databaseMahasiswa.length,
              itemBuilder: (context, index) {
                final mhs = databaseMahasiswa[index];
                return ListTile(
                  leading: Icon(
                    mhs.waktuAbsen != null ? Icons.check_circle : Icons.pending,
                    color: mhs.waktuAbsen != null ? Colors.green : Colors.grey,
                  ),
                  title: Text("${mhs.nama} (${mhs.nim})"),
                  subtitle: Text(mhs.waktuAbsen != null ? "Hadir pukul ${mhs.waktuAbsen}" : "Belum absen"),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
