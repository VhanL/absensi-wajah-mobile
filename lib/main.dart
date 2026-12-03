import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:intl/intl.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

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
  Interpreter? _interpreter;
  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(performanceMode: FaceDetectorMode.accurate),
  );

  List<Mahasiswa> databaseMahasiswa = [];
  bool _isProcessing = false;
  String _statusText = "Arahkan wajah ke kamera";

  @override
  void initState() {
    super.initState();
    _initCamera();
    _loadModel();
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

  Future<void> _loadModel() async {
    _interpreter = await Interpreter.fromAsset('assets/face_recognition.tflite');
  }

  Future<List<double>?> _getFaceEmbedding(XFile imageFile) async {
    final inputImage = InputImage.fromFilePath(imageFile.path);
    final faces = await _faceDetector.processImage(inputImage);

    if (faces.isEmpty) return null;

    final face = faces.first.boundingBox;
    final bytes = await File(imageFile.path).readAsBytes();
    img.Image? originalImage = img.decodeImage(bytes);
    if (originalImage == null) return null;

    img.Image cropped = img.copyCrop(
      originalImage,
      x: max(0, face.left.toInt()),
      y: max(0, face.top.toInt()),
      width: min(originalImage.width - face.left.toInt(), face.width.toInt()),
      height: min(originalImage.height - face.top.toInt(), face.height.toInt()),
    );
    img.Image resized = img.copyResize(cropped, width: 112, height: 112);

    var input = Float32List(1 * 112 * 112 * 3);
    int pixelIndex = 0;
    for (int y = 0; y < 112; y++) {
      for (int x = 0; x < 112; x++) {
        final pixel = resized.getPixel(x, y);
        input[pixelIndex++] = (pixel.r - 127.5) / 128.0;
        input[pixelIndex++] = (pixel.g - 127.5) / 128.0;
        input[pixelIndex++] = (pixel.b - 127.5) / 128.0;
      }
    }

    var output = List.filled(1 * 128, 0.0).reshape([1, 128]);
    _interpreter!.run(input.reshape([1, 112, 112, 3]), output);
    return List<double>.from(output[0]);
  }

  double _hitungJarak(List<double> emb1, List<double> emb2) {
    double sum = 0.0;
    for (int i = 0; i < emb1.length; i++) {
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
        _showSnackBar("Wajah tidak terdeteksi! Coba lagi.");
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

      if (cocok != null && jarakTerdekat < 0.85) {
        String waktu = DateFormat('HH:mm:ss').format(DateTime.now());
        setState(() {
          cocok!.waktuAbsen = waktu;
          _statusText = "Hadir: ${cocok.nama} ($waktu)";
        });
        _showSnackBar("Absensi Berhasil: ${cocok.nama} (${cocok.nim})");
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
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Absensi Wajah Mahasiswa")),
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
