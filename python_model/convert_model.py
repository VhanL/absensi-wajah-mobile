import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 1. Contoh Arsitektur Ekstraktor Fitur Wajah Sederhana (Embedding Model) dengan Keras
def build_face_embedding_model(input_shape=(112, 112, 3)):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Transfer learning

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128),  # Menghasilkan 128-dimensi vector wajah
        layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1)) # Normalisasi L2
    ])
    return model

if __name__ == "__main__":
    print("Membangun model ekstraktor fitur wajah...")
    model = build_face_embedding_model()

    # 2. Konversi model Keras/TensorFlow ke TensorFlow Lite (.tflite)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Simpan file model ke folder assets Flutter
    output_path = '../assets/face_recognition.tflite'
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    print(f"Model berhasil dikonversi dan disimpan ke {output_path}!")
