#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Grad-CAM Görselleştirme Modülü

Bu modül Gradient-weighted Class Activation Mapping (Grad-CAM)
ve Eigen-CAM tekniklerini kullanarak CNN modellerinin karar
verme süreçlerini görselleştiren fonksiyonları içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
import cv2
import logging
import os

# Logger ayarla
logger = logging.getLogger(__name__)

# Fashion-MNIST sınıf isimleri
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Grad-CAM heatmap oluşturur
    
    Args:
        img_array: Giriş görüntü array'i (batch_size, height, width, channels)
        model: Keras modeli
        last_conv_layer_name: Son konvolüsyon katmanının adı
        pred_index: Hedef sınıf indeksi (None ise en yüksek tahmin)
        
    Returns:
        numpy.ndarray: Heatmap array'i
    """
    # Grad-CAM modeli oluştur
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Gradyanları hesapla
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Son konvolüsyon katmanının çıktısına göre gradyanları al
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # Global average pooling ile gradyan ağırlıklarını hesapla
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Feature map'leri ağırlıkla
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalizasyon
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()

def create_superimposed_image(img, heatmap, alpha=0.4):
    """
    Heatmap'i orijinal görüntü üzerine bindirir
    
    Args:
        img: Orijinal görüntü (28x28)
        heatmap: Grad-CAM heatmap
        alpha: Heatmap şeffaflığı
        
    Returns:
        numpy.ndarray: Birleştirilmiş görüntü
    """
    # Heatmap'i orijinal görüntü boyutuna getir
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Heatmap'i 0-255 aralığına getir
    heatmap_resized = np.uint8(255 * heatmap_resized)
    
    # Colormap uygula (jet)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    # Orijinal görüntüyü RGB'ye çevir
    if len(img.shape) == 2:  # Grayscale
        img_rgb = cv2.cvtColor(np.uint8(255 * img), cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = np.uint8(255 * img)
    
    # Heatmap'i orijinal görüntü üzerine bindir
    superimposed_img = heatmap_colored * alpha + img_rgb * (1 - alpha)
    
    return np.uint8(superimposed_img)

def get_last_conv_layer_name(model):
    """
    Modeldeki son konvolüsyon katmanının adını bulur
    
    Args:
        model: Keras modeli
        
    Returns:
        str: Son konvolüsyon katmanının adı
    """
    conv_layers = []
    for layer in model.layers:
        if 'conv' in layer.name.lower():
            conv_layers.append(layer.name)
    
    if conv_layers:
        return conv_layers[-1]
    else:
        logger.error("Modelde konvolüsyon katmanı bulunamadı!")
        return None

def generate_gradcam_for_sample(model, img, true_label, pred_label, 
                               last_conv_layer_name=None, class_names=None):
    """
    Tek bir örnek için Grad-CAM görselleştirmesi oluşturur
    
    Args:
        model: Keras modeli
        img: Giriş görüntüsü
        true_label: Gerçek etiket
        pred_label: Tahmin edilen etiket
        last_conv_layer_name: Son konvolüsyon katmanı adı
        class_names: Sınıf isimleri
        
    Returns:
        dict: Grad-CAM sonuçları
    """
    if class_names is None:
        class_names = CLASS_NAMES
    
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)
        if last_conv_layer_name is None:
            return None
    
    # Görüntüyü model için hazırla
    if len(img.shape) == 2:
        img_array = np.expand_dims(img, axis=[0, -1])  # (1, 28, 28, 1)
    else:
        img_array = np.expand_dims(img, axis=0)  # (1, 28, 28, 1)
    
    # Tahmin yap
    preds = model.predict(img_array, verbose=0)
    pred_confidence = np.max(preds[0])
    
    # Grad-CAM heatmap'leri oluştur
    # 1. Tahmin edilen sınıf için
    pred_heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_label)
    
    # 2. Gerçek sınıf için (eğer farklıysa)
    true_heatmap = None
    if true_label != pred_label:
        true_heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, true_label)
    
    # Superimposed görüntüler oluştur
    original_img = img.squeeze() if len(img.shape) > 2 else img
    pred_superimposed = create_superimposed_image(original_img, pred_heatmap)
    
    true_superimposed = None
    if true_heatmap is not None:
        true_superimposed = create_superimposed_image(original_img, true_heatmap)
    
    results = {
        'original_image': original_img,
        'predicted_class': class_names[pred_label],
        'true_class': class_names[true_label],
        'prediction_confidence': pred_confidence,
        'pred_heatmap': pred_heatmap,
        'true_heatmap': true_heatmap,
        'pred_superimposed': pred_superimposed,
        'true_superimposed': true_superimposed,
        'is_correct': true_label == pred_label
    }
    
    return results

def visualize_gradcam_sample(gradcam_results, save_path=None):
    """
    Tek bir örnek için Grad-CAM sonuçlarını görselleştirir
    
    Args:
        gradcam_results: generate_gradcam_for_sample çıktısı
        save_path: Kayıt yolu (opsiyonel)
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Orijinal görüntü
    axes[0, 0].imshow(gradcam_results['original_image'], cmap='gray')
    axes[0, 0].set_title('Orijinal Görüntü', fontweight='bold')
    axes[0, 0].axis('off')
    
    # Tahmin heatmap
    axes[0, 1].imshow(gradcam_results['pred_heatmap'], cmap='jet')
    axes[0, 1].set_title(f'Grad-CAM\n{gradcam_results["predicted_class"]}', fontweight='bold')
    axes[0, 1].axis('off')
    
    # Tahmin superimposed
    axes[0, 2].imshow(gradcam_results['pred_superimposed'])
    axes[0, 2].set_title(f'Superimposed\nConf: {gradcam_results["prediction_confidence"]:.3f}', 
                        fontweight='bold')
    axes[0, 2].axis('off')
    
    # Alt satır
    if not gradcam_results['is_correct'] and gradcam_results['true_heatmap'] is not None:
        # Gerçek sınıf heatmap
        axes[1, 0].imshow(gradcam_results['true_heatmap'], cmap='jet')
        axes[1, 0].set_title(f'True Class Grad-CAM\n{gradcam_results["true_class"]}', 
                           fontweight='bold', color='green')
        axes[1, 0].axis('off')
        
        # Gerçek sınıf superimposed
        axes[1, 1].imshow(gradcam_results['true_superimposed'])
        axes[1, 1].set_title('True Class\nSuperimposed', fontweight='bold', color='green')
        axes[1, 1].axis('off')
        
        # Karşılaştırma
        axes[1, 2].text(0.5, 0.7, '❌ YANLIŞ TAHMİN', ha='center', va='center',
                       fontsize=16, fontweight='bold', color='red', 
                       transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.5, 0.5, f'Tahmin: {gradcam_results["predicted_class"]}', 
                       ha='center', va='center', fontsize=12,
                       transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.5, 0.3, f'Gerçek: {gradcam_results["true_class"]}', 
                       ha='center', va='center', fontsize=12,
                       transform=axes[1, 2].transAxes, color='green')
        axes[1, 2].axis('off')
    else:
        # Doğru tahmin
        axes[1, 0].text(0.5, 0.5, '✅ DOĞRU TAHMİN', ha='center', va='center',
                       fontsize=16, fontweight='bold', color='green',
                       transform=axes[1, 0].transAxes)
        axes[1, 0].axis('off')
        
        axes[1, 1].text(0.5, 0.5, f'{gradcam_results["true_class"]}', 
                       ha='center', va='center', fontsize=14, fontweight='bold',
                       transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
        
        axes[1, 2].text(0.5, 0.5, f'Güven: {gradcam_results["prediction_confidence"]:.3f}', 
                       ha='center', va='center', fontsize=14, fontweight='bold',
                       transform=axes[1, 2].transAxes)
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def generate_gradcam_visualizations(model, images, true_labels, pred_labels, 
                                  n_samples=20, save_dir='results/figures/gradcam/'):
    """
    Birden fazla örnek için Grad-CAM görselleştirmeleri oluşturur
    
    Args:
        model: Keras modeli
        images: Giriş görüntüleri
        true_labels: Gerçek etiketler
        pred_labels: Tahmin edilen etiketler
        n_samples: Görselleştirilecek örnek sayısı
        save_dir: Kayıt dizini
    """
    logger.info(f"Grad-CAM görselleştirmeleri oluşturuluyor. {n_samples} örnek...")
    
    # Kayıt dizinini oluştur
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'correct'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'incorrect'), exist_ok=True)
    
    # Son konvolüsyon katmanını bul
    last_conv_layer = get_last_conv_layer_name(model)
    if last_conv_layer is None:
        logger.error("Son konvolüsyon katmanı bulunamadı!")
        return
    
    logger.info(f"Son konvolüsyon katmanı: {last_conv_layer}")
    
    # Doğru ve yanlış tahminleri ayır
    correct_indices = np.where(true_labels == pred_labels)[0]
    incorrect_indices = np.where(true_labels != pred_labels)[0]
    
    # Her kategoriden örnek seç
    n_correct = min(n_samples // 2, len(correct_indices))
    n_incorrect = min(n_samples // 2, len(incorrect_indices))
    
    selected_correct = np.random.choice(correct_indices, n_correct, replace=False) if len(correct_indices) > 0 else []
    selected_incorrect = np.random.choice(incorrect_indices, n_incorrect, replace=False) if len(incorrect_indices) > 0 else []
    
    # Doğru tahminler
    for i, idx in enumerate(selected_correct):
        logger.info(f"Doğru tahmin {i+1}/{n_correct} işleniyor...")
        
        gradcam_results = generate_gradcam_for_sample(
            model, images[idx], true_labels[idx], pred_labels[idx], last_conv_layer
        )
        
        if gradcam_results:
            save_path = os.path.join(save_dir, 'correct', f'correct_sample_{i+1}.png')
            visualize_gradcam_sample(gradcam_results, save_path)
    
    # Yanlış tahminler
    for i, idx in enumerate(selected_incorrect):
        logger.info(f"Yanlış tahmin {i+1}/{n_incorrect} işleniyor...")
        
        gradcam_results = generate_gradcam_for_sample(
            model, images[idx], true_labels[idx], pred_labels[idx], last_conv_layer
        )
        
        if gradcam_results:
            save_path = os.path.join(save_dir, 'incorrect', f'incorrect_sample_{i+1}.png')
            visualize_gradcam_sample(gradcam_results, save_path)
    
    # Özet görselleştirme
    create_gradcam_summary(model, images, true_labels, pred_labels, 
                          os.path.join(save_dir, 'gradcam_summary.png'))
    
    logger.info(f"Grad-CAM görselleştirmeleri tamamlandı: {save_dir}")

def create_gradcam_summary(model, images, true_labels, pred_labels, save_path):
    """
    Grad-CAM örneklerinin özet görselleştirmesi
    
    Args:
        model: Keras modeli
        images: Giriş görüntüleri
        true_labels: Gerçek etiketler
        pred_labels: Tahmin edilen etiketler
        save_path: Kayıt yolu
    """
    logger.info("Grad-CAM özet görselleştirmesi oluşturuluyor...")
    
    last_conv_layer = get_last_conv_layer_name(model)
    if last_conv_layer is None:
        return
    
    # Her sınıftan bir örnek seç
    examples_per_class = {}
    for class_idx in range(len(CLASS_NAMES)):
        class_indices = np.where(true_labels == class_idx)[0]
        if len(class_indices) > 0:
            # Doğru tahmin edilen bir örnek bul
            correct_for_class = class_indices[true_labels[class_indices] == pred_labels[class_indices]]
            if len(correct_for_class) > 0:
                selected_idx = np.random.choice(correct_for_class)
            else:
                selected_idx = np.random.choice(class_indices)
            examples_per_class[class_idx] = selected_idx
    
    # 5x2 grid oluştur (10 sınıf için)
    fig, axes = plt.subplots(5, 4, figsize=(16, 20))
    axes = axes.ravel()
    
    for class_idx, img_idx in examples_per_class.items():
        gradcam_results = generate_gradcam_for_sample(
            model, images[img_idx], true_labels[img_idx], pred_labels[img_idx], last_conv_layer
        )
        
        if gradcam_results:
            # Orijinal görüntü
            row_start = class_idx * 2
            axes[row_start].imshow(gradcam_results['original_image'], cmap='gray')
            axes[row_start].set_title(f'{CLASS_NAMES[class_idx]}\n(Orijinal)', fontweight='bold')
            axes[row_start].axis('off')
            
            # Grad-CAM superimposed
            axes[row_start + 1].imshow(gradcam_results['pred_superimposed'])
            status = "✅" if gradcam_results['is_correct'] else "❌"
            axes[row_start + 1].set_title(f'{status} Grad-CAM\n({gradcam_results["prediction_confidence"]:.3f})', 
                                        fontweight='bold')
            axes[row_start + 1].axis('off')
    
    plt.suptitle('Fashion-MNIST Sınıfları için Grad-CAM Analizi', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def eigen_cam(model, img_array, layer_name, class_idx=None):
    """
    Eigen-CAM implementasyonu (gradient-free)
    
    Args:
        model: Keras modeli
        img_array: Giriş görüntü array'i
        layer_name: Hedef katman adı
        class_idx: Hedef sınıf indeksi
        
    Returns:
        numpy.ndarray: Eigen-CAM heatmap
    """
    # Feature extraction model
    feature_model = Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
    
    # Feature map'leri al
    features = feature_model.predict(img_array, verbose=0)
    
    if class_idx is None:
        # En yüksek tahmin sınıfını kullan
        preds = model.predict(img_array, verbose=0)
        class_idx = np.argmax(preds[0])
    
    # Feature map'leri reshape et
    features_reshaped = features.reshape(features.shape[-1], -1)  # (n_filters, height*width)
    
    # SVD uygula
    U, S, Vt = np.linalg.svd(features_reshaped, full_matrices=False)
    
    # İlk principal component'i al
    first_pc = Vt[0]
    
    # Original shape'e geri getir
    original_shape = features.shape[1:3]  # (height, width)
    eigen_cam_map = first_pc.reshape(original_shape)
    
    # Normalizasyon
    eigen_cam_map = np.maximum(eigen_cam_map, 0)
    eigen_cam_map = eigen_cam_map / np.max(eigen_cam_map) if np.max(eigen_cam_map) > 0 else eigen_cam_map
    
    return eigen_cam_map

def compare_gradcam_vs_eigencam(model, img, true_label, pred_label, save_path=None):
    """
    Grad-CAM ve Eigen-CAM karşılaştırması
    
    Args:
        model: Keras modeli
        img: Giriş görüntüsü
        true_label: Gerçek etiket
        pred_label: Tahmin edilen etiket
        save_path: Kayıt yolu
    """
    last_conv_layer = get_last_conv_layer_name(model)
    if last_conv_layer is None:
        return
    
    # Görüntüyü hazırla
    if len(img.shape) == 2:
        img_array = np.expand_dims(img, axis=[0, -1])
    else:
        img_array = np.expand_dims(img, axis=0)
    
    # Grad-CAM
    gradcam_heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer, pred_label)
    
    # Eigen-CAM
    eigencam_heatmap = eigen_cam(model, img_array, last_conv_layer, pred_label)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Orijinal görüntü
    original_img = img.squeeze() if len(img.shape) > 2 else img
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title('Orijinal Görüntü', fontweight='bold')
    axes[0, 0].axis('off')
    
    # Grad-CAM heatmap
    axes[0, 1].imshow(gradcam_heatmap, cmap='jet')
    axes[0, 1].set_title('Grad-CAM Heatmap', fontweight='bold')
    axes[0, 1].axis('off')
    
    # Grad-CAM superimposed
    gradcam_superimposed = create_superimposed_image(original_img, gradcam_heatmap)
    axes[0, 2].imshow(gradcam_superimposed)
    axes[0, 2].set_title('Grad-CAM Superimposed', fontweight='bold')
    axes[0, 2].axis('off')
    
    # Eigen-CAM heatmap
    axes[1, 1].imshow(eigencam_heatmap, cmap='jet')
    axes[1, 1].set_title('Eigen-CAM Heatmap', fontweight='bold')
    axes[1, 1].axis('off')
    
    # Eigen-CAM superimposed
    eigencam_superimposed = create_superimposed_image(original_img, eigencam_heatmap)
    axes[1, 2].imshow(eigencam_superimposed)
    axes[1, 2].set_title('Eigen-CAM Superimposed', fontweight='bold')
    axes[1, 2].axis('off')
    
    # Bilgi
    axes[1, 0].text(0.5, 0.7, f'Tahmin: {CLASS_NAMES[pred_label]}', 
                   ha='center', va='center', fontsize=12, fontweight='bold',
                   transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.5, 0.5, f'Gerçek: {CLASS_NAMES[true_label]}', 
                   ha='center', va='center', fontsize=12, fontweight='bold',
                   transform=axes[1, 0].transAxes)
    
    status = "✅ Doğru" if true_label == pred_label else "❌ Yanlış"
    color = 'green' if true_label == pred_label else 'red'
    axes[1, 0].text(0.5, 0.3, status, ha='center', va='center', 
                   fontsize=14, fontweight='bold', color=color,
                   transform=axes[1, 0].transAxes)
    axes[1, 0].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

if __name__ == "__main__":
    # Test kodu
    print("Grad-CAM modülü test ediliyor...")
    
    # Test için basit bir CNN model oluştur
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense
    
    test_model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), name='conv2d_1'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu', name='conv2d_2'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu', name='conv2d_3'),
        GlobalAveragePooling2D(),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')
    ])
    
    test_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Test verisi oluştur
    test_img = np.random.random((28, 28))
    test_img_array = np.expand_dims(test_img, axis=[0, -1])
    
    print("Son konvolüsyon katmanı:", get_last_conv_layer_name(test_model))
    
    # Grad-CAM test
    try:
        heatmap = make_gradcam_heatmap(test_img_array, test_model, 'conv2d_3', pred_index=0)
        print(f"Grad-CAM heatmap shape: {heatmap.shape}")
        print("Grad-CAM test başarılı!")
    except Exception as e:
        print(f"Grad-CAM test hatası: {e}")
    
    # Eigen-CAM test
    try:
        eigen_heatmap = eigen_cam(test_model, test_img_array, 'conv2d_3', class_idx=0)
        print(f"Eigen-CAM heatmap shape: {eigen_heatmap.shape}")
        print("Eigen-CAM test başarılı!")
    except Exception as e:
        print(f"Eigen-CAM test hatası: {e}")
    
    print("Test tamamlandı!")