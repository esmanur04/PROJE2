#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Veri Yükleme Modülü

Bu modül Fashion-MNIST veri setini yükleme ve temel analiz
işlemlerini gerçekleştiren fonksiyonları içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import train_test_split
import logging

# Logger ayarla
logger = logging.getLogger(__name__)

# Fashion-MNIST sınıf isimleri
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

def load_fashion_mnist():
    """
    Fashion-MNIST veri setini yükler
    
    Returns:
        tuple: (x_train, y_train), (x_test, y_test)
    """
    try:
        logger.info("Fashion-MNIST veri seti yükleniyor...")
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        
        logger.info(f"Eğitim verisi şekli: {x_train.shape}")
        logger.info(f"Eğitim etiketleri şekli: {y_train.shape}")
        logger.info(f"Test verisi şekli: {x_test.shape}")
        logger.info(f"Test etiketleri şekli: {y_test.shape}")
        
        # Veri tiplerini kontrol et
        logger.info(f"Veri tipi: {x_train.dtype}, Etiket tipi: {y_train.dtype}")
        logger.info(f"Piksel değer aralığı: [{x_train.min()}, {x_train.max()}]")
        
        return (x_train, y_train), (x_test, y_test)
        
    except Exception as e:
        logger.error(f"Veri yükleme hatası: {e}")
        raise

def analyze_dataset(x_train, y_train, x_test, y_test, save_plots=True):
    """
    Veri seti analizi yapar ve görselleştirmeler oluşturur
    
    Args:
        x_train: Eğitim görüntüleri
        y_train: Eğitim etiketleri  
        x_test: Test görüntüleri
        y_test: Test etiketleri
        save_plots: Grafikleri kaydet (bool)
    """
    logger.info("Veri seti analizi başlatılıyor...")
    
    # Sınıf dağılımı analizi
    plt.figure(figsize=(15, 5))
    
    # Eğitim seti sınıf dağılımı
    plt.subplot(1, 3, 1)
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    plt.bar(unique_train, counts_train, color='skyblue', alpha=0.7)
    plt.title('Eğitim Seti Sınıf Dağılımı')
    plt.xlabel('Sınıf')
    plt.ylabel('Örnek Sayısı')
    plt.xticks(unique_train, [CLASS_NAMES[i][:8] + '...' for i in unique_train], rotation=45)
    
    # Test seti sınıf dağılımı
    plt.subplot(1, 3, 2)
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    plt.bar(unique_test, counts_test, color='lightcoral', alpha=0.7)
    plt.title('Test Seti Sınıf Dağılımı')
    plt.xlabel('Sınıf')
    plt.ylabel('Örnek Sayısı')
    plt.xticks(unique_test, [CLASS_NAMES[i][:8] + '...' for i in unique_test], rotation=45)
    
    # Karşılaştırmalı dağılım
    plt.subplot(1, 3, 3)
    x_pos = np.arange(len(CLASS_NAMES))
    width = 0.35
    
    plt.bar(x_pos - width/2, counts_train, width, label='Eğitim', alpha=0.7, color='skyblue')
    plt.bar(x_pos + width/2, counts_test, width, label='Test', alpha=0.7, color='lightcoral')
    
    plt.title('Eğitim vs Test Sınıf Dağılımı')
    plt.xlabel('Sınıf')
    plt.ylabel('Örnek Sayısı')
    plt.xticks(x_pos, [name[:8] + '...' for name in CLASS_NAMES], rotation=45)
    plt.legend()
    
    plt.tight_layout()
    if save_plots:
        plt.savefig('results/figures/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Örnek görüntüleri görselleştir
    plot_sample_images(x_train, y_train, save_plots)
    
    # Piksel değer dağılımı
    plot_pixel_distribution(x_train, x_test, save_plots)
    
    # İstatistiksel özet
    print_dataset_summary(x_train, y_train, x_test, y_test)

def plot_sample_images(x_data, y_data, save_plots=True, num_samples=20):
    """
    Her sınıftan örnek görüntüler gösterir
    
    Args:
        x_data: Görüntü verisi
        y_data: Etiket verisi
        save_plots: Grafikleri kaydet (bool)
        num_samples: Her sınıftan kaç örnek (int)
    """
    plt.figure(figsize=(20, 10))
    
    for class_idx in range(10):
        # Bu sınıfa ait görüntüleri bul
        class_indices = np.where(y_data == class_idx)[0]
        selected_indices = np.random.choice(class_indices, min(num_samples//10*2, len(class_indices)), replace=False)
        
        for i, idx in enumerate(selected_indices[:2]):  # Her sınıftan 2 örnek
            plt.subplot(2, 10, class_idx + 1 + i*10)
            plt.imshow(x_data[idx], cmap='gray')
            plt.title(f'{CLASS_NAMES[class_idx]}', fontsize=10)
            plt.axis('off')
    
    plt.suptitle('Fashion-MNIST Örnek Görüntüler', fontsize=16)
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('results/figures/sample_images.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_pixel_distribution(x_train, x_test, save_plots=True):
    """
    Piksel değer dağılımını görselleştirir
    
    Args:
        x_train: Eğitim görüntüleri
        x_test: Test görüntüleri  
        save_plots: Grafikleri kaydet (bool)
    """
    plt.figure(figsize=(15, 5))
    
    # Eğitim seti piksel dağılımı
    plt.subplot(1, 3, 1)
    plt.hist(x_train.flatten(), bins=50, alpha=0.7, color='skyblue', density=True)
    plt.title('Eğitim Seti Piksel Dağılımı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Yoğunluk')
    plt.grid(True, alpha=0.3)
    
    # Test seti piksel dağılımı
    plt.subplot(1, 3, 2)
    plt.hist(x_test.flatten(), bins=50, alpha=0.7, color='lightcoral', density=True)
    plt.title('Test Seti Piksel Dağılımı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Yoğunluk')
    plt.grid(True, alpha=0.3)
    
    # Karşılaştırmalı dağılım
    plt.subplot(1, 3, 3)
    plt.hist(x_train.flatten(), bins=50, alpha=0.5, color='skyblue', density=True, label='Eğitim')
    plt.hist(x_test.flatten(), bins=50, alpha=0.5, color='lightcoral', density=True, label='Test')
    plt.title('Eğitim vs Test Piksel Dağılımı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Yoğunluk')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_plots:
        plt.savefig('results/figures/pixel_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def print_dataset_summary(x_train, y_train, x_test, y_test):
    """
    Veri seti istatistiksel özetini yazdırır
    
    Args:
        x_train, y_train: Eğitim verisi ve etiketleri
        x_test, y_test: Test verisi ve etiketleri
    """
    print("\n" + "="*60)
    print("FASHION-MNIST VERİ SETİ ÖZETİ")
    print("="*60)
    
    print(f"📊 Genel Bilgiler:")
    print(f"   • Toplam sınıf sayısı: {len(np.unique(y_train))}")
    print(f"   • Görüntü boyutu: {x_train.shape[1]}x{x_train.shape[2]} piksel")
    print(f"   • Renk kanalı: Gri tonlama (1 kanal)")
    
    print(f"\n📈 Eğitim Seti:")
    print(f"   • Görüntü sayısı: {x_train.shape[0]:,}")
    print(f"   • Veri boyutu: {x_train.nbytes / (1024**2):.2f} MB")
    print(f"   • Piksel değer aralığı: [{x_train.min()}, {x_train.max()}]")
    print(f"   • Piksel değer ortalaması: {x_train.mean():.2f}")
    print(f"   • Piksel değer std sapması: {x_train.std():.2f}")
    
    print(f"\n📉 Test Seti:")
    print(f"   • Görüntü sayısı: {x_test.shape[0]:,}")
    print(f"   • Veri boyutu: {x_test.nbytes / (1024**2):.2f} MB")
    print(f"   • Piksel değer aralığı: [{x_test.min()}, {x_test.max()}]")
    print(f"   • Piksel değer ortalaması: {x_test.mean():.2f}")
    print(f"   • Piksel değer std sapması: {x_test.std():.2f}")
    
    print(f"\n🏷️  Sınıf Dağılımı:")
    unique_classes, counts = np.unique(y_train, return_counts=True)
    for class_idx, count in zip(unique_classes, counts):
        percentage = (count / len(y_train)) * 100
        print(f"   • {CLASS_NAMES[class_idx]:15}: {count:,} (%{percentage:.1f})")
    
    # Sınıf dengesizliği kontrolü
    min_count, max_count = counts.min(), counts.max()
    imbalance_ratio = max_count / min_count
    print(f"\n⚖️  Sınıf Dengesizliği:")
    print(f"   • En az örnekli sınıf: {min_count:,} görüntü")
    print(f"   • En çok örnekli sınıf: {max_count:,} görüntü")
    print(f"   • Dengesizlik oranı: {imbalance_ratio:.2f}")
    
    if imbalance_ratio > 1.5:
        print("   ⚠️  Veri setinde hafif dengesizlik var")
    else:
        print("   ✅ Veri seti dengeli")
    
    print("="*60)

def create_train_val_split(x_train, y_train, validation_split=0.2, random_state=42):
    """
    Eğitim verisini eğitim ve doğrulama setlerine böler
    
    Args:
        x_train: Eğitim görüntüleri
        y_train: Eğitim etiketleri
        validation_split: Doğrulama oranı (float)
        random_state: Random seed (int)
        
    Returns:
        tuple: x_train_new, x_val, y_train_new, y_val
    """
    logger.info(f"Eğitim verisi %{validation_split*100} doğrulama seti için bölünüyor...")
    
    x_train_new, x_val, y_train_new, y_val = train_test_split(
        x_train, y_train, 
        test_size=validation_split, 
        random_state=random_state,
        stratify=y_train  # Sınıf dengesini koru
    )
    
    logger.info(f"Yeni eğitim seti boyutu: {x_train_new.shape}")
    logger.info(f"Doğrulama seti boyutu: {x_val.shape}")
    
    return x_train_new, x_val, y_train_new, y_val

def explore_class_examples(x_data, y_data, class_idx, num_examples=9):
    """
    Belirli bir sınıftan örnekleri detaylı inceler
    
    Args:
        x_data: Görüntü verisi
        y_data: Etiket verisi
        class_idx: İncelenecek sınıf indeksi (int)
        num_examples: Gösterilecek örnek sayısı (int)
    """
    # Bu sınıfa ait görüntüleri bul
    class_indices = np.where(y_data == class_idx)[0]
    selected_indices = np.random.choice(class_indices, min(num_examples, len(class_indices)), replace=False)
    
    # Görselleştir
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    fig.suptitle(f'{CLASS_NAMES[class_idx]} Sınıfı Örnekleri', fontsize=16)
    
    for i, idx in enumerate(selected_indices):
        row = i // 3
        col = i % 3
        
        axes[row, col].imshow(x_data[idx], cmap='gray')
        axes[row, col].set_title(f'Örnek {i+1}')
        axes[row, col].axis('off')
        
        # Piksel istatistikleri
        img_stats = f'Min: {x_data[idx].min()}\nMax: {x_data[idx].max()}\nMean: {x_data[idx].mean():.1f}'
        axes[row, col].text(0.02, 0.98, img_stats, transform=axes[row, col].transAxes, 
                           fontsize=8, verticalalignment='top', 
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    plt.show()

def get_problematic_samples(x_data, y_data, num_samples=10):
    """
    Potansiyel olarak problematik örnekleri bulur (çok koyu veya çok açık)
    
    Args:
        x_data: Görüntü verisi
        y_data: Etiket verisi
        num_samples: Gösterilecek örnek sayısı (int)
        
    Returns:
        dict: Problematik örneklerin indeksleri
    """
    logger.info("Problematik örnekler araştırılıyor...")
    
    # Her görüntünün ortalama piksel değerini hesapla
    mean_pixels = np.mean(x_data.reshape(x_data.shape[0], -1), axis=1)
    
    # Çok koyu görüntüler (ortalama < 50)
    dark_indices = np.where(mean_pixels < 50)[0]
    
    # Çok açık görüntüler (ortalama > 200)  
    bright_indices = np.where(mean_pixels > 200)[0]
    
    # Düşük kontrastlı görüntüler (std < 30)
    std_pixels = np.std(x_data.reshape(x_data.shape[0], -1), axis=1)
    low_contrast_indices = np.where(std_pixels < 30)[0]
    
    problematic = {
        'dark_samples': dark_indices[:num_samples] if len(dark_indices) > 0 else [],
        'bright_samples': bright_indices[:num_samples] if len(bright_indices) > 0 else [],
        'low_contrast_samples': low_contrast_indices[:num_samples] if len(low_contrast_indices) > 0 else []
    }
    
    logger.info(f"Çok koyu örnek sayısı: {len(dark_indices)}")
    logger.info(f"Çok açık örnek sayısı: {len(bright_indices)}")  
    logger.info(f"Düşük kontrastlı örnek sayısı: {len(low_contrast_indices)}")
    
    return problematic

if __name__ == "__main__":
    # Test kodu
    print("Fashion-MNIST veri yükleme modülü test ediliyor...")
    
    # Veri setini yükle
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    
    # Analiz yap
    analyze_dataset(x_train, y_train, x_test, y_test)
    
    # Problematik örnekleri bul
    problematic = get_problematic_samples(x_train, y_train)
    
    print("Test tamamlandı!")