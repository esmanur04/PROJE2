#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Veri Ön İşleme Modülü

Bu modül veri ön işleme, normalizasyon ve data augmentation
işlemlerini gerçekleştiren fonksiyonları içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.imagenet_utils import preprocess_input
import logging

# Logger ayarla
logger = logging.getLogger(__name__)

def preprocess_data(x_train, y_train, x_test, y_test, normalize_method='minmax'):
    """
    Veri ön işleme pipeline'ı
    
    Args:
        x_train, y_train: Eğitim verisi ve etiketleri
        x_test, y_test: Test verisi ve etiketleri
        normalize_method: Normalizasyon yöntemi ('minmax', 'zscore', 'standard')
        
    Returns:
        tuple: İşlenmiş veri (x_train, x_test, y_train, y_test)
    """
    logger.info("Veri ön işleme başlatılıyor...")
    
    # 1. Veri tipini float32'ye çevir (GPU uyumluluğu için)
    x_train = x_train.astype('float32')
    x_test = x_test.astype('float32')
    
    logger.info(f"Veri tipi float32'ye çevrildi. Shape: {x_train.shape}")
    
    # 2. Boyut genişletme (CNN için 4D tensor gerekli)
    if len(x_train.shape) == 3:  # (samples, height, width)
        x_train = np.expand_dims(x_train, axis=-1)  # (samples, height, width, channels)
        x_test = np.expand_dims(x_test, axis=-1)
        logger.info(f"Boyut genişletildi. Yeni shape: {x_train.shape}")
    
    # 3. Normalizasyon
    if normalize_method == 'minmax':
        # Min-Max normalizasyonu (0-1 aralığı)
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        logger.info("Min-Max normalizasyonu uygulandı (0-1 aralığı)")
        
    elif normalize_method == 'zscore':
        # Z-score normalizasyonu (ortalama=0, std=1)
        train_mean = x_train.mean()
        train_std = x_train.std()
        x_train = (x_train - train_mean) / train_std
        x_test = (x_test - train_mean) / train_std  # Test setinde train istatistikleri kullan
        logger.info(f"Z-score normalizasyonu uygulandı. Mean: {train_mean:.2f}, Std: {train_std:.2f}")
        
    elif normalize_method == 'standard':
        # Standart normalizasyon (-1, 1 aralığı)
        x_train = (x_train - 127.5) / 127.5
        x_test = (x_test - 127.5) / 127.5
        logger.info("Standart normalizasyon uygulandı (-1, 1 aralığı)")
    
    # 4. Etiketleri one-hot encoding'e çevir
    num_classes = len(np.unique(y_train))
    y_train_categorical = to_categorical(y_train, num_classes)
    y_test_categorical = to_categorical(y_test, num_classes)
    
    logger.info(f"One-hot encoding uygulandı. Sınıf sayısı: {num_classes}")
    logger.info(f"Etiket shape: {y_train_categorical.shape}")
    
    # 5. İşlenmiş veri istatistikleri
    logger.info(f"İşlenmiş veri istatistikleri:")
    logger.info(f"  Train - Min: {x_train.min():.4f}, Max: {x_train.max():.4f}, Mean: {x_train.mean():.4f}")
    logger.info(f"  Test  - Min: {x_test.min():.4f}, Max: {x_test.max():.4f}, Mean: {x_test.mean():.4f}")
    
    return x_train, x_test, y_train_categorical, y_test_categorical

def create_data_augmentation(x_train, y_train, validation_split=0.2, augmentation_params=None):
    """
    Data augmentation pipeline oluşturur
    
    Args:
        x_train: Eğitim görüntüleri
        y_train: Eğitim etiketleri
        validation_split: Doğrulama oranı
        augmentation_params: Augmentation parametreleri (dict)
        
    Returns:
        tuple: (train_generator, validation_generator)
    """
    logger.info("Data augmentation pipeline oluşturuluyor...")
    
    # Varsayılan augmentation parametreleri
    if augmentation_params is None:
        augmentation_params = {
            'rotation_range': 15,           # Döndürme açısı (derece)
            'width_shift_range': 0.1,      # Yatay kaydırma
            'height_shift_range': 0.1,     # Dikey kaydırma
            'shear_range': 0.1,            # Kesme dönüşümü
            'zoom_range': 0.1,             # Zoom aralığı
            'horizontal_flip': True,        # Yatay çevirme
            'fill_mode': 'nearest',         # Boş piksel doldurma modu
            'brightness_range': [0.8, 1.2] # Parlaklık ayarı
        }
    
    # Eğitim verisi için augmentation
    train_datagen = ImageDataGenerator(
        validation_split=validation_split,
        **augmentation_params
    )
    
    # Doğrulama verisi için sadece normalizasyon (augmentation yok)
    validation_datagen = ImageDataGenerator(
        validation_split=validation_split
    )
    
    # Veri generatorları oluştur
    train_generator = train_datagen.flow(
        x_train, y_train,
        batch_size=32,
        subset='training',
        shuffle=True,
        seed=42
    )
    
    validation_generator = validation_datagen.flow(
        x_train, y_train,
        batch_size=32,
        subset='validation',
        shuffle=False,
        seed=42
    )
    
def get_generator_info(generator):
    """
    Generator hakkında bilgi verir
    
    Args:
        generator: Keras ImageDataGenerator
        
    Returns:
        dict: Generator bilgileri
    """
    info = {}
    
    try:
        # Temel özellikler
        if hasattr(generator, 'samples'):
            info['samples'] = generator.samples
        elif hasattr(generator, 'n'):
            info['samples'] = generator.n
        else:
            info['samples'] = len(generator) if hasattr(generator, '__len__') else 'Unknown'
            
        if hasattr(generator, 'batch_size'):
            info['batch_size'] = generator.batch_size
        else:
            info['batch_size'] = 'Unknown'
            
        if hasattr(generator, 'num_classes'):
            info['num_classes'] = generator.num_classes
        elif hasattr(generator, 'classes'):
            info['num_classes'] = len(np.unique(generator.classes))
        else:
            info['num_classes'] = 'Unknown'
            
        # Sınıf dağılımı
        if hasattr(generator, 'classes'):
            unique, counts = np.unique(generator.classes, return_counts=True)
            info['class_distribution'] = dict(zip(unique, counts))
        else:
            info['class_distribution'] = 'Unknown'
            
        # Steps per epoch
        if info['samples'] != 'Unknown' and info['batch_size'] != 'Unknown':
            info['steps_per_epoch'] = info['samples'] // info['batch_size']
        else:
            info['steps_per_epoch'] = 'Unknown'
            
    except Exception as e:
        logger.warning(f"Generator bilgileri alınırken hata: {e}")
        info = {
            'samples': 'Error',
            'batch_size': 'Error', 
            'num_classes': 'Error',
            'class_distribution': 'Error',
            'steps_per_epoch': 'Error'
        }
    
    return info

def visualize_augmentations(x_train, y_train, num_examples=5, save_plots=True):
    """
    Data augmentation örneklerini görselleştirir
    
    Args:
        x_train: Eğitim görüntüleri
        y_train: Eğitim etiketleri  
        num_examples: Görselleştirilecek örnek sayısı
        save_plots: Grafikleri kaydet (bool)
    """
    from src.data.data_loader import CLASS_NAMES
    
    logger.info("Data augmentation örnekleri görselleştiriliyor...")
    
    # Augmentation parametreleri
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Random örnekler seç
    indices = np.random.choice(len(x_train), num_examples, replace=False)
    
    plt.figure(figsize=(20, 4*num_examples))
    
    for i, idx in enumerate(indices):
        # Orijinal görüntü
        plt.subplot(num_examples, 6, i*6 + 1)
        plt.imshow(x_train[idx].squeeze(), cmap='gray')
        plt.title(f'Orijinal\n{CLASS_NAMES[y_train[idx]]}', fontsize=10)
        plt.axis('off')
        
        # Augmentation örnekleri
        img = x_train[idx:idx+1]  # Batch boyutu için
        it = datagen.flow(img, batch_size=1)
        
        for j in range(5):  # 5 farklı augmentation
            augmented_img = next(it)[0]
            plt.subplot(num_examples, 6, i*6 + j + 2)
            plt.imshow(augmented_img.squeeze(), cmap='gray')
            plt.title(f'Aug. {j+1}', fontsize=10)
            plt.axis('off')
    
    plt.suptitle('Data Augmentation Örnekleri', fontsize=16)
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('results/figures/augmentation_examples.png', dpi=300, bbox_inches='tight')
    plt.show()

def apply_noise_reduction(x_data, method='gaussian_blur'):
    """
    Görüntülere gürültü azaltma uygular
    
    Args:
        x_data: Görüntü verisi
        method: Gürültü azaltma yöntemi ('gaussian_blur', 'median_filter')
        
    Returns:
        numpy.ndarray: Filtrelenmiş görüntüler
    """
    logger.info(f"Gürültü azaltma uygulanıyor: {method}")
    
    if method == 'gaussian_blur':
        from scipy.ndimage import gaussian_filter
        filtered_data = np.zeros_like(x_data)
        for i in range(len(x_data)):
            filtered_data[i] = gaussian_filter(x_data[i], sigma=0.5)
    
    elif method == 'median_filter':
        from scipy.ndimage import median_filter
        filtered_data = np.zeros_like(x_data)
        for i in range(len(x_data)):
            filtered_data[i] = median_filter(x_data[i], size=3)
    
    else:
        logger.warning(f"Bilinmeyen filtreleme yöntemi: {method}")
        return x_data
    
    logger.info("Gürültü azaltma tamamlandı")
    return filtered_data

def create_balanced_dataset(x_data, y_data, target_samples_per_class=None):
    """
    Dengeli veri seti oluşturur (oversampling/undersampling)
    
    Args:
        x_data: Görüntü verisi
        y_data: Etiket verisi
        target_samples_per_class: Hedef örnek sayısı (None = minimum sınıf sayısı)
        
    Returns:
        tuple: Dengeli veri (x_balanced, y_balanced)
    """
    logger.info("Dengeli veri seti oluşturuluyor...")
    
    # Sınıf başına örnek sayılarını hesapla
    unique_classes, counts = np.unique(y_data.argmax(axis=1), return_counts=True)
    
    if target_samples_per_class is None:
        target_samples_per_class = counts.min()  # En az örnekli sınıfa göre ayarla
    
    logger.info(f"Hedef sınıf başına örnek sayısı: {target_samples_per_class}")
    
    balanced_x = []
    balanced_y = []
    
    for class_idx in unique_classes:
        # Bu sınıfa ait örnekleri bul
        class_mask = y_data.argmax(axis=1) == class_idx
        class_indices = np.where(class_mask)[0]
        
        current_count = len(class_indices)
        
        if current_count >= target_samples_per_class:
            # Undersampling
            selected_indices = np.random.choice(
                class_indices, target_samples_per_class, replace=False
            )
        else:
            # Oversampling
            selected_indices = np.random.choice(
                class_indices, target_samples_per_class, replace=True
            )
        
        balanced_x.append(x_data[selected_indices])
        balanced_y.append(y_data[selected_indices])
        
        logger.info(f"Sınıf {class_idx}: {current_count} -> {target_samples_per_class}")
    
    # Dizileri birleştir ve karıştır
    x_balanced = np.concatenate(balanced_x, axis=0)
    y_balanced = np.concatenate(balanced_y, axis=0)
    
    # Karıştır
    shuffle_indices = np.random.permutation(len(x_balanced))
    x_balanced = x_balanced[shuffle_indices]
    y_balanced = y_balanced[shuffle_indices]
    
    logger.info(f"Dengeli veri seti oluşturuldu. Boyut: {x_balanced.shape}")
    
    return x_balanced, y_balanced

def apply_contrast_enhancement(x_data, method='clahe'):
    """
    Görüntülere kontrast artırma uygular
    
    Args:
        x_data: Görüntü verisi
        method: Kontrast artırma yöntemi ('clahe', 'histogram_eq', 'adaptive')
        
    Returns:
        numpy.ndarray: Kontrast artırılmış görüntüler
    """
    logger.info(f"Kontrast artırma uygulanıyor: {method}")
    
    try:
        import cv2
        
        enhanced_data = np.zeros_like(x_data)
        
        for i in range(len(x_data)):
            img = x_data[i].squeeze().astype(np.uint8)
            
            if method == 'clahe':
                # Contrast Limited Adaptive Histogram Equalization
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                enhanced = clahe.apply(img)
            
            elif method == 'histogram_eq':
                # Klasik histogram eşitleme
                enhanced = cv2.equalizeHist(img)
            
            elif method == 'adaptive':
                # Adaptive histogram equalization
                enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(img)
            
            else:
                logger.warning(f"Bilinmeyen kontrast yöntemi: {method}")
                enhanced = img
            
            enhanced_data[i] = enhanced.reshape(x_data[i].shape)
        
        # Normalize et
        enhanced_data = enhanced_data.astype('float32') / 255.0
        
    except ImportError:
        logger.warning("OpenCV bulunamadı. Kontrast artırma atlanıyor.")
        return x_data / 255.0 if x_data.max() > 1 else x_data
    
    logger.info("Kontrast artırma tamamlandı")
    return enhanced_data

def create_test_time_augmentation(x_test, n_augmentations=5):
    """
    Test Time Augmentation (TTA) için augmented test seti oluşturur
    
    Args:
        x_test: Test görüntüleri
        n_augmentations: Augmentation sayısı
        
    Returns:
        numpy.ndarray: Augmented test görüntüleri
    """
    logger.info(f"Test Time Augmentation oluşturuluyor. Aug. sayısı: {n_augmentations}")
    
    # Hafif augmentation parametreleri (test için)
    datagen = ImageDataGenerator(
        rotation_range=5,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05,
        horizontal_flip=False,  # Test için flip yapma
        fill_mode='nearest'
    )
    
    augmented_tests = []
    
    for i in range(len(x_test)):
        img = x_test[i:i+1]  # Batch boyutu için
        
        # Orijinal görüntüyü de ekle
        augmented_tests.append(img[0])
        
        # Augmentation uygula
        it = datagen.flow(img, batch_size=1)
        for _ in range(n_augmentations - 1):
            aug_img = next(it)[0]
            augmented_tests.append(aug_img)
    
    augmented_array = np.array(augmented_tests)
    logger.info(f"TTA tamamlandı. Yeni test boyutu: {augmented_array.shape}")
    
    return augmented_array

def preprocess_pipeline(x_train, y_train, x_test, y_test, config=None):
    """
    Tam ön işleme pipeline'ı
    
    Args:
        x_train, y_train: Eğitim verisi
        x_test, y_test: Test verisi
        config: Ön işleme konfigürasyonu (dict)
        
    Returns:
        dict: İşlenmiş veri ve generatorlar
    """
    if config is None:
        config = {
            'normalize_method': 'minmax',
            'apply_noise_reduction': False,
            'apply_contrast_enhancement': False,
            'create_balanced_data': False,
            'validation_split': 0.2,
            'augmentation_params': {
                'rotation_range': 10,
                'width_shift_range': 0.1,
                'height_shift_range': 0.1,
                'zoom_range': 0.1,
                'horizontal_flip': True
            }
        }
    
    logger.info("Tam ön işleme pipeline'ı başlatılıyor...")
    logger.info(f"Konfigürasyon: {config}")
    
    # 1. Temel ön işleme
    x_train_proc, x_test_proc, y_train_proc, y_test_proc = preprocess_data(
        x_train, y_train, x_test, y_test, 
        normalize_method=config['normalize_method']
    )
    
    # 2. Gürültü azaltma (opsiyonel)
    if config.get('apply_noise_reduction', False):
        x_train_proc = apply_noise_reduction(x_train_proc, method='gaussian_blur')
        x_test_proc = apply_noise_reduction(x_test_proc, method='gaussian_blur')
    
    # 3. Kontrast artırma (opsiyonel)
    if config.get('apply_contrast_enhancement', False):
        x_train_proc = apply_contrast_enhancement(x_train_proc, method='clahe')
        x_test_proc = apply_contrast_enhancement(x_test_proc, method='clahe')
    
    # 4. Dengeli veri seti (opsiyonel)
    if config.get('create_balanced_data', False):
        x_train_proc, y_train_proc = create_balanced_dataset(x_train_proc, y_train_proc)
    
    # 5. Data augmentation
    train_gen, val_gen = create_data_augmentation(
        x_train_proc, y_train_proc,
        validation_split=config['validation_split'],
        augmentation_params=config['augmentation_params']
    )
    
    # 6. Test Time Augmentation (opsiyonel)
    x_test_tta = None
    if config.get('apply_tta', False):
        x_test_tta = create_test_time_augmentation(x_test_proc, n_augmentations=5)
    
    results = {
        'x_train': x_train_proc,
        'x_test': x_test_proc, 
        'y_train': y_train_proc,
        'y_test': y_test_proc,
        'train_generator': train_gen,
        'validation_generator': val_gen,
        'x_test_tta': x_test_tta,
        'config_used': config
    }
    
    logger.info("Ön işleme pipeline'ı tamamlandı!")
    
    return results

def analyze_preprocessing_effects(original_data, processed_data, save_plots=True):
    """
    Ön işleme etkilerini analiz eder ve görselleştirir
    
    Args:
        original_data: Orijinal veri
        processed_data: İşlenmiş veri
        save_plots: Grafikleri kaydet (bool)
    """
    logger.info("Ön işleme etkileri analiz ediliyor...")
    
    # Random örnekler seç
    indices = np.random.choice(len(original_data), 6, replace=False)
    
    plt.figure(figsize=(15, 10))
    
    for i, idx in enumerate(indices):
        # Orijinal görüntü
        plt.subplot(3, 4, i*2 + 1)
        plt.imshow(original_data[idx].squeeze(), cmap='gray')
        plt.title(f'Orijinal {i+1}')
        plt.axis('off')
        
        # İşlenmiş görüntü
        plt.subplot(3, 4, i*2 + 2)
        img_processed = processed_data[idx].squeeze()
        # Görselleştirme için normalize et
        if img_processed.min() < 0:  # Z-score normalized ise
            img_show = (img_processed - img_processed.min()) / (img_processed.max() - img_processed.min())
        else:
            img_show = img_processed
        plt.imshow(img_show, cmap='gray')
        plt.title(f'İşlenmiş {i+1}')
        plt.axis('off')
    
    plt.suptitle('Ön İşleme Karşılaştırması', fontsize=16)
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('results/figures/preprocessing_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # İstatistiksel karşılaştırma
    print("\n" + "="*50)
    print("ÖN İŞLEME ETKİ ANALİZİ")
    print("="*50)
    
    print(f"Orijinal veri:")
    print(f"  Min: {original_data.min():.4f}, Max: {original_data.max():.4f}")
    print(f"  Mean: {original_data.mean():.4f}, Std: {original_data.std():.4f}")
    
    print(f"\nİşlenmiş veri:")
    print(f"  Min: {processed_data.min():.4f}, Max: {processed_data.max():.4f}")
    print(f"  Mean: {processed_data.mean():.4f}, Std: {processed_data.std():.4f}")
    
    # Dinamik aralık analizi
    orig_range = original_data.max() - original_data.min()
    proc_range = processed_data.max() - processed_data.min()
    
    print(f"\nDinamik aralık:")
    print(f"  Orijinal: {orig_range:.4f}")
    print(f"  İşlenmiş: {proc_range:.4f}")
    print(f"  Değişim: %{((proc_range/orig_range - 1) * 100):+.2f}")

def validate_preprocessing(x_data, y_data):
    """
    Ön işleme sonuçlarını doğrular
    
    Args:
        x_data: İşlenmiş görüntü verisi
        y_data: İşlenmiş etiket verisi
        
    Returns:
        dict: Doğrulama sonuçları
    """
    logger.info("Ön işleme doğrulaması yapılıyor...")
    
    validation_results = {
        'data_shape_valid': True,
        'data_type_valid': True,
        'data_range_valid': True,
        'labels_shape_valid': True,
        'labels_categorical_valid': True,
        'no_nan_values': True,
        'issues': []
    }
    
    # Veri şekli kontrolü
    if len(x_data.shape) != 4:
        validation_results['data_shape_valid'] = False
        validation_results['issues'].append(f"Veri şekli yanlış: {x_data.shape}, beklenen: (n, 28, 28, 1)")
    
    # Veri tipi kontrolü
    if x_data.dtype != np.float32:
        validation_results['data_type_valid'] = False
        validation_results['issues'].append(f"Veri tipi yanlış: {x_data.dtype}, beklenen: float32")
    
    # Veri aralığı kontrolü (normalized data için)
    if x_data.min() < -2 or x_data.max() > 2:
        validation_results['data_range_valid'] = False
        validation_results['issues'].append(f"Veri aralığı şüpheli: [{x_data.min():.4f}, {x_data.max():.4f}]")
    
    # Etiket şekli kontrolü
    if len(y_data.shape) != 2 or y_data.shape[1] != 10:
        validation_results['labels_shape_valid'] = False
        validation_results['issues'].append(f"Etiket şekli yanlış: {y_data.shape}, beklenen: (n, 10)")
    
    # One-hot encoding kontrolü
    if not np.allclose(y_data.sum(axis=1), 1.0):
        validation_results['labels_categorical_valid'] = False
        validation_results['issues'].append("One-hot encoding hatalı")
    
    # NaN değer kontrolü
    if np.isnan(x_data).any() or np.isnan(y_data).any():
        validation_results['no_nan_values'] = False
        validation_results['issues'].append("NaN değerler tespit edildi")
    
    # Genel başarı durumu
    validation_results['all_valid'] = all([
        validation_results['data_shape_valid'],
        validation_results['data_type_valid'], 
        validation_results['data_range_valid'],
        validation_results['labels_shape_valid'],
        validation_results['labels_categorical_valid'],
        validation_results['no_nan_values']
    ])
    
    if validation_results['all_valid']:
        logger.info("✅ Ön işleme doğrulaması başarılı!")
    else:
        logger.warning("⚠️ Ön işleme doğrulamasında sorunlar tespit edildi:")
        for issue in validation_results['issues']:
            logger.warning(f"  - {issue}")
    
    return validation_results

if __name__ == "__main__":
    # Test kodu
    print("Veri ön işleme modülü test ediliyor...")
    
    # Test verisi oluştur
    x_dummy = np.random.randint(0, 255, (100, 28, 28), dtype=np.uint8)
    y_dummy = np.random.randint(0, 10, 100)
    
    # Ön işleme uygula
    x_processed, _, y_processed, _ = preprocess_data(
        x_dummy, y_dummy, x_dummy[:20], y_dummy[:20]
    )
    
    # Doğrulama
    validation = validate_preprocessing(x_processed, y_processed)
    
    # Augmentation test
    train_gen, val_gen = create_data_augmentation(
        x_processed, y_processed, validation_split=0.2
    )
    
    print(f"Train generator batch sayısı: {len(train_gen)}")
    print(f"Validation generator batch sayısı: {len(val_gen)}")
    
    # Augmentation görselleştirme
    visualize_augmentations(x_processed, y_processed.argmax(axis=1), 
                           num_examples=3, save_plots=False)
    
    print("Test tamamlandı!")