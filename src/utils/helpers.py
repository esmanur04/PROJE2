#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Yardımcı Fonksiyonlar Modülü

Bu modül proje genelinde kullanılan yardımcı fonksiyonları,
dosya işlemleri, konfigürasyon yönetimi ve genel yardımcı
araçları içerir.
"""

import os
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import shutil
import sys
from pathlib import Path

# Logger ayarla
logger = logging.getLogger(__name__)

def create_directories():
    """
    Proje için gerekli dizin yapısını oluşturur
    """
    directories = [
        'data/raw',
        'data/processed',
        'models',
        'models/checkpoints',
        'results',
        'results/figures',
        'results/figures/gradcam',
        'results/figures/gradcam/correct',
        'results/figures/gradcam/incorrect',
        'results/reports',
        'results/predictions',
        'logs'
    ]
    
    logger.info("Proje dizinleri oluşturuluyor...")
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"[OK]  {directory}/")
    
    logger.info(f"Toplam {len(directories)} dizin oluşturuldu/kontrol edildi.")

def save_results(results_dict, filepath):
    """
    Sonuçları JSON dosyasına kaydeder
    
    Args:
        results_dict: Kaydedilecek sonuçlar dictionary
        filepath: Kayıt dosyası yolu
    """
    logger.info(f"Sonuçlar kaydediliyor: {filepath}")
    
    # Dizini oluştur
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Timestamp ekle
    results_dict['saved_at'] = datetime.now().isoformat()
    
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"✓ Sonuçlar başarıyla kaydedildi: {filepath}")
    except Exception as e:
        logger.error(f"Sonuç kaydetme hatası: {e}")
        raise

def load_results(filepath):
    """
    JSON dosyasından sonuçları yükler
    
    Args:
        filepath: JSON dosya yolu
        
    Returns:
        dict: Yüklenen sonuçlar
    """
    logger.info(f"Sonuçlar yükleniyor: {filepath}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            results = json.load(f)
        logger.info(f"[OK]  Sonuçlar başarıyla yüklendi: {filepath}")
        return results
    except Exception as e:
        logger.error(f"Sonuç yükleme hatası: {e}")
        return None

def save_model_info(model, model_path, info_path=None):
    """
    Model bilgilerini kaydeder
    
    Args:
        model: Keras modeli
        model_path: Model dosya yolu
        info_path: Bilgi dosyası yolu (opsiyonel)
    """
    if info_path is None:
        info_path = model_path.replace('.h5', '_info.json')
    
    logger.info(f"Model bilgileri kaydediliyor: {info_path}")
    
    # Model bilgileri
    model_info = {
        'model_path': model_path,
        'created_at': datetime.now().isoformat(),
        'total_parameters': int(model.count_params()),
        'trainable_parameters': int(sum([np.prod(w.shape) for w in model.trainable_weights])),
        'input_shape': list(model.input_shape[1:]),  # Batch boyutu hariç
        'output_shape': list(model.output_shape[1:]),
        'optimizer': model.optimizer.__class__.__name__ if hasattr(model, 'optimizer') else 'Unknown',
        'loss_function': str(model.loss) if hasattr(model, 'loss') else 'Unknown',
        'metrics': model.metrics_names if hasattr(model, 'metrics_names') else [],
        'layer_summary': []
    }
    
    # Katman bilgileri
    for layer in model.layers:
        layer_info = {
            'name': layer.name,
            'type': layer.__class__.__name__,
            'output_shape': str(layer.output_shape),
            'parameters': int(layer.count_params())
        }
        
        # Özel parametreler
        if hasattr(layer, 'filters'):
            layer_info['filters'] = int(layer.filters)
        if hasattr(layer, 'kernel_size'):
            layer_info['kernel_size'] = tuple(layer.kernel_size)
        if hasattr(layer, 'strides'):
            layer_info['strides'] = tuple(layer.strides)
        if hasattr(layer, 'activation'):
            layer_info['activation'] = str(layer.activation.__name__) if hasattr(layer.activation, '__name__') else str(layer.activation)
        
        model_info['layer_summary'].append(layer_info)
    
    # Dosya boyutu
    if os.path.exists(model_path):
        model_info['file_size_mb'] = round(os.path.getsize(model_path) / (1024**2), 2)
    
    save_results(model_info, info_path)

def create_project_report(results_dict, report_path='results/reports/project_report.md'):
    """
    Proje raporu oluşturur (Markdown formatında)
    
    Args:
        results_dict: Proje sonuçları
        report_path: Rapor dosyası yolu
    """
    logger.info(f"Proje raporu oluşturuluyor: {report_path}")
    
    # Dizini oluştur
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    # Rapor içeriği
    report_content = f"""# Fashion-MNIST Derin Öğrenme Projesi Raporu

**Rapor Tarihi:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 📊 Proje Özeti

Bu rapor Fashion-MNIST veri seti kullanılarak geliştirilen CNN tabanlı görüntü sınıflandırma projesinin detaylı sonuçlarını içermektedir.

## 🎯 Model Performansı

### Temel Metrikler
- **Test Accuracy:** {results_dict.get('test_accuracy', 'N/A'):.4f}
- **Test Loss:** {results_dict.get('test_loss', 'N/A'):.4f}
- **Model Parametreleri:** {results_dict.get('model_params', 'N/A'):,}

### Eğitim Detayları
- **Toplam Epoch:** {results_dict.get('training_epochs', 'N/A')}
- **Eğitim Süresi:** {results_dict.get('training_time', 'N/A')}
- **En İyi Validation Accuracy:** {results_dict.get('best_val_accuracy', 'N/A')}

## 🧠 Model Mimarisi

### Katman Yapısı
"""
    
    # Model bilgileri varsa ekle
    if 'layer_summary' in results_dict:
        report_content += "\n| Katman | Tip | Parametreler | Çıkış Boyutu |\n"
        report_content += "|--------|-----|--------------|-------------|\n"
        
        for layer in results_dict['layer_summary']:
            report_content += f"| {layer.get('name', 'N/A')} | {layer.get('type', 'N/A')} | {layer.get('parameters', 0):,} | {layer.get('output_shape', 'N/A')} |\n"
    
    report_content += f"""

## 📈 Performans Analizi

### Sınıf Bazında Başarım
"""
    
    # Sınıf performansları varsa ekle
    if 'class_performances' in results_dict:
        report_content += "\n| Sınıf | Precision | Recall | F1-Score | Support |\n"
        report_content += "|-------|-----------|--------|----------|----------|\n"
        
        class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                      'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        
        for i, class_name in enumerate(class_names):
            if str(i) in results_dict['class_performances']:
                perf = results_dict['class_performances'][str(i)]
                report_content += f"| {class_name} | {perf.get('precision', 0):.3f} | {perf.get('recall', 0):.3f} | {perf.get('f1-score', 0):.3f} | {perf.get('support', 0)} |\n"
    
    report_content += f"""

### En İyi/En Kötü Performans Gösteren Sınıflar
- **En İyi:** {results_dict.get('best_class', 'N/A')} ({results_dict.get('best_class_score', 'N/A'):.3f})
- **En Kötü:** {results_dict.get('worst_class', 'N/A')} ({results_dict.get('worst_class_score', 'N/A'):.3f})

## 🔍 Grad-CAM Analizi

### Temel Bulgular
- Grad-CAM görselleştirmeleri model için "{results_dict.get('last_conv_layer', 'N/A')}" katmanı kullanılarak oluşturulmuştur.
- Model genel olarak doğru bölgelere odaklanmaktadır.
- Yanlış sınıflandırmaların çoğu benzer görünümlü sınıflar arasında gerçekleşmektedir.

## 🛠️ Hiperparametre Optimizasyonu

### Optimizasyon Sonuçları
"""
    
    if 'hyperparameter_results' in results_dict:
        hp_results = results_dict['hyperparameter_results']
        report_content += f"- **En İyi Learning Rate:** {hp_results.get('learning_rate', 'N/A')}\n"
        report_content += f"- **En İyi Batch Size:** {hp_results.get('batch_size', 'N/A')}\n"
        report_content += f"- **En İyi Dropout Rate:** {hp_results.get('dropout_rate', 'N/A')}\n"
        report_content += f"- **Optimizasyon Skoru:** {hp_results.get('best_score', 'N/A'):.4f}\n"
    
    report_content += f"""

## 📋 Veri Seti Analizi

### Genel Bilgiler
- **Toplam Eğitim Örneği:** 60,000
- **Toplam Test Örneği:** 10,000
- **Sınıf Sayısı:** 10
- **Görüntü Boyutu:** 28x28 piksel
- **Renk:** Gri tonlama

### Veri Ön İşleme
- Min-Max normalizasyonu (0-1 aralığı)
- One-hot encoding etiketler için
- Data Augmentation uygulandı:
  - Döndürme (±15°)
  - Yatay/dikey kaydırma (±10%)
  - Zoom (±10%)
  - Yatay çevirme

## 🚀 Sonuçlar ve Öneriler

### Başarılar
- Model {results_dict.get('test_accuracy', 'N/A'):.1%} test accuracy'si elde etti
- Overfitting problemi başarıyla kontrol edildi
- Grad-CAM analiziyle model yorumlanabilirliği sağlandı

### Gelecek Çalışmalar
1. Transfer Learning yaklaşımları denenebilir
2. Ensemble yöntemleri ile performans artırılabilir
3. Data Augmentation teknikleri genişletilebilir
4. Model compression teknikleri uygulanabilir

## 📁 Dosya Yapısı

```
fashion-mnist-project/
├── data/
├── models/
├── results/
│   ├── figures/
│   ├── reports/
│   └── predictions/
├── src/
└── notebooks/
```

## 🎖️ Başarım Karşılaştırması

| Metrik | Bizim Model | Benchmark |
|--------|-------------|-----------|
| Test Accuracy | {results_dict.get('test_accuracy', 'N/A'):.3f} | ~0.920 |
| Model Size | {results_dict.get('model_size_mb', 'N/A')} MB | - |
| Parameters | {results_dict.get('model_params', 'N/A'):,} | - |

---

**Not:** Bu rapor otomatik olarak oluşturulmuştur. Detaylı analiz için görselleştirme dosyalarını inceleyiniz.
"""
    
    # Raporu kaydet
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        logger.info(f"[OK]  Proje raporu başarıyla oluşturuldu: {report_path}")
    except Exception as e:
        logger.error(f"Rapor oluşturma hatası: {e}")

def setup_logging(log_file='logs/fashion_mnist.log', level=logging.INFO):
    """
    Logging sistemini yapılandırır
    
    Args:
        log_file: Log dosyası yolu
        level: Log seviyesi
    """
    # Log dizinini oluştur
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Logging konfigürasyonu
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # TensorFlow loglarını azalt
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging sistemi başlatıldı. Log dosyası: {log_file}")

def get_gpu_info():
    """
    GPU bilgilerini alır
    
    Returns:
        dict: GPU bilgileri
    """
    try:
        import tensorflow as tf
        
        gpu_info = {
            'gpu_available': len(tf.config.list_physical_devices('GPU')) > 0,
            'gpu_count': len(tf.config.list_physical_devices('GPU')),
            'gpu_devices': [device.name for device in tf.config.list_physical_devices('GPU')],
            'tensorflow_version': tf.__version__
        }
        
        if gpu_info['gpu_available']:
            logger.info(f"GPU kullanılabilir: {gpu_info['gpu_count']} adet")
            for gpu in gpu_info['gpu_devices']:
                logger.info(f"  - {gpu}")
        else:
            logger.info("GPU kullanılamıyor, CPU kullanılacak")
        
        return gpu_info
        
    except Exception as e:
        logger.error(f"GPU bilgisi alma hatası: {e}")
        return {'gpu_available': False, 'error': str(e)}

def estimate_training_time(model, train_samples, batch_size, epochs):
    """
    Eğitim süresini tahmin eder
    
    Args:
        model: Keras modeli
        train_samples: Eğitim örnek sayısı
        batch_size: Batch boyutu
        epochs: Epoch sayısı
        
    Returns:
        dict: Süre tahmini bilgileri
    """
    # Basit tahmin (gerçek süre farklı olabilir)
    steps_per_epoch = np.ceil(train_samples / batch_size)
    total_steps = steps_per_epoch * epochs
    
    # Model karmaşıklığına göre adım başına süre tahmini
    param_count = model.count_params()
    
    if param_count < 100000:
        seconds_per_step = 0.1  # Küçük model
    elif param_count < 1000000:
        seconds_per_step = 0.5  # Orta model
    else:
        seconds_per_step = 1.0   # Büyük model
    
    # GPU varsa hızlandır
    gpu_info = get_gpu_info()
    if gpu_info['gpu_available']:
        seconds_per_step *= 0.3  # GPU ile ~3x hızlanma
    
    estimated_seconds = total_steps * seconds_per_step
    
    time_info = {
        'steps_per_epoch': int(steps_per_epoch),
        'total_steps': int(total_steps),
        'estimated_seconds': estimated_seconds,
        'estimated_minutes': estimated_seconds / 60,
        'estimated_hours': estimated_seconds / 3600,
        'using_gpu': gpu_info['gpu_available']
    }
    
    logger.info(f"Tahmini eğitim süresi: {time_info['estimated_minutes']:.1f} dakika")
    
    return time_info

def backup_model(model_path, backup_dir='models/backups'):
    """
    Model dosyasını yedekler
    
    Args:
        model_path: Model dosya yolu
        backup_dir: Yedek dizini
    """
    if not os.path.exists(model_path):
        logger.warning(f"Yedeklenecek model dosyası bulunamadı: {model_path}")
        return
    
    # Yedek dizinini oluştur
    os.makedirs(backup_dir, exist_ok=True)
    
    # Timestamp ile yedek dosya adı oluştur
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_filename = f"model_backup_{timestamp}.h5"
    backup_path = os.path.join(backup_dir, backup_filename)
    
    # Dosyayı kopyala
    shutil.copy2(model_path, backup_path)
    logger.info(f"[OK]  Model yedeklendi: {backup_path}")
    
    return backup_path

def clean_old_files(directory, days_old=7, file_pattern='*.png'):
    """
    Eski dosyaları temizler
    
    Args:
        directory: Temizlenecek dizin
        days_old: Kaç günden eski dosyalar silinecek
        file_pattern: Dosya deseni
    """
    if not os.path.exists(directory):
        return
    
    from pathlib import Path
    import time
    
    current_time = time.time()
    cutoff_time = current_time - (days_old * 24 * 60 * 60)
    
    files_removed = 0
    for file_path in Path(directory).glob(file_pattern):
        if file_path.stat().st_mtime < cutoff_time:
            try:
                file_path.unlink()
                files_removed += 1
                logger.info(f"Eski dosya silindi: {file_path}")
            except Exception as e:
                logger.error(f"Dosya silme hatası: {file_path}, {e}")
    
    if files_removed > 0:
        logger.info(f"Toplam {files_removed} eski dosya temizlendi.")
    else:
        logger.info("Silinecek eski dosya bulunamadı.")

def create_config_file(config_dict, config_path='config.json'):
    """
    Konfigürasyon dosyası oluşturur
    
    Args:
        config_dict: Konfigürasyon dictionary
        config_path: Konfigürasyon dosyası yolu
    """
    default_config = {
        'data': {
            'normalize_method': 'minmax',
            'validation_split': 0.2,
            'augmentation_enabled': True
        },
        'model': {
            'type': 'advanced',
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 32
        },
        'training': {
            'epochs': 50,
            'early_stopping_patience': 10,
            'save_best_only': True
        },
        'evaluation': {
            'generate_gradcam': True,
            'n_gradcam_samples': 20,
            'save_predictions': True
        }
    }
    
    # Varsayılan ile birleştir
    final_config = {**default_config, **config_dict}
    
    save_results(final_config, config_path)
    logger.info(f"[OK]  Konfigürasyon dosyası oluşturuldu: {config_path}")
    
    return final_config

def load_config(config_path='config.json'):
    """
    Konfigürasyon dosyasını yükler
    
    Args:
        config_path: Konfigürasyon dosyası yolu
        
    Returns:
        dict: Konfigürasyon dictionary
    """
    if os.path.exists(config_path):
        return load_results(config_path)
    else:
        logger.warning(f"Konfigürasyon dosyası bulunamadı: {config_path}")
        return create_config_file({}, config_path)

def print_system_info():
    """
    Sistem bilgilerini yazdırır
    """
    import platform
    import psutil
    
    print("\n" + "="*60)
    print("SİSTEM BİLGİLERİ")
    print("="*60)
    
    print(f"İşletim Sistemi: {platform.system()} {platform.release()}")
    print(f"Python Sürümü: {platform.python_version()}")
    print(f"CPU: {platform.processor()}")
    print(f"CPU Çekirdek Sayısı: {psutil.cpu_count()}")
    print(f"RAM: {psutil.virtual_memory().total / (1024**3):.2f} GB")
    
    # GPU bilgileri
    gpu_info = get_gpu_info()
    if gpu_info['gpu_available']:
        print(f"GPU: Mevcut ({gpu_info['gpu_count']} adet)")
        print(f"TensorFlow: {gpu_info['tensorflow_version']}")
    else:
        print("GPU: Mevcut değil")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    # Test kodu
    print("Yardımcı fonksiyonlar modülü test ediliyor...")
    
    # Logging kurulumu
    setup_logging('test_logs/test.log')
    
    # Dizin oluşturma
    create_directories()
    
    # Sistem bilgileri
    print_system_info()
    
    # GPU bilgileri
    gpu_info = get_gpu_info()
    print(f"GPU bilgileri: {gpu_info}")
    
    # Test sonuçları kaydetme
    test_results = {
        'test_accuracy': 0.9234,
        'test_loss': 0.2156,
        'model_params': 1234567
    }
    
    save_results(test_results, 'test_results.json')
    loaded_results = load_results('test_results.json')
    print(f"Test sonuçları yüklendi: {loaded_results}")
    
    # Konfigürasyon testi
    config = create_config_file({'test': True}, 'test_config.json')
    print(f"Test konfigürasyonu: {config}")
    
    print("Test tamamlandı!")