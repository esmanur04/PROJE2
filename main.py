# -*- coding: utf-8 -*-
"""
Fashion-MNIST Derin Öğrenme Projesi
Ana çalıştırma dosyası

Bu dosya projenin tüm aşamalarını sırasıyla çalıştırır:
1. Veri yükleme ve ön işleme
2. Model eğitimi
3. Model değerlendirmesi
4. Görselleştirme ve analiz
"""

import os
import sys
import warnings
import logging
from datetime import datetime

# Warnings'ları filtrele
warnings.filterwarnings('ignore')

# Logging konfigürasyonu
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fashion_mnist_project.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Proje kök dizinini sys.path'e ekle
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import custom modules
try:
    from src.data.data_loader import load_fashion_mnist
    from src.data.preprocessing import preprocess_data, create_data_augmentation
    from src.models.cnn_model import create_cnn_model, train_model
    from src.models.hyperparameter_tuning import hyperparameter_optimization
    from src.visualization.plots import plot_training_history, plot_confusion_matrix, plot_classification_report
    from src.visualization.gradcam import generate_gradcam_visualizations
    from src.utils.helpers import create_directories, save_results
except ImportError as e:
    logger.error(f"Import hatası: {e}")
    logger.error("Lütfen gerekli modüllerin doğru konumda olduğundan emin olun.")
    sys.exit(1)

def main():
    """Ana çalıştırma fonksiyonu"""
    
    logger.info("=" * 60)
    logger.info("Fashion-MNIST Derin Öğrenme Projesi Başlatılıyor...")
    logger.info("=" * 60)
    
    # Proje dizinlerini oluştur
    create_directories()
    
    try:
        # 1. VERİ YÜKLEME VE ÖN İŞLEME
        logger.info("1. Veri yükleme ve ön işleme aşaması...")
        
        # Fashion-MNIST veri setini yükle
        (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
        logger.info(f"Veri seti yüklendi: Train shape: {x_train.shape}, Test shape: {x_test.shape}")
        
        # Veri ön işleme
        x_train_processed, x_test_processed, y_train_processed, y_test_processed = preprocess_data(
            x_train, y_train, x_test, y_test
        )
        
        # Data augmentation pipeline oluştur - GÜVENLİ YÖNTEM
        logger.info("Data augmentation pipeline oluşturuluyor...")
        try:
            augmentation_result = create_data_augmentation(
                x_train_processed, y_train_processed, validation_split=0.2
            )
            
            if augmentation_result is not None and len(augmentation_result) == 2:
                train_generator, val_generator = augmentation_result
                logger.info("Data augmentation başarılı!")
            else:
                logger.warning("Data augmentation başarısız, basit generator oluşturuluyor...")
                # Fallback: Basit generator'lar oluştur
                from tensorflow.keras.preprocessing.image import ImageDataGenerator
                
                train_datagen = ImageDataGenerator(validation_split=0.2)
                train_generator = train_datagen.flow(
                    x_train_processed, y_train_processed,
                    batch_size=32, subset='training'
                )
                val_generator = train_datagen.flow(
                    x_train_processed, y_train_processed,
                    batch_size=32, subset='validation'
                )
        except Exception as e:
            logger.error(f"Data augmentation hatası: {e}")
            logger.info("Basit generator'lar oluşturuluyor...")
            
            from tensorflow.keras.preprocessing.image import ImageDataGenerator
            train_datagen = ImageDataGenerator(validation_split=0.2)
            train_generator = train_datagen.flow(
                x_train_processed, y_train_processed,
                batch_size=32, subset='training'
            )
            val_generator = train_datagen.flow(
                x_train_processed, y_train_processed,
                batch_size=32, subset='validation'
            )
        
        logger.info("Veri ön işleme tamamlandı!")
        
        # 2. MODEL OLUŞTURMA VE EĞİTİM
        logger.info("2. Model oluşturma ve eğitim aşaması...")
        
        # CNN modelini oluştur
        model = create_cnn_model(input_shape=(28, 28, 1), num_classes=10)
        logger.info("CNN modeli oluşturuldu!")
        
        # Modeli eğit
        history = train_model(
            model=model,
            train_generator=train_generator,
            val_generator=val_generator,
            epochs=50,
            save_path="models/fashion_mnist_model.h5"
        )
        
        logger.info("Model eğitimi tamamlandı!")
        
        # 3. MODEL DEĞERLENDİRMESİ
        logger.info("3. Model değerlendirme aşaması...")
        
        # Test seti üzerinde değerlendirme
        test_loss, test_accuracy = model.evaluate(x_test_processed, y_test_processed, verbose=0)
        logger.info(f"Test Accuracy: {test_accuracy:.4f}, Test Loss: {test_loss:.4f}")
        
        # Tahminler
        y_pred = model.predict(x_test_processed)
        y_pred_classes = y_pred.argmax(axis=1)
        y_true_classes = y_test_processed.argmax(axis=1)
        
        # 4. GÖRSELLEŞTİRME VE ANALİZ
        logger.info("4. Görselleştirme ve analiz aşaması...")
        
        # Eğitim geçmişi grafikleri
        plot_training_history(history)
        
        # Confusion matrix
        plot_confusion_matrix(y_true_classes, y_pred_classes)
        
        # Classification report
        plot_classification_report(y_true_classes, y_pred_classes)
        
        # Grad-CAM görselleştirmeleri
        generate_gradcam_visualizations(
            model=model,
            images=x_test_processed[:20],
            true_labels=y_true_classes[:20],
            pred_labels=y_pred_classes[:20]
        )
        
        logger.info("Görselleştirmeler tamamlandı!")
        
        # 5. HİPERPARAMETRE OPTİMİZASYONU (Opsiyonel)
        try:
            optimize_hyperparams = input("Hiperparametre optimizasyonu yapmak ister misiniz? (y/n): ").lower() == 'y'
        except:
            optimize_hyperparams = False
        
        if optimize_hyperparams:
            logger.info("5. Hiperparametre optimizasyonu aşaması...")
            
            best_model, best_params = hyperparameter_optimization(
                x_train_processed, y_train_processed,
                x_test_processed, y_test_processed,
                max_trials=20
            )
            
            logger.info(f"En iyi parametreler: {best_params}")
            logger.info("Hiperparametre optimizasyonu tamamlandı!")
            
            # En iyi modeli kaydet
            best_model.save("models/best_fashion_mnist_model.h5")
        
        # 6. SONUÇLARI KAYDET
        logger.info("6. Sonuçları kaydetme...")
        
        results = {
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'model_params': model.count_params(),
            'training_epochs': len(history.history['loss']),
            'timestamp': datetime.now().isoformat()
        }
        
        save_results(results, 'results/model_results.json')
        
        logger.info("=" * 60)
        logger.info("Fashion-MNIST Projesi Başarıyla Tamamlandı!")
        logger.info(f"Final Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"Model parametreleri: {model.count_params():,}")
        logger.info("Tüm sonuçlar 'results/' klasöründe kaydedildi.")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Proje çalıştırılırken hata oluştu: {e}")
        logger.error("Detaylı hata bilgisi için log dosyasını kontrol edin.")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        sys.exit(1)

def quick_test():
    """Hızlı test fonksiyonu - sadece basit model eğitimi"""
    logger.info("Hızlı test modu başlatılıyor...")
    
    create_directories()
    
    # Veri yükle
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    x_train_processed, x_test_processed, y_train_processed, y_test_processed = preprocess_data(
        x_train, y_train, x_test, y_test
    )
    
    # Basit model oluştur
    model = create_cnn_model(input_shape=(28, 28, 1), num_classes=10)
    
    # Kısa eğitim
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history = model.fit(
        x_train_processed[:1000], y_train_processed[:1000],
        validation_split=0.2,
        epochs=5,
        batch_size=32,
        verbose=1
    )
    
    # Test
    test_loss, test_accuracy = model.evaluate(x_test_processed[:200], y_test_processed[:200])
    logger.info(f"Hızlı test sonucu - Accuracy: {test_accuracy:.4f}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Fashion-MNIST Derin Öğrenme Projesi')
    parser.add_argument('--mode', type=str, default='full', choices=['full', 'quick'],
                        help='Çalıştırma modu: full (tam proje) veya quick (hızlı test)')
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        main()
    else:
        quick_test()