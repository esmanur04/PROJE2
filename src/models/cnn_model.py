#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST CNN Model Modülü

Bu modül farklı CNN mimarilerini tanımlayan ve eğiten
fonksiyonları içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, Flatten, BatchNormalization,
    Input, Activation, Add, concatenate
)
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    LearningRateScheduler, CSVLogger
)
from tensorflow.keras.regularizers import l1, l2, l1_l2
import logging
import os

# Logger ayarla
logger = logging.getLogger(__name__)

def create_basic_cnn(input_shape=(28, 28, 1), num_classes=10):
    """
    Basit CNN modeli oluşturur
    
    Args:
        input_shape: Giriş görüntü boyutu
        num_classes: Sınıf sayısı
        
    Returns:
        keras.Model: Derlenmiş CNN modeli
    """
    logger.info("Basit CNN modeli oluşturuluyor...")
    
    model = Sequential([
        # İlk konvolüsyon bloğu
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        # İkinci konvolüsyon bloğu
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Üçüncü konvolüsyon bloğu
        Conv2D(128, (3, 3), activation='relu'),
        
        # Classifier
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Model oluşturuldu. Parametreler: {model.count_params():,}")
    return model

def create_advanced_cnn(input_shape=(28, 28, 1), num_classes=10):
    """
    Gelişmiş CNN modeli (Batch Normalization, Dropout vb.)
    
    Args:
        input_shape: Giriş görüntü boyutu
        num_classes: Sınıf sayısı
        
    Returns:
        keras.Model: Derlenmiş gelişmiş CNN modeli
    """
    logger.info("Gelişmiş CNN modeli oluşturuluyor...")
    
    model = Sequential([
        # İlk konvolüsyon bloğu
        Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(32, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # İkinci konvolüsyon bloğu
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Üçüncü konvolüsyon bloğu
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Classifier
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Gelişmiş model oluşturuldu. Parametreler: {model.count_params():,}")
    return model

def create_residual_cnn(input_shape=(28, 28, 1), num_classes=10):
    """
    Residual bağlantılı CNN modeli (ResNet benzeri)
    
    Args:
        input_shape: Giriş görüntü boyutu
        num_classes: Sınıf sayısı
        
    Returns:
        keras.Model: Derlenmiş Residual CNN modeli
    """
    logger.info("Residual CNN modeli oluşturuluyor...")
    
    inputs = Input(shape=input_shape)
    
    # İlk konvolüsyon
    x = Conv2D(32, (3, 3), padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    # Residual blok 1
    residual = x
    x = Conv2D(32, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(32, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Add()([x, residual])
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.25)(x)
    
    # Residual blok 2
    residual = Conv2D(64, (1, 1), padding='same')(x)  # Dimension matching
    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Add()([x, residual])
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.25)(x)
    
    # Residual blok 3
    residual = Conv2D(128, (1, 1), padding='same')(x)  # Dimension matching
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Add()([x, residual])
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.25)(x)
    
    # Classifier
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Residual model oluşturuldu. Parametreler: {model.count_params():,}")
    return model

def create_cnn_model(model_type='advanced', input_shape=(28, 28, 1), num_classes=10, **kwargs):
    """
    Belirtilen tipte CNN modeli oluşturur
    
    Args:
        model_type: Model tipi ('basic', 'advanced', 'residual')
        input_shape: Giriş görüntü boyutu
        num_classes: Sınıf sayısı
        **kwargs: Ek parametreler
        
    Returns:
        keras.Model: Derlenmiş CNN modeli
    """
    model_creators = {
        'basic': create_basic_cnn,
        'advanced': create_advanced_cnn,
        'residual': create_residual_cnn
    }
    
    if model_type not in model_creators:
        logger.warning(f"Bilinmeyen model tipi: {model_type}. 'advanced' kullanılıyor.")
        model_type = 'advanced'
    
    model = model_creators[model_type](input_shape, num_classes)
    
    # Model özetini göster
    logger.info("Model mimarisi:")
    model.summary(print_fn=logger.info)
    
    return model

def get_callbacks(model_save_path="models/best_model.h5", monitor='val_accuracy'):
    """
    Eğitim callback'lerini oluşturur
    
    Args:
        model_save_path: Model kaydetme yolu
        monitor: İzlenecek metrik
        
    Returns:
        list: Callback listesi
    """
    logger.info("Eğitim callback'leri oluşturuluyor...")
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    callbacks = [
        # En iyi modeli kaydet
        ModelCheckpoint(
            filepath=model_save_path,
            monitor=monitor,
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            verbose=1
        ),
        
        # Erken durdurma
        EarlyStopping(
            monitor=monitor,
            patience=10,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        
        # Learning rate azaltma
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1,
            mode='max'
        ),
        
        # Eğitim loglarını CSV'ye kaydet
        CSVLogger(
            filename='results/training_log.csv',
            append=True
        )
    ]
    
    logger.info(f"Callback'ler oluşturuldu. Monitor: {monitor}")
    return callbacks

def custom_learning_rate_scheduler(epoch, lr):
    """
    Özel learning rate scheduler
    
    Args:
        epoch: Mevcut epoch
        lr: Mevcut learning rate
        
    Returns:
        float: Yeni learning rate
    """
    if epoch < 10:
        return lr
    elif epoch < 20:
        return lr * 0.1
    else:
        return lr * 0.01

def train_model(model, train_generator, val_generator, epochs=50, 
                save_path="models/fashion_mnist_model.h5", use_class_weights=False):
    """
    Modeli eğitir ve kaydeder. 
    Yeni Keras sürümleri ile uyumludur (NumpyArrayIterator hatası çözülmüş).
    """
    logger.info(f"Model eğitimi başlatılıyor. Epochs: {epochs}")
    
    callbacks = get_callbacks(model_save_path=save_path)
    
    # Class weight hesaplama
    class_weights = None
    if use_class_weights:
        from sklearn.utils.class_weight import compute_class_weight
        y_train_labels = []
        try:
            # Eğer generator indekslenebilir
            for i in range(len(train_generator)):
                _, batch_labels = train_generator[i]
                y_train_labels.extend(batch_labels.argmax(axis=1))
        except TypeError:
            # Eğer generator sadece iterator ise
            for _, batch_labels in train_generator:
                y_train_labels.extend(batch_labels.argmax(axis=1))
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train_labels),
            y=y_train_labels
        )
        class_weights = dict(enumerate(class_weights))
        logger.info(f"Sınıf ağırlıkları hesaplandı: {class_weights}")

    # steps_per_epoch ve validation_steps
    def get_steps(generator):
        try:
            if hasattr(generator, 'samples'):
                return generator.samples // generator.batch_size
            elif hasattr(generator, 'n'):
                return generator.n // generator.batch_size
            else:
                return len(generator)
        except:
            return len(generator) if hasattr(generator, '__len__') else 100

    steps_per_epoch = get_steps(train_generator)
    validation_steps = get_steps(val_generator)
    
    # Modeli eğit
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    logger.info("Model eğitimi tamamlandı!")
    
    # Final modeli kaydet
    final_save_path = save_path.replace('.h5', '_final.h5')
    model.save(final_save_path)
    logger.info(f"Final model kaydedildi: {final_save_path}")
    
    return history

def evaluate_model(model, x_test, y_test, class_names=None):
    """
    Modeli detaylı olarak değerlendirir
    
    Args:
        model: Değerlendirilecek model
        x_test: Test görüntüleri
        y_test: Test etiketleri (one-hot)
        class_names: Sınıf isimleri
        
    Returns:
        dict: Değerlendirme sonuçları
    """
    logger.info("Model değerlendirme başlatılıyor...")
    
    # Temel değerlendirme
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    # Tahminler
    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = y_pred.argmax(axis=1)
    y_true_classes = y_test.argmax(axis=1)
    
    # Detaylı metrikler
    from sklearn.metrics import classification_report, confusion_matrix
    
    # Classification report
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(len(np.unique(y_true_classes)))]
    
    clf_report = classification_report(
        y_true_classes, y_pred_classes,
        target_names=class_names,
        output_dict=True
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    # En iyi ve en kötü performans gösteren sınıflar
    class_accuracies = []
    for i in range(len(class_names)):
        class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        class_accuracies.append((class_names[i], class_acc))
    
    class_accuracies.sort(key=lambda x: x[1], reverse=True)
    best_classes = class_accuracies[:3]
    worst_classes = class_accuracies[-3:]
    
    # Güven skorları analizi
    confidence_scores = y_pred.max(axis=1)
    high_confidence = np.where(confidence_scores > 0.9)[0]
    low_confidence = np.where(confidence_scores < 0.5)[0]
    
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_accuracy,
        'predictions': y_pred,
        'predicted_classes': y_pred_classes,
        'true_classes': y_true_classes,
        'classification_report': clf_report,
        'confusion_matrix': cm,
        'best_performing_classes': best_classes,
        'worst_performing_classes': worst_classes,
        'high_confidence_samples': len(high_confidence),
        'low_confidence_samples': len(low_confidence),
        'average_confidence': confidence_scores.mean(),
        'confidence_std': confidence_scores.std()
    }
    
    # Sonuçları logla
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Ortalama güven skoru: {confidence_scores.mean():.4f}")
    logger.info(f"En iyi performans: {best_classes[0][0]} ({best_classes[0][1]:.4f})")
    logger.info(f"En kötü performans: {worst_classes[0][0]} ({worst_classes[0][1]:.4f})")
    
    return results

def compare_models(models_dict, x_test, y_test, class_names=None):
    """
    Birden fazla modeli karşılaştırır
    
    Args:
        models_dict: Model dictionary {'name': model}
        x_test: Test görüntüleri
        y_test: Test etiketleri
        class_names: Sınıf isimleri
        
    Returns:
        dict: Karşılaştırma sonuçları
    """
    logger.info(f"{len(models_dict)} model karşılaştırılıyor...")
    
    comparison_results = {}
    
    for model_name, model in models_dict.items():
        logger.info(f"{model_name} modeli değerlendiriliyor...")
        
        results = evaluate_model(model, x_test, y_test, class_names)
        comparison_results[model_name] = {
            'test_accuracy': results['test_accuracy'],
            'test_loss': results['test_loss'],
            'average_confidence': results['average_confidence'],
            'model_params': model.count_params(),
            'model_size_mb': get_model_size(model)
        }
    
    # En iyi model belirleme
    best_model_name = max(comparison_results.keys(), 
                         key=lambda x: comparison_results[x]['test_accuracy'])
    
    # Karşılaştırma tablosu
    print("\n" + "="*80)
    print("MODEL KARŞILAŞTIRMA TABLOSU")
    print("="*80)
    print(f"{'Model':<15} {'Accuracy':<10} {'Loss':<8} {'Confidence':<10} {'Params':<12} {'Size (MB)':<10}")
    print("-"*80)
    
    for model_name, results in comparison_results.items():
        mark = "🏆 " if model_name == best_model_name else "   "
        print(f"{mark}{model_name:<12} {results['test_accuracy']:<10.4f} "
              f"{results['test_loss']:<8.4f} {results['average_confidence']:<10.4f} "
              f"{results['model_params']:<12,} {results['model_size_mb']:<10.2f}")
    
    print("="*80)
    logger.info(f"En iyi model: {best_model_name}")
    
    return comparison_results

def get_model_size(model):
    """
    Model boyutunu MB cinsinden hesaplar
    
    Args:
        model: Keras modeli
        
    Returns:
        float: Model boyutu (MB)
    """
    import tempfile
    
    # Geçici dosya oluştur
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.h5')
    temp_path = temp_file.name
    temp_file.close()
    
    # Modeli kaydet ve boyutunu ölç
    model.save(temp_path)
    size_bytes = os.path.getsize(temp_path)
    size_mb = size_bytes / (1024 * 1024)
    
    # Geçici dosyayı sil
    os.unlink(temp_path)
    
    return size_mb

def create_ensemble_model(models_list, input_shape=(28, 28, 1), num_classes=10):
    """
    Ensemble (birleşik) model oluşturur
    
    Args:
        models_list: Model listesi
        input_shape: Giriş boyutu
        num_classes: Sınıf sayısı
        
    Returns:
        keras.Model: Ensemble model
    """
    logger.info(f"Ensemble model oluşturuluyor. {len(models_list)} model birleştiriliyor...")
    
    # Giriş katmanı
    inputs = Input(shape=input_shape)
    
    # Her model için çıktıları al
    model_outputs = []
    for i, model in enumerate(models_list):
        # Modelin katmanlarını yeniden adlandır (çakışmayı önlemek için)
        for layer in model.layers:
            layer._name = f"model_{i}_{layer.name}"
        
        # Son katman öncesindeki çıktıyı al (softmax öncesi)
        model_output = model.layers[-2](model.layers[-3].output)
        model_outputs.append(model_output)
    
    # Çıktıları birleştir (average ensemble)
    if len(model_outputs) > 1:
        averaged = tf.keras.layers.Average()(model_outputs)
    else:
        averaged = model_outputs[0]
    
    # Final softmax
    outputs = Dense(num_classes, activation='softmax', name='ensemble_output')(averaged)
    
    # Ensemble modeli oluştur
    ensemble_model = Model(inputs, outputs)
    
    ensemble_model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Ensemble model oluşturuldu. Parametreler: {ensemble_model.count_params():,}")
    return ensemble_model

def plot_model_architecture(model, save_path='results/figures/model_architecture.png'):
    """
    Model mimarisini görselleştirir
    
    Args:
        model: Keras modeli
        save_path: Kayıt yolu
    """
    try:
        from tensorflow.keras.utils import plot_model
        
        logger.info("Model mimarisi görselleştiriliyor...")
        
        # Dizin oluştur
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plot_model(
            model,
            to_file=save_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir='TB',
            expand_nested=True,
            dpi=300
        )
        
        logger.info(f"Model mimarisi kaydedildi: {save_path}")
        
    except ImportError:
        logger.warning("Graphviz bulunamadı. Model mimarisi görselleştirilemedi.")
    except Exception as e:
        logger.error(f"Model mimarisi görselleştirme hatası: {e}")

def analyze_model_complexity(model):
    """
    Model karmaşıklığını analiz eder
    
    Args:
        model: Keras modeli
        
    Returns:
        dict: Karmaşıklık metrikleri
    """
    logger.info("Model karmaşıklık analizi yapılıyor...")
    
    # Toplam parametreler
    total_params = model.count_params()
    
    # Eğitilebilir parametreler
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    
    # Eğitilemez parametreler (Batch Normalization vb.)
    non_trainable_params = total_params - trainable_params
    
    # Katman türleri
    layer_types = {}
    for layer in model.layers:
        layer_type = type(layer).__name__
        layer_types[layer_type] = layer_types.get(layer_type, 0) + 1
    
    # Konvolüsyon katmanları analizi
    conv_layers = [layer for layer in model.layers if 'Conv' in type(layer).__name__]
    conv_params = sum([layer.count_params() for layer in conv_layers])
    
    # Dense katmanları analizi
    dense_layers = [layer for layer in model.layers if type(layer).__name__ == 'Dense']
    dense_params = sum([layer.count_params() for layer in dense_layers])
    
    # Model derinliği
    model_depth = len([layer for layer in model.layers if hasattr(layer, 'activation')])
    
    complexity_metrics = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': non_trainable_params,
        'model_depth': model_depth,
        'conv_parameters': conv_params,
        'dense_parameters': dense_params,
        'layer_types': layer_types,
        'conv_to_dense_ratio': conv_params / dense_params if dense_params > 0 else float('inf'),
        'parameter_efficiency': trainable_params / total_params,
        'model_size_mb': get_model_size(model)
    }
    
    # Sonuçları yazdır
    print("\n" + "="*60)
    print("MODEL KARMAŞIKLIK ANALİZİ")
    print("="*60)
    print(f"Toplam Parametreler        : {total_params:,}")
    print(f"Eğitilebilir Parametreler  : {trainable_params:,}")
    print(f"Eğitilemez Parametreler    : {non_trainable_params:,}")
    print(f"Model Derinliği            : {model_depth}")
    print(f"Konvolüsyon Parametreleri  : {conv_params:,}")
    print(f"Dense Parametreler         : {dense_params:,}")
    print(f"Conv/Dense Oranı           : {complexity_metrics['conv_to_dense_ratio']:.2f}")
    print(f"Parametre Verimliliği      : {complexity_metrics['parameter_efficiency']:.2f}")
    print(f"Model Boyutu               : {complexity_metrics['model_size_mb']:.2f} MB")
    print(f"\nKatman Dağılımı:")
    for layer_type, count in layer_types.items():
        print(f"  {layer_type:<20} : {count}")
    print("="*60)
    
    return complexity_metrics

def save_model_config(model, config_path='models/model_config.json'):
    """
    Model konfigürasyonunu JSON dosyasına kaydeder
    
    Args:
        model: Keras modeli
        config_path: Konfigürasyon dosyası yolu
    """
    import json
    
    logger.info("Model konfigürasyonu kaydediliyor...")
    
    # Model konfigürasyonu
    config = {
        'model_type': 'CNN',
        'input_shape': model.input_shape[1:],  # Batch boyutu hariç
        'output_shape': model.output_shape[1:],
        'total_parameters': model.count_params(),
        'optimizer': model.optimizer.__class__.__name__,
        'loss_function': model.loss,
        'metrics': model.metrics_names,
        'layer_summary': []
    }
    
    # Katman detayları
    for layer in model.layers:
        layer_info = {
            'name': layer.name,
            'type': type(layer).__name__,
            'output_shape': str(layer.output_shape),
            'parameters': layer.count_params()
        }
        
        # Özel katman parametreleri
        if hasattr(layer, 'filters'):
            layer_info['filters'] = layer.filters
        if hasattr(layer, 'kernel_size'):
            layer_info['kernel_size'] = layer.kernel_size
        if hasattr(layer, 'strides'):
            layer_info['strides'] = layer.strides
        if hasattr(layer, 'activation'):
            layer_info['activation'] = str(layer.activation)
        
        config['layer_summary'].append(layer_info)
    
    # JSON dosyasına kaydet
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Model konfigürasyonu kaydedildi: {config_path}")

if __name__ == "__main__":
    # Test kodu
    print("CNN model modülü test ediliyor...")
    
    # Test için dummy veri oluştur
    x_dummy = np.random.random((100, 28, 28, 1))
    y_dummy = tf.keras.utils.to_categorical(np.random.randint(0, 10, 100), 10)
    
    # Farklı model tiplerini test et
    models_to_test = ['basic', 'advanced', 'residual']
    test_models = {}
    
    for model_type in models_to_test:
        print(f"\n{model_type.upper()} model test ediliyor...")
        model = create_cnn_model(model_type=model_type)
        
        # Kısa eğitim testi
        model.fit(x_dummy[:80], y_dummy[:80], 
                 validation_data=(x_dummy[80:], y_dummy[80:]),
                 epochs=2, verbose=0)
        
        # Değerlendirme
        loss, acc = model.evaluate(x_dummy[80:], y_dummy[80:], verbose=0)
        print(f"{model_type} model - Loss: {loss:.4f}, Accuracy: {acc:.4f}")
        
        test_models[model_type] = model
    
    # Model karşılaştırması
    print("\nModel karşılaştırması:")
    comparison = compare_models(test_models, x_dummy[80:], y_dummy[80:])
    
    # Karmaşıklık analizi
    print(f"\nAdvanced model karmaşıklık analizi:")
    complexity = analyze_model_complexity(test_models['advanced'])
    
    print("Test tamamlandı!")