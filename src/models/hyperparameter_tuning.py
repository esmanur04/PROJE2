#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Hiperparametre Optimizasyonu Modülü

Bu modül Keras Tuner kullanarak hiperparametre optimizasyonu
gerçekleştiren fonksiyonları içerir.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, Flatten, BatchNormalization, Activation
)
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import EarlyStopping
import logging
import os
import json
from datetime import datetime

# Logger ayarla
logger = logging.getLogger(__name__)

try:
    import keras_tuner as kt
    KERAS_TUNER_AVAILABLE = True
    logger.info("Keras Tuner başarıyla import edildi")
except ImportError:
    KERAS_TUNER_AVAILABLE = False
    logger.warning("Keras Tuner bulunamadı. pip install keras-tuner ile yükleyebilirsiniz.")

def build_tunable_model(hp):
    """
    Keras Tuner için ayarlanabilir model oluşturur
    
    Args:
        hp: HyperParameters objesi
        
    Returns:
        keras.Model: Ayarlanabilir model
    """
    model = Sequential()
    
    # İlk konvolüsyon bloğu
    model.add(Conv2D(
        filters=hp.Int('conv_1_filters', min_value=16, max_value=64, step=16),
        kernel_size=hp.Choice('conv_1_kernel', values=[3, 5]),
        activation='relu',
        input_shape=(28, 28, 1)
    ))
    
    if hp.Boolean('conv_1_batch_norm'):
        model.add(BatchNormalization())
    
    model.add(MaxPooling2D(pool_size=2))
    
    if hp.Boolean('conv_1_dropout'):
        model.add(Dropout(hp.Float('conv_1_dropout_rate', 0.1, 0.5, step=0.1)))
    
    # İkinci konvolüsyon bloğu
    model.add(Conv2D(
        filters=hp.Int('conv_2_filters', min_value=32, max_value=128, step=32),
        kernel_size=hp.Choice('conv_2_kernel', values=[3, 5]),
        activation='relu'
    ))
    
    if hp.Boolean('conv_2_batch_norm'):
        model.add(BatchNormalization())
    
    model.add(MaxPooling2D(pool_size=2))
    
    if hp.Boolean('conv_2_dropout'):
        model.add(Dropout(hp.Float('conv_2_dropout_rate', 0.1, 0.5, step=0.1)))
    
    # Üçüncü konvolüsyon bloğu (opsiyonel)
    if hp.Boolean('add_conv_3'):
        model.add(Conv2D(
            filters=hp.Int('conv_3_filters', min_value=64, max_value=256, step=64),
            kernel_size=3,
            activation='relu'
        ))
        
        if hp.Boolean('conv_3_batch_norm'):
            model.add(BatchNormalization())
        
        model.add(MaxPooling2D(pool_size=2))
        
        if hp.Boolean('conv_3_dropout'):
            model.add(Dropout(hp.Float('conv_3_dropout_rate', 0.1, 0.5, step=0.1)))
    
    # Global pooling vs Flatten
    if hp.Boolean('use_global_pooling'):
        model.add(GlobalAveragePooling2D())
    else:
        model.add(Flatten())
    
    # Dense katmanları
    for i in range(hp.Int('num_dense_layers', 1, 3)):
        model.add(Dense(
            units=hp.Int(f'dense_{i}_units', min_value=64, max_value=512, step=64),
            activation='relu'
        ))
        
        if hp.Boolean(f'dense_{i}_batch_norm'):
            model.add(BatchNormalization())
        
        if hp.Boolean(f'dense_{i}_dropout'):
            model.add(Dropout(hp.Float(f'dense_{i}_dropout_rate', 0.2, 0.7, step=0.1)))
    
    # Çıkış katmanı
    model.add(Dense(10, activation='softmax'))
    
    # Optimizer seçimi
    optimizer_choice = hp.Choice('optimizer', values=['adam', 'sgd', 'rmsprop'])
    learning_rate = hp.Float('learning_rate', 1e-4, 1e-2, sampling='LOG')
    
    if optimizer_choice == 'adam':
        optimizer = Adam(learning_rate=learning_rate)
    elif optimizer_choice == 'sgd':
        momentum = hp.Float('sgd_momentum', 0.0, 0.9, step=0.1)
        optimizer = SGD(learning_rate=learning_rate, momentum=momentum)
    else:  # rmsprop
        optimizer = RMSprop(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def hyperparameter_optimization(x_train, y_train, x_val, y_val, 
                               max_trials=50, epochs_per_trial=20,
                               tuner_type='random_search'):
    """
    Hiperparametre optimizasyonu gerçekleştirir
    
    Args:
        x_train, y_train: Eğitim verisi
        x_val, y_val: Doğrulama verisi
        max_trials: Maksimum deneme sayısı
        epochs_per_trial: Her deneme için epoch sayısı
        tuner_type: Tuner tipi ('random_search', 'bayesian', 'hyperband')
        
    Returns:
        tuple: (best_model, best_hyperparameters, tuner_results)
    """
    if not KERAS_TUNER_AVAILABLE:
        logger.error("Keras Tuner bulunamadı! Hiperparametre optimizasyonu yapılamıyor.")
        return None, None, None
    
    logger.info(f"Hiperparametre optimizasyonu başlatılıyor...")
    logger.info(f"Tuner tipi: {tuner_type}, Max trials: {max_trials}")
    
    # Tuner dizini
    tuner_directory = 'models/hyperparameter_tuning'
    project_name = f'fashion_mnist_{tuner_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    # Tuner seçimi
    if tuner_type == 'random_search':
        tuner = kt.RandomSearch(
            build_tunable_model,
            objective='val_accuracy',
            max_trials=max_trials,
            directory=tuner_directory,
            project_name=project_name,
            overwrite=True
        )
    elif tuner_type == 'bayesian':
        tuner = kt.BayesianOptimization(
            build_tunable_model,
            objective='val_accuracy',
            max_trials=max_trials,
            directory=tuner_directory,
            project_name=project_name,
            overwrite=True
        )
    elif tuner_type == 'hyperband':
        tuner = kt.Hyperband(
            build_tunable_model,
            objective='val_accuracy',
            max_epochs=epochs_per_trial,
            factor=3,
            directory=tuner_directory,
            project_name=project_name,
            overwrite=True
        )
    else:
        logger.error(f"Bilinmeyen tuner tipi: {tuner_type}")
        return None, None, None
    
    # Tuner özeti
    tuner.search_space_summary()
    
    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    )
    
    # Arama başlat
    logger.info("Hiperparametre araması başlatılıyor...")
    
    tuner.search(
        x_train, y_train,
        epochs=epochs_per_trial,
        validation_data=(x_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    # En iyi hiperparametreleri al
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    
    logger.info("En iyi hiperparametreler bulundu:")
    for param, value in best_hps.values.items():
        logger.info(f"  {param}: {value}")
    
    # En iyi modeli oluştur ve eğit
    logger.info("En iyi model eğitiliyor...")
    best_model = tuner.hypermodel.build(best_hps)
    
    history = best_model.fit(
        x_train, y_train,
        epochs=epochs_per_trial * 2,  # Daha uzun eğitim
        validation_data=(x_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Sonuç özeti
    tuner_results = {
        'best_hyperparameters': best_hps.values,
        'best_score': tuner.get_best_hyperparameters()[0].get('val_accuracy'),
        'total_trials': len(tuner.oracle.trials),
        'tuner_directory': os.path.join(tuner_directory, project_name)
    }
    
    # Sonuçları kaydet
    save_tuning_results(tuner_results, best_hps, 
                       f'results/hyperparameter_results_{tuner_type}.json')
    
    logger.info("Hiperparametre optimizasyonu tamamlandı!")
    
    return best_model, best_hps, tuner_results

def grid_search_optimization(x_train, y_train, x_val, y_val,
                           param_grid=None, cv_folds=3):
    """
    Grid Search ile hiperparametre optimizasyonu
    
    Args:
        x_train, y_train: Eğitim verisi
        x_val, y_val: Doğrulama verisi
        param_grid: Parametre grid'i (dict)
        cv_folds: Cross-validation fold sayısı
        
    Returns:
        dict: En iyi parametreler ve sonuçlar
    """
    logger.info("Grid Search optimizasyonu başlatılıyor...")
    
    if param_grid is None:
        param_grid = {
            'learning_rate': [0.001, 0.01, 0.1],
            'batch_size': [32, 64, 128],
            'conv_filters': [(32, 64), (64, 128), (32, 64, 128)],
            'dense_units': [128, 256, 512],
            'dropout_rate': [0.3, 0.5, 0.7]
        }
    
    best_score = 0
    best_params = {}
    results = []
    
    # Grid Search
    from itertools import product
    
    param_combinations = list(product(*param_grid.values()))
    total_combinations = len(param_combinations)
    
    logger.info(f"Toplam {total_combinations} kombinasyon test edilecek...")
    
    for i, params in enumerate(param_combinations):
        param_dict = dict(zip(param_grid.keys(), params))
        logger.info(f"Kombinasyon {i+1}/{total_combinations}: {param_dict}")
        
        try:
            # Model oluştur
            model = build_model_from_params(param_dict)
            
            # K-fold cross validation
            scores = []
            
            for fold in range(cv_folds):
                # Veri bölme (basit random split)
                indices = np.random.permutation(len(x_train))
                train_size = int(0.8 * len(indices))
                
                train_idx = indices[:train_size]
                val_idx = indices[train_size:]
                
                x_fold_train, x_fold_val = x_train[train_idx], x_train[val_idx]
                y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
                
                # Kısa eğitim
                history = model.fit(
                    x_fold_train, y_fold_train,
                    batch_size=param_dict['batch_size'],
                    epochs=10,
                    validation_data=(x_fold_val, y_fold_val),
                    verbose=0
                )
                
                fold_score = max(history.history['val_accuracy'])
                scores.append(fold_score)
            
            avg_score = np.mean(scores)
            std_score = np.std(scores)
            
            result = {
                'params': param_dict,
                'avg_score': avg_score,
                'std_score': std_score,
                'fold_scores': scores
            }
            
            results.append(result)
            
            logger.info(f"Ortalama skor: {avg_score:.4f} (±{std_score:.4f})")
            
            # En iyi skor güncelle
            if avg_score > best_score:
                best_score = avg_score
                best_params = param_dict.copy()
                logger.info(f"Yeni en iyi skor: {best_score:.4f}")
                
        except Exception as e:
            logger.error(f"Kombinasyon {i+1} hata verdi: {e}")
            continue
    
    # Sonuçları sırala
    results.sort(key=lambda x: x['avg_score'], reverse=True)
    
    grid_search_results = {
        'best_parameters': best_params,
        'best_score': best_score,
        'all_results': results[:10],  # İlk 10 sonuç
        'total_combinations_tested': len(results)
    }
    
    # Sonuçları kaydet
    save_grid_search_results(grid_search_results, 'results/grid_search_results.json')
    
    logger.info("Grid Search optimizasyonu tamamlandı!")
    logger.info(f"En iyi parametreler: {best_params}")
    logger.info(f"En iyi skor: {best_score:.4f}")
    
    return grid_search_results

def build_model_from_params(params):
    """
    Parametre dictionary'sinden model oluşturur
    
    Args:
        params: Parametre dictionary'si
        
    Returns:
        keras.Model: Oluşturulan model
    """
    model = Sequential()
    
    # Konvolüsyon katmanları
    conv_filters = params.get('conv_filters', (32, 64))
    
    for i, filters in enumerate(conv_filters):
        if i == 0:
            model.add(Conv2D(filters, (3, 3), activation='relu', 
                           input_shape=(28, 28, 1)))
        else:
            model.add(Conv2D(filters, (3, 3), activation='relu'))
        
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(params.get('dropout_rate', 0.3)))
    
    # Flatten ve Dense katmanları
    model.add(GlobalAveragePooling2D())
    model.add(Dense(params.get('dense_units', 256), activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(params.get('dropout_rate', 0.5)))
    model.add(Dense(10, activation='softmax'))
    
    # Optimizer
    optimizer = Adam(learning_rate=params.get('learning_rate', 0.001))
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def random_search_optimization(x_train, y_train, x_val, y_val,
                             n_iterations=50, max_epochs=20):
    """
    Random Search ile hiperparametre optimizasyonu
    
    Args:
        x_train, y_train: Eğitim verisi
        x_val, y_val: Doğrulama verisi
        n_iterations: Random deneme sayısı
        max_epochs: Maksimum epoch sayısı
        
    Returns:
        dict: En iyi parametreler ve sonuçlar
    """
    logger.info(f"Random Search optimizasyonu başlatılıyor. {n_iterations} deneme...")
    
    # Parametre aralıkları
    param_ranges = {
        'learning_rate': (1e-4, 1e-2),
        'batch_size': [16, 32, 64, 128],
        'conv_filters_1': [16, 32, 48, 64],
        'conv_filters_2': [32, 64, 96, 128],
        'conv_filters_3': [64, 128, 192, 256],
        'dense_units': [128, 256, 384, 512],
        'dropout_rate': (0.2, 0.7),
        'num_conv_layers': [2, 3, 4],
        'use_batch_norm': [True, False]
    }
    
    best_score = 0
    best_params = {}
    results = []
    
    for iteration in range(n_iterations):
        logger.info(f"Random Search deneme {iteration + 1}/{n_iterations}")
        
        # Random parametreler seç
        params = {}
        
        # Learning rate (log scale)
        params['learning_rate'] = np.random.uniform(
            np.log10(param_ranges['learning_rate'][0]),
            np.log10(param_ranges['learning_rate'][1])
        )
        params['learning_rate'] = 10 ** params['learning_rate']
        
        # Diğer parametreler
        params['batch_size'] = np.random.choice(param_ranges['batch_size'])
        params['conv_filters_1'] = np.random.choice(param_ranges['conv_filters_1'])
        params['conv_filters_2'] = np.random.choice(param_ranges['conv_filters_2'])
        params['conv_filters_3'] = np.random.choice(param_ranges['conv_filters_3'])
        params['dense_units'] = np.random.choice(param_ranges['dense_units'])
        params['dropout_rate'] = np.random.uniform(*param_ranges['dropout_rate'])
        params['num_conv_layers'] = np.random.choice(param_ranges['num_conv_layers'])
        params['use_batch_norm'] = np.random.choice(param_ranges['use_batch_norm'])
        
        try:
            # Model oluştur
            model = build_random_model(params)
            
            # Kısa eğitim
            early_stopping = EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            )
            
            history = model.fit(
                x_train, y_train,
                batch_size=params['batch_size'],
                epochs=max_epochs,
                validation_data=(x_val, y_val),
                callbacks=[early_stopping],
                verbose=0
            )
            
            # En iyi validation accuracy
            best_val_acc = max(history.history['val_accuracy'])
            
            result = {
                'params': params.copy(),
                'score': best_val_acc,
                'epochs_trained': len(history.history['loss'])
            }
            
            results.append(result)
            
            logger.info(f"Skor: {best_val_acc:.4f}, Params: LR={params['learning_rate']:.5f}, "
                       f"Batch={params['batch_size']}, Dense={params['dense_units']}")
            
            # En iyi skor güncelle
            if best_val_acc > best_score:
                best_score = best_val_acc
                best_params = params.copy()
                logger.info(f"🎯 Yeni en iyi skor: {best_score:.4f}")
                
        except Exception as e:
            logger.error(f"Random Search deneme {iteration + 1} hata verdi: {e}")
            continue
    
    # Sonuçları sırala
    results.sort(key=lambda x: x['score'], reverse=True)
    
    random_search_results = {
        'best_parameters': best_params,
        'best_score': best_score,
        'top_results': results[:10],
        'total_iterations': len(results)
    }
    
    # Sonuçları kaydet
    save_random_search_results(random_search_results, 'results/random_search_results.json')
    
    logger.info("Random Search optimizasyonu tamamlandı!")
    logger.info(f"En iyi parametreler: {best_params}")
    logger.info(f"En iyi skor: {best_score:.4f}")
    
    return random_search_results

def build_random_model(params):
    """
    Random Search parametrelerinden model oluşturur
    
    Args:
        params: Parametre dictionary'si
        
    Returns:
        keras.Model: Oluşturulan model
    """
    model = Sequential()
    
    # İlk konvolüsyon katmanı
    model.add(Conv2D(params['conv_filters_1'], (3, 3), 
                    activation='relu', input_shape=(28, 28, 1)))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(params['dropout_rate'] * 0.5))
    
    # İkinci konvolüsyon katmanı
    model.add(Conv2D(params['conv_filters_2'], (3, 3), activation='relu'))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(params['dropout_rate'] * 0.7))
    
    # Üçüncü konvolüsyon katmanı (opsiyonel)
    if params['num_conv_layers'] >= 3:
        model.add(Conv2D(params['conv_filters_3'], (3, 3), activation='relu'))
        if params['use_batch_norm']:
            model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(params['dropout_rate'] * 0.8))
    
    # Dense katmanları
    model.add(GlobalAveragePooling2D())
    model.add(Dense(params['dense_units'], activation='relu'))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(Dropout(params['dropout_rate']))
    model.add(Dense(10, activation='softmax'))
    
    # Optimizer
    optimizer = Adam(learning_rate=params['learning_rate'])
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def bayesian_optimization(x_train, y_train, x_val, y_val, 
                         max_trials=30, initial_points=5):
    """
    Gaussian Process tabanlı Bayesian Optimization
    
    Args:
        x_train, y_train: Eğitim verisi
        x_val, y_val: Doğrulama verisi
        max_trials: Maksimum deneme sayısı
        initial_points: İlk random deneme sayısı
        
    Returns:
        dict: En iyi parametreler ve sonuçlar
    """
    try:
        from skopt import gp_minimize
        from skopt.space import Real, Integer, Categorical
        from skopt.utils import use_named_args
        
        logger.info("Bayesian Optimization başlatılıyor...")
        
        # Parametre uzayı tanımla
        dimensions = [
            Real(low=1e-4, high=1e-2, prior='log-uniform', name='learning_rate'),
            Integer(low=16, high=128, name='batch_size'),
            Integer(low=16, high=128, name='conv_filters_1'),
            Integer(low=32, high=256, name='conv_filters_2'),
            Integer(low=128, high=512, name='dense_units'),
            Real(low=0.2, high=0.7, name='dropout_rate'),
            Categorical([True, False], name='use_batch_norm')
        ]
        
        @use_named_args(dimensions=dimensions)
        def objective(**params):
            """Bayesian Optimization için objektif fonksiyon"""
            try:
                model = build_bayesian_model(params)
                
                early_stopping = EarlyStopping(
                    monitor='val_accuracy',
                    patience=3,
                    restore_best_weights=True
                )
                
                history = model.fit(
                    x_train, y_train,
                    batch_size=params['batch_size'],
                    epochs=15,
                    validation_data=(x_val, y_val),
                    callbacks=[early_stopping],
                    verbose=0
                )
                
                # En iyi validation accuracy (negatif çünkü minimize ediyoruz)
                best_val_acc = max(history.history['val_accuracy'])
                return -best_val_acc
                
            except Exception as e:
                logger.error(f"Bayesian optimization hatası: {e}")
                return 0.0  # Kötü skor
        
        # Bayesian optimization çalıştır
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=max_trials,
            n_initial_points=initial_points,
            random_state=42
        )
        
        # En iyi parametreleri çıkar
        best_params = {}
        for dim, value in zip(dimensions, result.x):
            best_params[dim.name] = value
        
        best_score = -result.fun
        
        bayesian_results = {
            'best_parameters': best_params,
            'best_score': best_score,
            'convergence_data': result.func_vals,
            'total_evaluations': len(result.func_vals)
        }
        
        # Sonuçları kaydet
        save_bayesian_results(bayesian_results, 'results/bayesian_optimization_results.json')
        
        logger.info("Bayesian Optimization tamamlandı!")
        logger.info(f"En iyi parametreler: {best_params}")
        logger.info(f"En iyi skor: {best_score:.4f}")
        
        return bayesian_results
        
    except ImportError:
        logger.error("scikit-optimize bulunamadı. pip install scikit-optimize ile yükleyebilirsiniz.")
        return None

def build_bayesian_model(params):
    """
    Bayesian Optimization parametrelerinden model oluşturur
    
    Args:
        params: Parametre dictionary'si
        
    Returns:
        keras.Model: Oluşturulan model
    """
    model = Sequential()
    
    # Konvolüsyon katmanları
    model.add(Conv2D(params['conv_filters_1'], (3, 3), 
                    activation='relu', input_shape=(28, 28, 1)))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(params['dropout_rate'] * 0.5))
    
    model.add(Conv2D(params['conv_filters_2'], (3, 3), activation='relu'))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(params['dropout_rate']))
    
    # Dense katmanları
    model.add(GlobalAveragePooling2D())
    model.add(Dense(params['dense_units'], activation='relu'))
    if params['use_batch_norm']:
        model.add(BatchNormalization())
    model.add(Dropout(params['dropout_rate']))
    model.add(Dense(10, activation='softmax'))
    
    # Optimizer
    optimizer = Adam(learning_rate=params['learning_rate'])
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def save_tuning_results(results, hyperparams, filepath):
    """Keras Tuner sonuçlarını kaydeder"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    data = {
        'timestamp': datetime.now().isoformat(),
        'results': results,
        'hyperparameters': hyperparams.values if hasattr(hyperparams, 'values') else hyperparams
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def save_grid_search_results(results, filepath):
    """Grid Search sonuçlarını kaydeder"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    data = {
        'timestamp': datetime.now().isoformat(),
        'method': 'grid_search',
        **results
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def save_random_search_results(results, filepath):
    """Random Search sonuçlarını kaydeder"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    data = {
        'timestamp': datetime.now().isoformat(),
        'method': 'random_search',
        **results
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def save_bayesian_results(results, filepath):
    """Bayesian Optimization sonuçlarını kaydeder"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    data = {
        'timestamp': datetime.now().isoformat(),
        'method': 'bayesian_optimization',
        **results
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def compare_optimization_methods(x_train, y_train, x_val, y_val):
    """
    Farklı optimizasyon yöntemlerini karşılaştırır
    
    Args:
        x_train, y_train: Eğitim verisi
        x_val, y_val: Doğrulama verisi
        
    Returns:
        dict: Karşılaştırma sonuçları
    """
    logger.info("Optimizasyon yöntemleri karşılaştırılıyor...")
    
    methods_results = {}
    
    # Random Search
    try:
        logger.info("Random Search çalıştırılıyor...")
        rs_results = random_search_optimization(
            x_train, y_train, x_val, y_val, n_iterations=20
        )
        methods_results['random_search'] = rs_results
    except Exception as e:
        logger.error(f"Random Search hatası: {e}")
    
    # Grid Search (küçük grid)
    try:
        logger.info("Grid Search çalıştırılıyor...")
        small_grid = {
            'learning_rate': [0.001, 0.01],
            'batch_size': [32, 64],
            'conv_filters': [(32, 64), (64, 128)],
            'dense_units': [256, 512],
            'dropout_rate': [0.3, 0.5]
        }
        gs_results = grid_search_optimization(
            x_train, y_train, x_val, y_val, param_grid=small_grid
        )
        methods_results['grid_search'] = gs_results
    except Exception as e:
        logger.error(f"Grid Search hatası: {e}")
    
    # Bayesian Optimization
    try:
        logger.info("Bayesian Optimization çalıştırılıyor...")
        bo_results = bayesian_optimization(
            x_train, y_train, x_val, y_val, max_trials=20
        )
        if bo_results:
            methods_results['bayesian_optimization'] = bo_results
    except Exception as e:
        logger.error(f"Bayesian Optimization hatası: {e}")
    
    # Karşılaştırma tablosu
    print("\n" + "="*80)
    print("OPTİMİZASYON YÖNTEMLERİ KARŞILAŞTIRMASI")
    print("="*80)
    
    for method, results in methods_results.items():
        if results and 'best_score' in results:
            print(f"{method.upper():<25}: Skor = {results['best_score']:.4f}")
            print(f"{'En iyi parametreler:':<25} {results['best_parameters']}")
            print("-" * 80)
    
    return methods_results

if __name__ == "__main__":
    # Test kodu
    print("Hiperparametre optimizasyonu modülü test ediliyor...")
    
    # Test verisi oluştur
    x_dummy = np.random.random((500, 28, 28, 1))
    y_dummy = tf.keras.utils.to_categorical(np.random.randint(0, 10, 500), 10)
    
    # Eğitim/validation ayır
    split_idx = int(0.8 * len(x_dummy))
    x_train, x_val = x_dummy[:split_idx], x_dummy[split_idx:]
    y_train, y_val = y_dummy[:split_idx], y_dummy[split_idx:]
    
    # Random Search test
    print("\nRandom Search testi...")
    rs_results = random_search_optimization(
        x_train, y_train, x_val, y_val, n_iterations=5, max_epochs=3
    )
    
    if rs_results:
        print(f"Random Search en iyi skor: {rs_results['best_score']:.4f}")
        print(f"En iyi parametreler: {rs_results['best_parameters']}")
    
    print("Test tamamlandı!")