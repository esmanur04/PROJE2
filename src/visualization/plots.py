#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fashion-MNIST Görselleştirme Modülü

Bu modül eğitim sonuçları, model performansı ve veri analizi
görselleştirmelerini gerçekleştiren fonksiyonları içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import logging
import os

# Logger ayarla
logger = logging.getLogger(__name__)

# Fashion-MNIST sınıf isimleri
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# Grafik stili ayarla
plt.style.use('default')
sns.set_palette("husl")

def plot_training_history(history, save_path='results/figures/training_history.png'):
    """
    Eğitim geçmişini görselleştirir (accuracy ve loss grafikleri)
    
    Args:
        history: Keras History objesi
        save_path: Kayıt yolu
    """
    logger.info("Eğitim geçmişi grafiği oluşturuluyor...")
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training & Validation Accuracy
    axes[0, 0].plot(history.history['accuracy'], 'b-', linewidth=2, label='Training Accuracy')
    if 'val_accuracy' in history.history:
        axes[0, 0].plot(history.history['val_accuracy'], 'r-', linewidth=2, label='Validation Accuracy')
    axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Training & Validation Loss
    axes[0, 1].plot(history.history['loss'], 'b-', linewidth=2, label='Training Loss')
    if 'val_loss' in history.history:
        axes[0, 1].plot(history.history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning Rate (eğer varsa)
    if 'lr' in history.history:
        axes[1, 0].plot(history.history['lr'], 'g-', linewidth=2)
        axes[1, 0].set_title('Learning Rate', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                       ha='center', va='center', fontsize=12)
        axes[1, 0].set_xlim(0, 1)
        axes[1, 0].set_ylim(0, 1)
    
    # Overfitting analizi
    if 'val_accuracy' in history.history and 'val_loss' in history.history:
        train_acc = np.array(history.history['accuracy'])
        val_acc = np.array(history.history['val_accuracy'])
        gap = train_acc - val_acc
        
        axes[1, 1].plot(gap, 'orange', linewidth=2, label='Accuracy Gap')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Training - Validation Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Overfitting uyarısı
        final_gap = gap[-1]
        if final_gap > 0.1:
            axes[1, 1].text(0.5, 0.8, f'⚠️ Overfitting Detected!\nGap: {final_gap:.3f}', 
                           transform=axes[1, 1].transAxes, ha='center',
                           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    else:
        axes[1, 1].text(0.5, 0.5, 'Validation Data\nNot Available', 
                       ha='center', va='center', fontsize=12)
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Eğitim özet bilgileri
    final_train_acc = history.history['accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    
    print("\n" + "="*50)
    print("EĞİTİM ÖZETİ")
    print("="*50)
    print(f"Final Training Accuracy: {final_train_acc:.4f}")
    print(f"Final Training Loss: {final_train_loss:.4f}")
    
    if 'val_accuracy' in history.history:
        final_val_acc = history.history['val_accuracy'][-1]
        final_val_loss = history.history['val_loss'][-1]
        print(f"Final Validation Accuracy: {final_val_acc:.4f}")
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Overfitting Gap: {final_train_acc - final_val_acc:.4f}")
    
    print(f"Total Epochs: {len(history.history['loss'])}")
    print("="*50)
    
    logger.info(f"Eğitim geçmişi grafiği kaydedildi: {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names=None, 
                         save_path='results/figures/confusion_matrix.png'):
    """
    Confusion matrix görselleştirmesi
    
    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        class_names: Sınıf isimleri
        save_path: Kayıt yolu
    """
    logger.info("Confusion matrix oluşturuluyor...")
    
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Confusion matrix hesapla
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalizasyon için
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Raw confusion matrix
    im1 = axes[0].imshow(cm, interpolation='nearest', cmap='Blues')
    axes[0].set_title('Confusion Matrix (Raw Counts)', fontsize=14, fontweight='bold')
    
    # Metin ekle
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=10)
    
    # Normalized confusion matrix
    im2 = axes[1].imshow(cm_normalized, interpolation='nearest', cmap='Blues')
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    
    # Metin ekle (normalized)
    thresh = cm_normalized.max() / 2.
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            axes[1].text(j, i, format(cm_normalized[i, j], '.2f'),
                        ha="center", va="center",
                        color="white" if cm_normalized[i, j] > thresh else "black",
                        fontsize=10)
    
    # Her iki subplot için ortak ayarlar
    for idx, ax in enumerate(axes):
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        
        # Sınıf isimlerini ayarla
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels([name[:8] + '...' if len(name) > 8 else name for name in class_names], 
                          rotation=45, ha='right')
        ax.set_yticklabels(class_names)
        
        # Colorbar
        plt.colorbar(im1 if idx == 0 else im2, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Sınıf başına doğruluk hesapla
    class_accuracies = cm.diagonal() / cm.sum(axis=1)
    
    print("\n" + "="*60)
    print("SINIF BAZINDA PERFORMANS ANALİZİ")
    print("="*60)
    for i, (class_name, accuracy) in enumerate(zip(class_names, class_accuracies)):
        print(f"{class_name:<15}: {accuracy:.4f} ({cm[i, i]}/{cm[i].sum()})")
    
    # En iyi ve en kötü performans
    best_class_idx = np.argmax(class_accuracies)
    worst_class_idx = np.argmin(class_accuracies)
    
    print(f"\n🏆 En iyi performans: {class_names[best_class_idx]} ({class_accuracies[best_class_idx]:.4f})")
    print(f"😓 En kötü performans: {class_names[worst_class_idx]} ({class_accuracies[worst_class_idx]:.4f})")
    
    # En çok karışan sınıf çiftleri
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    most_confused = np.unravel_index(np.argmax(cm_no_diag), cm_no_diag.shape)
    
    print(f"🤔 En çok karışan: {class_names[most_confused[0]]} → {class_names[most_confused[1]]} "
          f"({cm_no_diag[most_confused]} kez)")
    print("="*60)
    
    logger.info(f"Confusion matrix kaydedildi: {save_path}")

def plot_classification_report(y_true, y_pred, class_names=None,
                              save_path='results/figures/classification_report.png'):
    """
    Classification report görselleştirmesi
    
    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        class_names: Sınıf isimleri
        save_path: Kayıt yolu
    """
    logger.info("Classification report grafiği oluşturuluyor...")
    
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # Sınıf bazında metrikleri çıkar
    classes = class_names
    precision = [report[cls]['precision'] for cls in classes]
    recall = [report[cls]['recall'] for cls in classes]
    f1_score = [report[cls]['f1-score'] for cls in classes]
    support = [report[cls]['support'] for cls in classes]
    
    # Grafik oluştur
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Precision, Recall, F1-Score bar plot
    x = np.arange(len(classes))
    width = 0.25
    
    axes[0, 0].bar(x - width, precision, width, label='Precision', alpha=0.8, color='skyblue')
    axes[0, 0].bar(x, recall, width, label='Recall', alpha=0.8, color='lightcoral')
    axes[0, 0].bar(x + width, f1_score, width, label='F1-Score', alpha=0.8, color='lightgreen')
    
    axes[0, 0].set_title('Sınıf Bazında Performans Metrikleri', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Sınıflar')
    axes[0, 0].set_ylabel('Skor')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([name[:8] + '...' if len(name) > 8 else name for name in classes], 
                              rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1.1)
    
    # Support (sample counts)
    bars = axes[0, 1].bar(x, support, color='orange', alpha=0.7)
    axes[0, 1].set_title('Sınıf Başına Örnek Sayıları', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Sınıflar')
    axes[0, 1].set_ylabel('Örnek Sayısı')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([name[:8] + '...' if len(name) > 8 else name for name in classes],
                              rotation=45, ha='right')
    
    # Bar'ların üzerine değerleri yaz
    for bar, count in zip(bars, support):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(support)*0.01,
                       str(int(count)), ha='center', va='bottom', fontsize=10)
    
    # Heatmap - metriklerin heatmap görünümü
    metrics_matrix = np.array([precision, recall, f1_score])
    metric_names = ['Precision', 'Recall', 'F1-Score']
    
    im = axes[1, 0].imshow(metrics_matrix, cmap='YlOrRd', aspect='auto')
    axes[1, 0].set_title('Performans Metrikleri Heatmap', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([name[:6] for name in classes], rotation=45, ha='right')
    axes[1, 0].set_yticks(range(len(metric_names)))
    axes[1, 0].set_yticklabels(metric_names)
    
    # Heatmap'e değerleri ekle
    for i in range(len(metric_names)):
        for j in range(len(classes)):
            text = axes[1, 0].text(j, i, f'{metrics_matrix[i, j]:.3f}',
                                  ha="center", va="center", color="black", fontweight='bold')
    
    plt.colorbar(im, ax=axes[1, 0])
    
    # Macro ve Weighted averages
    macro_avg = [report['macro avg']['precision'], report['macro avg']['recall'], report['macro avg']['f1-score']]
    weighted_avg = [report['weighted avg']['precision'], report['weighted avg']['recall'], report['weighted avg']['f1-score']]
    
    x_avg = np.arange(3)
    axes[1, 1].bar(x_avg - 0.2, macro_avg, 0.4, label='Macro Avg', alpha=0.8, color='purple')
    axes[1, 1].bar(x_avg + 0.2, weighted_avg, 0.4, label='Weighted Avg', alpha=0.8, color='brown')
    
    axes[1, 1].set_title('Ortalama Performans Metrikleri', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Metrik')
    axes[1, 1].set_ylabel('Skor')
    axes[1, 1].set_xticks(x_avg)
    axes[1, 1].set_xticklabels(['Precision', 'Recall', 'F1-Score'])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1.1)
    
    # Değerleri bar'ların üzerine yaz
    for i, (macro, weighted) in enumerate(zip(macro_avg, weighted_avg)):
        axes[1, 1].text(i - 0.2, macro + 0.02, f'{macro:.3f}', ha='center', va='bottom', fontweight='bold')
        axes[1, 1].text(i + 0.2, weighted + 0.02, f'{weighted:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Text-based report
    print("\n" + "="*80)
    print("DETAYLI CLASSIFICATION REPORT")
    print("="*80)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    print("="*80)
    
    logger.info(f"Classification report kaydedildi: {save_path}")

def plot_roc_curves(y_true, y_pred_proba, class_names=None,
                   save_path='results/figures/roc_curves.png'):
    """
    Multi-class ROC eğrileri
    
    Args:
        y_true: Gerçek etiketler (one-hot encoded)
        y_pred_proba: Tahmin olasılıkları
        class_names: Sınıf isimleri
        save_path: Kayıt yolu
    """
    logger.info("ROC eğrileri oluşturuluyor...")
    
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # y_true eğer one-hot değilse dönüştür
    if len(y_true.shape) == 1:
        y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    else:
        y_true_bin = y_true
    
    n_classes = len(class_names)
    
    # Her sınıf için ROC hesapla
    fpr = {}
    tpr = {}
    roc_auc = {}
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Micro-average ROC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Grafik oluştur
    plt.figure(figsize=(15, 10))
    
    # Micro ve Macro average
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.3f})',
             color='deeppink', linestyle=':', linewidth=4)
    
    plt.plot(fpr["macro"], tpr["macro"],
             label=f'Macro-average ROC (AUC = {roc_auc["macro"]:.3f})',
             color='navy', linestyle=':', linewidth=4)
    
    # Her sınıf için ROC eğrisi
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
    
    # Diagonal (random classifier)
    plt.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.8, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Multi-class ROC Curves', fontsize=16, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"ROC eğrileri kaydedildi: {save_path}")
    
    return roc_auc

def plot_precision_recall_curves(y_true, y_pred_proba, class_names=None,
                                save_path='results/figures/precision_recall_curves.png'):
    """
    Precision-Recall eğrileri
    
    Args:
        y_true: Gerçek etiketler (one-hot encoded)
        y_pred_proba: Tahmin olasılıkları
        class_names: Sınıf isimleri
        save_path: Kayıt yolu
    """
    logger.info("Precision-Recall eğrileri oluşturuluyor...")
    
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # y_true eğer one-hot değilse dönüştür
    if len(y_true.shape) == 1:
        y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    else:
        y_true_bin = y_true
    
    n_classes = len(class_names)
    
    # Her sınıf için Precision-Recall hesapla
    precision = {}
    recall = {}
    avg_precision = {}
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
        avg_precision[i] = auc(recall[i], precision[i])
    
    # Micro-average
    precision["micro"], recall["micro"], _ = precision_recall_curve(
        y_true_bin.ravel(), y_pred_proba.ravel())
    avg_precision["micro"] = auc(recall["micro"], precision["micro"])
    
    # Grafik oluştur
    plt.figure(figsize=(15, 10))
    
    # Micro-average
    plt.plot(recall["micro"], precision["micro"],
             label=f'Micro-average (AP = {avg_precision["micro"]:.3f})',
             color='gold', linestyle=':', linewidth=4)
    
    # Her sınıf için eğri
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                label=f'{class_names[i]} (AP = {avg_precision[i]:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Multi-class Precision-Recall Curves', fontsize=16, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"Precision-Recall eğrileri kaydedildi: {save_path}")
    
    return avg_precision

def plot_prediction_confidence_analysis(y_pred_proba, y_true, y_pred,
                                       save_path='results/figures/confidence_analysis.png'):
    """
    Tahmin güven skoru analizi
    
    Args:
        y_pred_proba: Tahmin olasılıkları
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        save_path: Kayıt yolu
    """
    logger.info("Tahmin güven skoru analizi yapılıyor...")
    
    # Dizin oluştur
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Güven skorları (maksimum olasılık)
    confidence_scores = np.max(y_pred_proba, axis=1)
    
    # Doğru/yanlış tahminler
    correct_predictions = (y_true == y_pred)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Güven skoru dağılımı
    axes[0, 0].hist(confidence_scores[correct_predictions], bins=50, alpha=0.7, 
                   label='Doğru Tahminler', color='green', density=True)
    axes[0, 0].hist(confidence_scores[~correct_predictions], bins=50, alpha=0.7,
                   label='Yanlış Tahminler', color='red', density=True)
    axes[0, 0].set_title('Güven Skoru Dağılımı', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Güven Skoru')
    axes[0, 0].set_ylabel('Yoğunluk')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Güven skoru vs Doğruluk
    confidence_bins = np.linspace(0, 1, 11)
    bin_accuracies = []
    bin_counts = []
    
    for i in range(len(confidence_bins) - 1):
        bin_mask = (confidence_scores >= confidence_bins[i]) & (confidence_scores < confidence_bins[i + 1])
        if np.sum(bin_mask) > 0:
            bin_accuracy = np.mean(correct_predictions[bin_mask])
            bin_accuracies.append(bin_accuracy)
            bin_counts.append(np.sum(bin_mask))
        else:
            bin_accuracies.append(0)
            bin_counts.append(0)
    
    bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
    
    # Reliability diagram (calibration plot)
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.8, label='Perfect Calibration')
    axes[0, 1].bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, 
                  color='skyblue', edgecolor='black')
    axes[0, 1].set_title('Model Calibration (Reliability Diagram)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Güven Skoru')
    axes[0, 1].set_ylabel('Doğruluk')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    
    # Güven skoru threshold analizi
    thresholds = np.arange(0.1, 1.0, 0.1)
    accuracies_above_threshold = []
    samples_above_threshold = []
    
    for threshold in thresholds:
        above_threshold_mask = confidence_scores >= threshold
        if np.sum(above_threshold_mask) > 0:
            acc = np.mean(correct_predictions[above_threshold_mask])
            count = np.sum(above_threshold_mask)
        else:
            acc = 0
            count = 0
        accuracies_above_threshold.append(acc)
        samples_above_threshold.append(count)
    
    ax1 = axes[1, 0]
    ax2 = ax1.twinx()
    
    line1 = ax1.plot(thresholds, accuracies_above_threshold, 'b-o', linewidth=2, label='Doğruluk')
    line2 = ax2.plot(thresholds, samples_above_threshold, 'r-s', linewidth=2, label='Örnek Sayısı')
    
    ax1.set_xlabel('Güven Skoru Threshold')
    ax1.set_ylabel('Doğruluk', color='b')
    ax2.set_ylabel('Örnek Sayısı', color='r')
    ax1.set_title('Threshold vs Performans', fontsize=14, fontweight='bold')
    
    # Legend için
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')
    
    ax1.grid(True, alpha=0.3)
    
    # Sınıf bazında güven skorları
    class_confidences = []
    for class_idx in range(len(CLASS_NAMES)):
        class_mask = y_true == class_idx
        if np.sum(class_mask) > 0:
            class_conf = np.mean(confidence_scores[class_mask])
            class_confidences.append(class_conf)
        else:
            class_confidences.append(0)
    
    bars = axes[1, 1].bar(range(len(CLASS_NAMES)), class_confidences, 
                         color='orange', alpha=0.7)
    axes[1, 1].set_title('Sınıf Bazında Ortalama Güven Skoru', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Sınıflar')
    axes[1, 1].set_ylabel('Ortalama Güven Skoru')
    axes[1, 1].set_xticks(range(len(CLASS_NAMES)))
    axes[1, 1].set_xticklabels([name[:8] + '...' if len(name) > 8 else name for name in CLASS_NAMES],
                              rotation=45, ha='right')
    
    # Bar'ların üzerine değerleri yaz
    for bar, conf in zip(bars, class_confidences):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
    
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # İstatistiksel özet
    print("\n" + "="*60)
    print("GÜVENİLİRLİK ANALİZİ")
    print("="*60)
    print(f"Ortalama güven skoru: {np.mean(confidence_scores):.4f}")
    print(f"Doğru tahminlerde ort. güven: {np.mean(confidence_scores[correct_predictions]):.4f}")
    print(f"Yanlış tahminlerde ort. güven: {np.mean(confidence_scores[~correct_predictions]):.4f}")
    
    # Yüksek güvenli tahminler
    high_conf_mask = confidence_scores > 0.9
    print(f"Yüksek güvenli tahmin sayısı (>0.9): {np.sum(high_conf_mask)}")
    if np.sum(high_conf_mask) > 0:
        print(f"Yüksek güvenli tahminlerde doğruluk: {np.mean(correct_predictions[high_conf_mask]):.4f}")
    
    # Düşük güvenli tahminler
    low_conf_mask = confidence_scores < 0.6
    print(f"Düşük güvenli tahmin sayısı (<0.6): {np.sum(low_conf_mask)}")
    if np.sum(low_conf_mask) > 0:
        print(f"Düşük güvenli tahminlerde doğruluk: {np.mean(correct_predictions[low_conf_mask]):.4f}")
    
    print("="*60)
    
    logger.info(f"Güven skoru analizi kaydedildi: {save_path}")

if __name__ == "__main__":
    # Test kodu
    print("Görselleştirme modülü test ediliyor...")
    
    # Test verisi oluştur
    n_samples = 1000
    n_classes = 10
    
    # Dummy training history
    dummy_history = {
        'accuracy': np.random.random(20) * 0.3 + 0.7,
        'val_accuracy': np.random.random(20) * 0.25 + 0.65,
        'loss': np.random.random(20) * 0.5 + 0.1,
        'val_loss': np.random.random(20) * 0.6 + 0.2
    }
    
    # Dummy predictions
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    
    # Accuracy'yi biraz artır
    correct_mask = np.random.random(n_samples) < 0.8
    y_pred[correct_mask] = y_true[correct_mask]
    
    # Dummy probabilities
    y_pred_proba = np.random.random((n_samples, n_classes))
    y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)
    
    # Test görselleştirmeler
    print("\nTraining history testi...")
    
    class DummyHistory:
        def __init__(self, history_dict):
            self.history = history_dict
    
    plot_training_history(DummyHistory(dummy_history), save_path='test_training_history.png')
    
    print("\nConfusion matrix testi...")
    plot_confusion_matrix(y_true, y_pred, save_path='test_confusion_matrix.png')
    
    print("\nClassification report testi...")
    plot_classification_report(y_true, y_pred, save_path='test_classification_report.png')
    
    print("Test tamamlandı!")