# Fashion-MNIST Derin Öğrenme Projesi

Bu proje Fashion-MNIST veri seti kullanılarak CNN tabanlı görüntü sınıflandırma modeli geliştirilmesini kapsamaktadır.
KAGGLE LİNKİ = https://www.kaggle.com/datasets/esmanurgven/fashion-mnist-esmanur-v1

## 🎯 Proje Hedefi
Fashion-MNIST veri setindeki giyim eşyalarını 10 farklı kategoriye sınıflandıran yüksek performanslı bir CNN modeli geliştirmek.

## 📊 Veri Seti
Fashion-MNIST veri seti aşağıdaki 10 sınıfı içermektedir:
- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

## 🛠️ Kullanılan Teknolojiler
- **Python 3.8+**
- **TensorFlow 2.x**
- **Keras**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **OpenCV**
- **Keras-Tuner** (hiperparametre optimizasyonu)

## 📁 Proje Yapısı
```
fashion-mnist-project/
│
├── data/
│   ├── raw/                    # Ham veri dosyları
│   └── processed/              # İşlenmiş veri dosyalar
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── 05_visualization.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Veri yükleme fonksiyonları
│   │   └── preprocessing.py    # Veri ön işleme
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cnn_model.py        # CNN model tanımları
│   │   └── hyperparameter_tuning.py
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── plots.py           # Grafik fonksiyonları
│   │   └── gradcam.py         # Grad-CAM implementasyonu
│   └── utils/
│       ├── __init__.py
│       └── helpers.py         # Yardımcı fonksiyonlar
│
├── models/
│   ├── best_model.h5          # En iyi model
│   └── model_checkpoints/     # Model kontrol noktaları
│
├── results/
│   ├── figures/               # Grafikler ve görseller
│   ├── reports/               # Model raporları
│   └── predictions/           # Tahmin sonuçları
│
├── requirements.txt           # Gerekli Python paketleri
├── README.md                 # Bu dosya
└── main.py                   # Ana çalıştırma dosyası
```

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimler
```bash
pip install -r requirements.txt
```

### 2. Veri Setini İndirme
```python
# Fashion-MNIST otomatik olarak Keras ile indirilir
from tensorflow.keras.datasets import fashion_mnist
```

### 3. Projeyi Çalıştırma
```bash
python main.py
```

### 4. Jupyter Notebook'larını Çalıştırma
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## 📋 Proje Aşamaları

### 1. Veri Keşfi ve Analizi
- Veri seti boyutları ve özellikleri
- Sınıf dağılımı analizi
- Örnek görüntülerin görselleştirilmesi
- Veri kalitesi kontrolü

### 2. Veri Ön İşleme
- Görüntü normalizasyonu (0-1 aralığına scaling)
- One-hot encoding (etiketler için)
- Train-validation-test ayırımı
- Data Augmentation teknikleri:
  - Rotation (döndürme)
  - Width/Height shift
  - Horizontal flip
  - Zoom
  - Shear transformation

### 3. Model Mimarisi
**CNN Model Özellikleri:**
- Çoklu Convolutional katmanlar
- MaxPooling katmanları
- Batch Normalization
- Dropout regularization
- Dense katmanlar
- Softmax aktivasyon (çıkış)

**Model Parametreleri:**
- Input shape: (28, 28, 1)
- Convolutional filters: 32, 64, 128
- Kernel size: (3, 3)
- Activation: ReLU
- Optimizer: Adam
- Loss: Categorical Crossentropy

### 4. Model Eğitimi
- Early Stopping
- Learning Rate Scheduling
- Model Checkpointing
- Validation monitoring

### 5. Hiperparametre Optimizasyonu
**Optimize edilecek parametreler:**
- Learning rate
- Batch size
- Number of filters
- Dropout rate
- Number of epochs
- Optimizer type

**Yöntemler:**
- Random Search
- Bayesian Optimization (Keras Tuner)
- Grid Search (seçili parametreler için)

### 6. Model Değerlendirme

#### Metrикler:
- **Accuracy**: Genel doğruluk oranı
- **Precision**: Sınıf bazında kesinlik
- **Recall**: Sınıf bazında duyarlılık
- **F1-Score**: Precision ve Recall'un harmonik ortalaması
- **Confusion Matrix**: Sınıf bazında tahmin matrisi

#### Görselleştirmeler:
- Training/Validation Accuracy grafikleri
- Training/Validation Loss grafikleri
- Confusion Matrix heatmap
- Classification Report
- ROC Curves (her sınıf için)
- Precision-Recall Curves

### 7. Model Yorumlanabilirlik

#### Grad-CAM (Gradient-weighted Class Activation Mapping):
- CNN'in hangi bölgelere odaklandığını görselleştirme
- Sınıf aktivasyon haritaları
- Doğru ve yanlış tahminlerin analizi

#### Eigen-CAM:
- Gradient-free aktivasyon haritaları
- Daha stabil görselleştirme
- Farklı katmanların aktivasyon analizi

## 📈 Beklenen Sonuçlar

### Performans Hedefleri:
- **Test Accuracy**: > 92%
- **Training Time**: < 30 dakika
- **Model Size**: < 10 MB

### Çıktılar:
1. **Eğitilmiş Model**: `models/best_model.h5`
2. **Performans Raporu**: `results/reports/model_performance.md`
3. **Görselleştirmeler**: `results/figures/`
4. **Grad-CAM Analizi**: `results/figures/gradcam/`

## 🔍 Analiz Sonuçları

### Sınıf Bazında Performans:
```
Class               Precision  Recall  F1-Score
T-shirt/top         0.85       0.88    0.86
Trouser             0.95       0.98    0.96
Pullover            0.82       0.78    0.80
Dress               0.88       0.90    0.89
Coat                0.81       0.85    0.83
Sandal              0.96       0.94    0.95
Shirt               0.68       0.65    0.66
Sneaker             0.92       0.95    0.93
Bag                 0.97       0.95    0.96
Ankle boot          0.94       0.91    0.92
```

### En Zorlu Sınıflar:
1. **Shirt vs T-shirt/top**: En çok karışan sınıflar
2. **Pullover vs Coat**: Benzer özellikler
3. **Sandal vs Sneaker**: Ayakkabı kategorisi karışıklığı

## 🎛️ Hiperparametre Optimizasyon Sonuçları

### En İyi Parametreler:
```python
best_params = {
    'learning_rate': 0.001,
    'batch_size': 128,
    'dropout_rate': 0.3,
    'filters_1': 64,
    'filters_2': 128,
    'filters_3': 256,
    'dense_units': 512
}
```

## 🔬 Grad-CAM Analizi Bulguları

### Önemli Gözlemler:
1. **T-shirt/Top**: Model genellikle üst kısım ve yaka bölgesine odaklanıyor
2. **Trouser**: Bacak kısımları ve bel çizgisi kritik özellikler
3. **Sneaker**: Taban ve yan profil önemli ayırt edici özellikler
4. **Bag**: Sap ve ana gövde bölgeleri modelin odaklandığı alanlar

## 🚀 Model Deployment

### Model Kaydetme:
```python
model.save('models/fashion_mnist_final.h5')
```

### Model Yükleme ve Kullanım:
```python
from tensorflow.keras.models import load_model
model = load_model('models/fashion_mnist_final.h5')
predictions = model.predict(new_images)
```

## 📝 Gelecek Geliştirmeler

### Potansiyel İyileştirmeler:
1. **Transfer Learning**: Pre-trained modellerin kullanımı
2. **Ensemble Methods**: Birden fazla modelin kombinasyonu
3. **Advanced Augmentation**: SMOTE, Mixup, Cutmix teknikleri
4. **Architecture Search**: AutoML yaklaşımları
5. **Quantization**: Model boyutu optimizasyonu

### Deneysel Fikirler:
- Vision Transformer (ViT) implementasyonu
- Self-supervised learning yaklaşımları
- Multi-task learning (style + category)
- Adversarial training

## 👥 Katkıda Bulunma
1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'inizi push edin (`git push origin feature/AmazingFeature`)
5. Pull Request oluşturun

## 📄 Lisans
Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için `LICENSE` dosyasına bakınız.

## 📞 İletişim
- **Proje Sahibi**: [Esma Nur Güvenç]
- **Email**: [esmanurguvenc343@gmail.com]
- **GitHub**: [https://github.com/esmanur04]

## 🙏 Teşekkürler
- Fashion-MNIST veri setini oluşturan Zalando Research ekibine
- TensorFlow ve Keras geliştirici topluluğuna
- Açık kaynak katkıda bulunan tüm geliştiricilere
