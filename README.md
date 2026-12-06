# Diyabet Sınıflandırma: Tabular Data Analysis & Classification Project

CDC'nin BRFSS 2015 anket verisiyle bir kişinin **sağlıklı**, **prediyabetli** veya **diyabetli** olduğunu tahmin eden uçtan uca bir makine öğrenmesi pipeline'ı. Proje; veri kalitesi analizi, eksik veri doldurma (MVI), iki farklı sentetik veri üretim yöntemi ve üç farklı model ailesinin (Perceptron, LightGBM, TabNet) karşılaştırmasını içeriyor.

## Dataset

**Diabetes Health Indicators Dataset** (`diabetes_012_health_indicators_BRFSS2015.csv`)
Kaynak: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

CSV dosyasını Kaggle'dan indirip notebook ile aynı klasöre koyun.

| Target (`Diabetes_012`) | Anlamı | Oran |
|---|---|---|
| 0 | Diyabet yok | %84.2 |
| 1 | Prediyabet | %1.8 |
| 2 | Diyabet | %13.9 |

## Ödev Şartlarına Uygunluk

| Şart | Alt sınır | Bu proje |
|---|---|---|
| Satır sayısı | ≥ 20.000 | 253.680 (duplicate silindikten sonra 229.781) |
| Feature sayısı | ≥ 20 | 21 |
| Kategorik / encoding gerektiren feature | ≥ %30 | 18 / 21 = %86 (14 binary + 4 ordinal) |
| Eksik veri | ≥ %5 | %6 (rastgele eklendi) |
| Sınıf yapısı | ≥ 3 sınıf veya ≥ 1:3 imbalance | 3 sınıf, en küçük sınıf %1.8 |

## Pipeline

1. **Baseline:** Ham veriyle Perceptron ve LightGBM, `class_weight="balanced"` denemesi
2. **Veri kalitesi:** Geçerlilik kontrolü, mantıksal tutarlılık, duplicate analizi (split öncesi silindi), IQR ile outlier analizi (BMI > 70 train'den silindi)
3. **Encoding ve scaling:** Kolonların türlere ayrılması, ordinal vs one-hot karşılaştırması, StandardScaler
4. **Eksik veri (MVI):** %6 rastgele NaN, Median vs KNNImputer vs MICE (IterativeImputer)
5. **Sentetik veri:** SMOTE vs CTGAN, KS-test, Wasserstein mesafesi, korelasyon farkı, TSTR vs TRTR
6. **Hiperparametre ayarı:** Perceptron (learning rate + L2), LightGBM (Optuna + 5-fold Stratified CV, SMOTE her fold'un içinde)
7. **TabNet:** n_d, n_a, n_steps ayarı, early stopping, attention mask analizi
8. **Final değerlendirme:** Macro/Weighted F1, ROC-AUC, PR-AUC

Bütün dönüşümler (imputer, scaler, SMOTE) sadece train setine `fit` edildi; test seti en sona kadar dokunulmadan kaldı.

## Sonuçlar (Test Seti)

| Model | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | Diyabetlileri "sağlıklı" sanma oranı |
|---|---|---|---|---|---|
| Perceptron | 0.442 | 0.788 | 0.688 | 0.446 | %47 |
| **LightGBM** | **0.446** | 0.781 | 0.733 | **0.458** | %46 |
| TabNet | 0.417 | 0.694 | **0.736** | 0.455 | **%19** |

**Sentetik veri karşılaştırması (sınıf 1, gerçek vs sentetik):**

| Yöntem | LightGBM Macro F1 | KS (ort.) | Wasserstein (ort.) | Korelasyon farkı (ort.) |
|---|---|---|---|---|
| Sentetik yok | 0.39 | - | - | - |
| SMOTE | 0.43 | 0.027 | 0.080 | 0.010 |
| CTGAN | 0.40 | 0.103 | 0.309 | 0.036 |

CTGAN için TSTR / TRTR oranı: **0.95**

## Ana Bulgular

- **LightGBM** macro F1 ve PR-AUC'de en iyi model oldu.
- **TabNet** ayırt etme gücünde LightGBM'e eşit (ROC-AUC) ve diyabetlileri çok daha az kaçırıyor. Hasta kaçırmamanın öncelikli olduğu bir tarama senaryosunda daha uygun olabilir.
- **Diyabet** bu anket verisiyle makul derecede ayırt edilebiliyor (ROC-AUC 0.80).
- **Prediyabet** ayırt edilemiyor: PR-AUC rastgele seviyede (0.02-0.03). Class weight, SMOTE, CTGAN ve hiperparametre ayarı bunu değiştirmedi. Anket cevapları prediyabeti sağlıklı ve diyabetliden ayırmaya yetmiyor.
- **SMOTE**, CTGAN'a göre gerçek veriye daha yakın veri üretti ve modeli daha çok iyileştirdi. CTGAN, modelin en önemli bulduğu kolonlardan ikisini (PhysHlth, MentHlth) gerçeğe en uzak şekilde üretti.
- En önemli risk faktörleri (LightGBM ve TabNet ortak): **BMI, GenHlth, Age, HighBP, HighChol**.

## Grafikler

1. Missingness matrix ve heatmap (missingno)
2. Gerçek vs sentetik dağılımlar (SMOTE ve CTGAN)
3. Korelasyon farkı heatmap'i: |Corr_gerçek − Corr_sentetik|
4. TabNet attention mask'leri ve LightGBM vs TabNet feature importance
5. Sınıf bazında ROC ve Precision-Recall eğrileri (3 model)
6. Normalize confusion matrix grid (3 model)

## Çalıştırma

```bash
pip install -r requirements.txt
jupyter lab data_science.ipynb
```

Notebook baştan sona sırayla çalıştırılmalıdır (**Kernel → Restart Kernel and Run All Cells**). KNNImputer ve Optuna adımları birkaç dakika sürebilir. TabNet, CUDA destekli bir GPU varsa onu otomatik kullanır.

## Ekip

| Rol | İsim |
|---|---|
| Data Architect & Quality Specialist | |
| Classical & Tree-Based Model Specialist | |
| TabNet & Comparative Analytics Specialist | |
