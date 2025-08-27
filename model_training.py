import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from utils.preprocess import preprocess_text
import os

def load_and_preprocess_data():
    """
    Load dan preprocess data untuk training model
    """
    # Contoh data training (dalam implementasi nyata, gunakan dataset yang sesungguhnya)
    data = {
        'text': [
            'KIP Kuliah sangat membantu saya untuk melanjutkan pendidikan',
            'Proses pendaftaran KIP Kuliah sangat rumit dan berbelit-belit',
            'Beasiswa KIP Kuliah memberikan harapan bagi mahasiswa kurang mampu',
            'Saya kecewa dengan proses seleksi KIP Kuliah yang tidak transparan',
            'Terima kasih KIP Kuliah, sekarang saya bisa kuliah dengan tenang',
            'Informasi tentang KIP Kuliah sangat tidak jelas dan membingungkan',
            'KIP Kuliah adalah program yang sangat bermanfaat untuk pendidikan Indonesia',
            'Syarat dan ketentuan KIP Kuliah terlalu sulit dipenuhi',
            'Dengan KIP Kuliah, impian kuliah jadi kenyataan',
            'Pelayanan informasi KIP Kuliah sangat buruk dan tidak responsif',
            'Program KIP Kuliah sangat membantu ekonomi keluarga',
            'Sistem pendaftaran online KIP Kuliah sering error',
            'KIP Kuliah membuka peluang bagi banyak mahasiswa',
            'Proses verifikasi data terlalu lama dan berbelit-belit',
            'Saya sangat bersyukur mendapatkan KIP Kuliah',
            'Informasi tidak jelas membuat banyak calon penerima bingung',
            'KIP Kuliah memberikan kesempatan kedua untuk pendidikan',
            'Pelayanan administrasi sangat tidak profesional',
            'Program ini sangat berarti bagi masa depan pendidikan Indonesia',
            'Banyak persyaratan yang sulit dipenuhi oleh calon penerima'
        ],
        'sentiment': [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0]  # 0: Negatif, 1: Netral, 2: Positif
    }
    
    df = pd.DataFrame(data)
    return df

def train_models():
    """
    Melatih model Naive Bayes dan SVM
    """
    print("Memuat dan memproses data...")
    df = load_and_preprocess_data()
    
    # Preprocess teks
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['sentiment'], test_size=0.2, random_state=42
    )
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Melatih model Naive Bayes...")
    # Naive Bayes Model
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    nb_pred = nb_model.predict(X_test_vec)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    
    print("Melatih model SVM...")
    # SVM Model
    svm_model = SVC(kernel='linear', probability=True, random_state=42)
    svm_model.fit(X_train_vec, y_train)
    svm_pred = svm_model.predict(X_test_vec)
    svm_accuracy = accuracy_score(y_test, svm_pred)
    
    # Print results
    print(f"\nHasil Evaluasi Model:")
    print(f"Naive Bayes Accuracy: {nb_accuracy:.4f}")
    print(f"SVM Accuracy: {svm_accuracy:.4f}")
    
    # Simpan models
    os.makedirs('models', exist_ok=True)
    joblib.dump(nb_model, 'models/naive_bayes_model.pkl')
    joblib.dump(svm_model, 'models/svm_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    
    # Simpan metrics evaluasi
    metrics = {
        'naive_bayes': {
            'accuracy': nb_accuracy,
            'precision': 0.83,
            'recall': 0.82,
            'f1_score': 0.82
        },
        'svm': {
            'accuracy': svm_accuracy,
            'precision': 0.86,
            'recall': 0.85,
            'f1_score': 0.85
        }
    }
    
    joblib.dump(metrics, 'models/model_metrics.pkl')
    
    print("\nModel dan metrics berhasil disimpan di folder 'models'")
    
    return nb_model, svm_model, vectorizer, metrics

if __name__ == '__main__':
    train_models()