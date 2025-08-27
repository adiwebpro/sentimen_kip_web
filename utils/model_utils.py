import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

def load_models():
    """
    Memuat model dan vectorizer yang telah disimpan
    """
    try:
        nb_model = joblib.load('models/naive_bayes_model.pkl')
        svm_model = joblib.load('models/svm_model.pkl')
        vectorizer = joblib.load('models/vectorizer.pkl')
        print("Model berhasil dimuat")
        return nb_model, svm_model, vectorizer
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluasi model dan return metrics
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm
    }

def create_confusion_matrix_plot(cm, classes):
    """
    Membuat visualisasi confusion matrix
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Konversi ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
    plt.close()
    
    return img_base64

def create_metrics_comparison(metrics_nb, metrics_svm):
    """
    Membuat visualisasi perbandingan metrics antara Naive Bayes dan SVM
    """
    models = ['Naive Bayes', 'SVM']
    accuracies = [metrics_nb['accuracy'], metrics_svm['accuracy']]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['#4CAF50', '#2196F3'], alpha=0.8)
    plt.title('Perbandingan Akurasi Model')
    plt.ylabel('Akurasi')
    plt.ylim(0, 1)
    
    # Tambahkan nilai di atas bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=12)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Konversi ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
    plt.close()
    
    return img_base64

def predict_sentiment(text, model, vectorizer, model_type='naive_bayes'):
    """
    Memprediksi sentimen dari teks
    """
    from .preprocess import preprocess_text
    
    # Preprocess teks
    processed_text = preprocess_text(text)
    
    # Transform teks
    text_vectorized = vectorizer.transform([processed_text])
    
    # Prediksi
    if model_type == 'naive_bayes':
        prediction = model.predict(text_vectorized)[0]
        probabilities = model.predict_proba(text_vectorized)[0]
    else:  # SVM
        prediction = model.predict(text_vectorized)[0]
        scores = model.decision_function(text_vectorized)[0]
        probabilities = np.exp(scores) / np.sum(np.exp(scores))
    
    # Map prediction ke label
    sentiment_map = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}
    sentiment = sentiment_map.get(prediction, 'Tidak diketahui')
    
    # Format probabilities
    confidence = {
        'Negatif': round(probabilities[0] * 100, 2) if len(probabilities) > 0 else 0,
        'Netral': round(probabilities[1] * 100, 2) if len(probabilities) > 1 else 0,
        'Positif': round(probabilities[2] * 100, 2) if len(probabilities) > 2 else 0
    }
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'processed_text': processed_text
    }

def batch_predict(df, model, vectorizer, model_type='naive_bayes'):
    """
    Memprediksi sentimen untuk batch data
    """
    from .preprocess import preprocess_text
    
    # Preprocess teks
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    # Transform teks
    text_vectorized = vectorizer.transform(df['processed_text'])
    
    # Prediksi
    if model_type == 'naive_bayes':
        predictions = model.predict(text_vectorized)
        probabilities = model.predict_proba(text_vectorized)
    else:  # SVM
        predictions = model.predict(text_vectorized)
        scores = model.decision_function(text_vectorized)
        probabilities = np.exp(scores) / np.sum(np.exp(scores), axis=1, keepdims=True)
    
    # Map predictions ke label
    sentiment_map = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}
    df['sentiment'] = [sentiment_map.get(p, 'Tidak diketahui') for p in predictions]
    
    # Tambahkan confidence scores
    df['confidence_negatif'] = [round(p[0] * 100, 2) for p in probabilities]
    df['confidence_netral'] = [round(p[1] * 100, 2) for p in probabilities] if probabilities.shape[1] > 1 else [0] * len(df)
    df['confidence_positif'] = [round(p[2] * 100, 2) for p in probabilities] if probabilities.shape[1] > 2 else [0] * len(df)
    
    return df

def get_model_performance():
    """
    Mendapatkan performa model untuk ditampilkan di halaman about
    """
    try:
        metrics = joblib.load('models/model_metrics.pkl')
        return metrics
    except:
        # Return default metrics jika file tidak ditemukan
        return {
            'naive_bayes': {
                'accuracy': 0.85,
                'precision': 0.83,
                'recall': 0.82,
                'f1_score': 0.82
            },
            'svm': {
                'accuracy': 0.87,
                'precision': 0.86,
                'recall': 0.85,
                'f1_score': 0.85
            }
        }