from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib
import os
from utils.preprocess import preprocess_text
from utils.visualization_utils import create_visualizations
from utils.model_utils import load_models, predict_sentiment, batch_predict, get_model_performance
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data/uploaded'
app.config['PROCESSED_FOLDER'] = 'data/processed'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Memuat model dan vectorizer
nb_model, svm_model, vectorizer = load_models()

# Route untuk halaman beranda
@app.route('/')
def index():
    return render_template('index.html')

# Route untuk halaman analisis sentimen
@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

# Route untuk API analisis teks
@app.route('/analyze', methods=['POST'])
def analyze_text():
    if request.method == 'POST':
        data = request.get_json()
        text = data.get('text', '')
        model_type = data.get('model', 'naive_bayes')
        
        if not text:
            return jsonify({'error': 'Teks tidak boleh kosong'})
        
        # Pilih model berdasarkan pilihan
        if model_type == 'naive_bayes' and nb_model:
            model = nb_model
        elif model_type == 'svm' and svm_model:
            model = svm_model
        else:
            return jsonify({'error': 'Model tidak valid'})
        
        # Prediksi sentimen
        result = predict_sentiment(text, model, vectorizer, model_type)
        
        return jsonify({
            'sentiment': result['sentiment'],
            'confidence': result['confidence'],
            'processed_text': result['processed_text']
        })

# Route untuk halaman unggah dataset
@app.route('/upload')
def upload():
    return render_template('upload.html')

# Route untuk memproses dataset yang diunggah
@app.route('/process_dataset', methods=['POST'])
def process_dataset():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'})
    
    file = request.files['file']
    model_type = request.form.get('model', 'naive_bayes')
    
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'})
    
    if file and file.filename.endswith('.csv'):
        try:
            # Baca file CSV
            df = pd.read_csv(file)
            
            # Pastikan ada kolom teks
            if 'text' not in df.columns:
                return jsonify({'error': 'File CSV harus memiliki kolom "text"'})
            
            # Pilih model berdasarkan pilihan
            if model_type == 'naive_bayes' and nb_model:
                model = nb_model
            elif model_type == 'svm' and svm_model:
                model = svm_model
            else:
                return jsonify({'error': 'Model tidak valid'})
            
            # Prediksi batch
            df = batch_predict(df, model, vectorizer, model_type)
            
            # Simpan hasil
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"hasil_analisis_{model_type}_{timestamp}.csv"
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            df.to_csv(output_path, index=False)
            
            # Simpan processed data
            processed_filename = f"processed_data_{timestamp}.csv"
            processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
            df.to_csv(processed_path, index=False)
            
            # Hitung distribusi sentimen
            sentiment_counts = df['sentiment'].value_counts().to_dict()
            
            return jsonify({
                'success': True,
                'filename': output_filename,
                'sentiment_distribution': sentiment_counts,
                'total_data': len(df)
            })
            
        except Exception as e:
            return jsonify({'error': f'Error processing file: {str(e)}'})
    
    return jsonify({'error': 'Format file tidak didukung. Harus CSV'})

# Route untuk mengunduh hasil analisis
@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(
            os.path.join(app.config['UPLOAD_FOLDER'], filename),
            as_attachment=True,
            download_name=filename
        )
    except FileNotFoundError:
        return jsonify({'error': 'File tidak ditemukan'})

# Route untuk halaman visualisasi
@app.route('/visualization')
def visualization():
    return render_template('visualization.html')

# Route untuk menghasilkan visualisasi
@app.route('/generate_visualization', methods=['POST'])
def generate_visualization():
    data = request.get_json()
    chart_type = data.get('chart_type', 'pie')
    
    # Buat visualisasi
    img_data = create_visualizations(chart_type)
    
    return jsonify({'image': img_data})

# Route untuk halaman tentang
@app.route('/about')
def about():
    performance = get_model_performance()
    return render_template('about.html', performance=performance)

# Error handler
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Pastikan folder yang diperlukan ada
    os.makedirs('data/uploaded', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('utils', exist_ok=True)
    
    # Jalankan aplikasi
    app.run(debug=True, host='0.0.0.0', port=5000)