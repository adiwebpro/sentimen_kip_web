import matplotlib.pyplot as plt
import io
import base64
import numpy as np
from wordcloud import WordCloud
import random

def create_visualizations(chart_type='pie'):
    """
    Membuat visualisasi data untuk ditampilkan di web
    """
    # Data contoh (dalam implementasi nyata, data ini akan berasal dari database atau hasil analisis)
    sentiments = ['Positif', 'Netral', 'Negatif']
    counts = [45, 30, 25]
    colors = ['#4CAF50', '#FFC107', '#F44336']
    
    # Membuat plot berdasarkan tipe chart
    plt.figure(figsize=(10, 6))
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    if chart_type == 'pie':
        plt.pie(counts, labels=sentiments, autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('Distribusi Sentimen KIP Kuliah', fontsize=16, pad=20)
        plt.axis('equal')
    elif chart_type == 'bar':
        bars = plt.bar(sentiments, counts, color=colors, alpha=0.8)
        plt.title('Jumlah Sentimen KIP Kuliah', fontsize=16, pad=20)
        plt.ylabel('Jumlah', fontsize=12)
        plt.xlabel('Sentimen', fontsize=12)
        
        # Tambahkan nilai di atas setiap bar
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{counts[i]}', ha='center', va='bottom', fontsize=12)
        
        plt.grid(axis='y', alpha=0.3)
    elif chart_type == 'wordcloud':
        # Teks contoh untuk wordcloud
        text = """
        KIP Kuliah pendidikan beasiswa mahasiswa Indonesia kuliah 
        pendidikan tinggi bantuan biaya belajar pemerintah prestasi 
        ekonomi kurang mampu perguruan tinggi negeri swasta 
        kemahasiswaan akademik non-akademik semangat belajar 
        masa depan cerah Indonesia maju generasi emas
        """
        
        # Generate wordcloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='viridis',
            max_words=50
        ).generate(text)
        
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Kata-kata Populer dalam Sentimen KIP Kuliah', fontsize=16, pad=20)
    
    # Konversi plot ke format base64 untuk ditampilkan di web
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
    plt.close()
    
    return img_base64

def generate_sample_data():
    """Generate sample data for demonstration"""
    return {
        'sentiments': ['Positif', 'Netral', 'Negatif'],
        'counts': [45, 30, 25],
        'total': 100
    }