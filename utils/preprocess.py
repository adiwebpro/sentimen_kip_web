import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download NLTK data (jika belum ada)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Inisialisasi stemmer dan stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('indonesian'))

# Tambahkan stopwords khusus jika diperlukan
additional_stopwords = {'yg', 'dg', 'rt', 'dgn', 'ny', 'd', 'klo', 'kalo', 'amp', 'biar', 
                       'bikin', 'bilang', 'gak', 'ga', 'krn', 'nya', 'nih', 'sih', 'si', 
                       'tau', 'tdk', 'tuh', 'utk', 'ya', 'tp', 'gw', 'sm', 'smp', 'dl', 
                       'dr', 'dsb', 'dst', 'dll', 'aja', 'aj', 'sdh', 'udh', 'udah', 'g'}
stop_words.update(additional_stopwords)

def preprocess_text(text):
    """
    Melakukan pra-pemrosesan teks:
    1. Mengubah ke huruf kecil
    2. Menghapus karakter khusus, angka, dan URL
    3. Tokenisasi
    4. Menghapus stopwords
    5. Stemming
    """
    if not isinstance(text, str):
        return ""
    
    # Mengubah ke huruf kecil
    text = text.lower()
    
    # Menghapus URL
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Menghapus mention dan hashtag
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Menghapus karakter khusus, angka, dan extra spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenisasi
    tokens = word_tokenize(text)
    
    # Menghapus stopwords dan stemming
    filtered_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    
    # Menggabungkan tokens kembali menjadi teks
    return ' '.join(filtered_tokens)