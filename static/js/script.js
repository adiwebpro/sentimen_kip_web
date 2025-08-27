// Fungsi untuk analisis sentimen
function analyzeSentiment() {
    const text = document.getElementById('textInput').value;
    const modelType = document.querySelector('input[name="modelType"]:checked').value;
    const resultDiv = document.getElementById('result');
    const loadingDiv = document.getElementById('loading');
    
    if (!text.trim()) {
        alert('Masukkan teks untuk dianalisis');
        return;
    }
    
    // Tampilkan loading
    loadingDiv.style.display = 'block';
    resultDiv.style.display = 'none';
    
    // Kirim request ke server
    fetch('/analyze', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            text: text,
            model: modelType
        })
    })
    .then(response => response.json())
    .then(data => {
        // Sembunyikan loading
        loadingDiv.style.display = 'none';
        
        if (data.error) {
            resultDiv.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
            resultDiv.style.display = 'block';
            return;
        }
        
        // Tampilkan hasil
        let sentimentClass = '';
        switch(data.sentiment) {
            case 'Positif':
                sentimentClass = 'sentiment-positive';
                break;
            case 'Netral':
                sentimentClass = 'sentiment-neutral';
                break;
            case 'Negatif':
                sentimentClass = 'sentiment-negative';
                break;
        }
        
        const resultHTML = `
            <div class="${sentimentClass} sentiment-result">
                <h3>Hasil Analisis Sentimen</h3>
                <p class="display-4">${data.sentiment}</p>
                <p>Menggunakan model: <strong>${modelType === 'naive_bayes' ? 'Naive Bayes' : 'SVM'}</strong></p>
                
                <h4>Tingkat Kepercayaan:</h4>
                <div class="mb-3">
                    <div class="d-flex justify-content-between mb-1">
                        <span>Negatif</span>
                        <span>${data.confidence.Negatif}%</span>
                    </div>
                    <div class="progress" style="height: 20px;">
                        <div class="progress-bar bg-danger" role="progressbar" 
                             style="width: ${data.confidence.Negatif}%" 
                             aria-valuenow="${data.confidence.Negatif}" 
                             aria-valuemin="0" 
                             aria-valuemax="100">
                        </div>
                    </div>
                </div>
                
                <div class="mb-3">
                    <div class="d-flex justify-content-between mb-1">
                        <span>Netral</span>
                        <span>${data.confidence.Netral}%</span>
                    </div>
                    <div class="progress" style="height: 20px;">
                        <div class="progress-bar bg-warning" role="progressbar" 
                             style="width: ${data.confidence.Netral}%" 
                             aria-valuenow="${data.confidence.Netral}" 
                             aria-valuemin="0" 
                             aria-valuemax="100">
                        </div>
                    </div>
                </div>
                
                <div class="mb-3">
                    <div class="d-flex justify-content-between mb-1">
                        <span>Positif</span>
                        <span>${data.confidence.Positif}%</span>
                    </div>
                    <div class="progress" style="height: 20px;">
                        <div class="progress-bar bg-success" role="progressbar" 
                             style="width: ${data.confidence.Positif}%" 
                             aria-valuenow="${data.confidence.Positif}" 
                             aria-valuemin="0" 
                             aria-valuemax="100">
                        </div>
                    </div>
                </div>
                
                <details>
                    <summary>Teks yang Diproses</summary>
                    <p class="mt-2"><em>${data.processed_text}</em></p>
                </details>
            </div>
        `;
        
        resultDiv.innerHTML = resultHTML;
        resultDiv.style.display = 'block';
    })
    .catch(error => {
        console.error('Error:', error);
        loadingDiv.style.display = 'none';
        resultDiv.innerHTML = `<div class="alert alert-danger">Terjadi kesalahan saat menganalisis teks</div>`;
        resultDiv.style.display = 'block';
    });
}

// Fungsi untuk upload dan proses dataset
function uploadDataset() {
    const fileInput = document.getElementById('fileInput');
    const modelType = document.querySelector('input[name="batchModelType"]:checked').value;
    const resultDiv = document.getElementById('uploadResult');
    const loadingDiv = document.getElementById('uploadLoading');
    
    if (!fileInput.files.length) {
        alert('Pilih file CSV terlebih dahulu');
        return;
    }
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('model', modelType);
    
    // Tampilkan loading
    loadingDiv.style.display = 'block';
    resultDiv.style.display = 'none';
    
    // Kirim request ke server
    fetch('/process_dataset', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        // Sembunyikan loading
        loadingDiv.style.display = 'none';
        
        if (data.error) {
            resultDiv.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
            resultDiv.style.display = 'block';
            return;
        }
        
        // Tampilkan hasil
        let distributionHTML = '';
        for (const [sentiment, count] of Object.entries(data.sentiment_distribution)) {
            distributionHTML += `<li class="list-group-item d-flex justify-content-between align-items-center">
                ${sentiment}
                <span class="badge bg-primary rounded-pill">${count}</span>
            </li>`;
        }
        
        const resultHTML = `
            <div class="alert alert-success">
                <h4>Analisis Selesai!</h4>
                <p>Total data yang dianalisis: <strong>${data.total_data}</strong></p>
                <p>Menggunakan model: <strong>${modelType === 'naive_bayes' ? 'Naive Bayes' : 'SVM'}</strong></p>
                
                <h5>Distribusi Sentimen:</h5>
                <ul class="list-group mt-3">
                    ${distributionHTML}
                </ul>
                
                <div class="mt-3">
                    <a href="/download/${data.filename}" class="btn btn-success">
                        <i class="bi bi-download"></i> Download Hasil Analisis
                    </a>
                </div>
            </div>
        `;
        
        resultDiv.innerHTML = resultHTML;
        resultDiv.style.display = 'block';
    })
    .catch(error => {
        console.error('Error:', error);
        loadingDiv.style.display = 'none';
        resultDiv.innerHTML = `<div class="alert alert-danger">Terjadi kesalahan saat memproses file</div>`;
        resultDiv.style.display = 'block';
    });
}

// Fungsi untuk generate visualisasi
function generateVisualization() {
    const chartType = document.getElementById('chartType').value;
    const visualizationDiv = document.getElementById('visualization');
    const loadingDiv = document.getElementById('vizLoading');
    
    // Tampilkan loading
    loadingDiv.style.display = 'block';
    visualizationDiv.style.display = 'none';
    
    // Kirim request ke server
    fetch('/generate_visualization', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            chart_type: chartType
        })
    })
    .then(response => response.json())
    .then(data => {
        // Sembunyikan loading
        loadingDiv.style.display = 'none';
        
        // Tampilkan visualisasi
        visualizationDiv.innerHTML = `<img src="data:image/png;base64,${data.image}" class="img-fluid" alt="Visualisasi Data">`;
        visualizationDiv.style.display = 'block';
    })
    .catch(error => {
        console.error('Error:', error);
        loadingDiv.style.display = 'none';
        visualizationDiv.innerHTML = `<div class="alert alert-danger">Terjadi kesalahan saat membuat visualisasi</div>`;
        visualizationDiv.style.display = 'block';
    });
}

// Event listeners
document.addEventListener('DOMContentLoaded', function() {
    // Analisis sentimen
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', analyzeSentiment);
    }
    
    // Upload dataset
    const uploadBtn = document.getElementById('uploadBtn');
    if (uploadBtn) {
        uploadBtn.addEventListener('click', uploadDataset);
    }
    
    // Generate visualization
    const generateVizBtn = document.getElementById('generateVizBtn');
    if (generateVizBtn) {
        generateVizBtn.addEventListener('click', generateVisualization);
    }
    
    // Drag and drop untuk upload
    const dropArea = document.getElementById('dropArea');
    if (dropArea) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropArea.addEventListener(eventName, preventDefaults, false);
        });
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        ['dragenter', 'dragover'].forEach(eventName => {
            dropArea.addEventListener(eventName, highlight, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            dropArea.addEventListener(eventName, unhighlight, false);
        });
        
        function highlight() {
            dropArea.classList.add('dragover');
        }
        
        function unhighlight() {
            dropArea.classList.remove('dragover');
        }
        
        dropArea.addEventListener('drop', handleDrop, false);
        
        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            document.getElementById('fileInput').files = files;
            
            // Tampilkan nama file
            if (files.length > 0) {
                document.getElementById('fileName').textContent = files[0].name;
            }
        }
    }
    
    // Trigger generate visualization on page load
    if (generateVizBtn) {
        generateVisualization();
    }
});