# Hate Speech Detection System v2.0

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Active](https://img.shields.io/badge/status-active-success.svg)]()

Professional machine learning application for detecting hate speech in text using Python NLP techniques.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Docker Deployment](#docker-deployment)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)

---

## ✨ Features

### Tier 1: Core Features ✅

- ✓ **Real-time Analysis** - Instant text classification
- ✓ **Professional GUI** - Clean Tkinter interface
- ✓ **Theme Support** - Dark/Light theme
- ✓ **Multi-language** - English/Turkish support
- ✓ **Analysis History** - Track previous analyses
- ✓ **Export** - CSV, Excel, JSON, PDF formats

### Tier 2: Professional Features ✅

- ✓ **Web Interface** - Flask at http://localhost:5000
- ✓ **REST API** - FastAPI at http://localhost:8000
- ✓ **Database** - SQLite integration
- ✓ **Statistics** - Detailed analysis reports
- ✓ **Search & Filter** - History search functionality

### Tier 3: Enterprise Deployment ✅

- ✓ **Docker Support** - Container deployment
- ✓ **API Documentation** - Swagger UI
- ✓ **Batch Processing** - CSV file handling
- ✓ **Model Training** - Train custom models
- ✓ **Thread-Safe Database** - Multi-threaded access

---

## 🔧 Technical Stack

### Required Technologies

- **NLTK** - Text preprocessing, tokenization, stemming
- **scikit-learn** - ML algorithms and vectorization
- **Flask & FastAPI** - Web frameworks
- **SQLite** - Database
- **Tkinter** - Desktop GUI
- **Docker** - Containerization

### Project Structure

```
Hate-Speech-Detection/
├── src/
│   ├── main.py              # Desktop application entry
│   ├── web_app.py           # Flask web interface
│   ├── api.py               # FastAPI REST endpoints
│   ├── model.py             # ML models
│   ├── database.py          # SQLite database (thread-safe)
│   ├── preprocessor.py      # Text preprocessing
│   ├── config.py            # Settings & themes
│   ├── export_manager.py    # Multi-format export
│   ├── analytics.py         # Matplotlib charts
│   └── gui_v2.py            # Enhanced GUI
├── templates/               # HTML templates
├── static/                  # CSS/JS files
├── models/                  # Trained models
├── Dockerfile               # Container configuration
├── docker-compose.yml       # Multi-container setup
├── requirements.txt         # Python dependencies
├── launcher.py              # Interactive launcher
└── test_threading.py        # Database threading test
```

---

## 📦 Installation

### System Requirements

- **Operating System**: Windows, macOS, Linux
- **Python**: 3.7+
- **RAM**: Minimum 2GB (4GB recommended)
- **Disk Space**: 500MB

### Installation Steps

#### 1. Verify Python Installation

```bash
python --version
pip --version
```

Python 3.7+ required. Download from: https://www.python.org/

#### 2. Navigate to Project Directory

```bash
cd "Hate-Speech-Detection"
```

#### 3. Create Virtual Environment (Recommended)

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

#### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 5. Download NLTK Data

```bash
python -m nltk.downloader punkt_tab stopwords averaged_perceptron_tagger
```

---

## 🚀 Quick Start

### Option 1: Interactive Launcher (Recommended)

```bash
python launcher.py
```

Choose from menu:

1. **Desktop GUI** - Tkinter application
2. **Web Interface** - Flask web UI
3. **REST API** - FastAPI server
4. **Docker** - Container deployment
5. **All Services** - Run all simultaneously

### Option 2: Direct Launch

**Desktop GUI:**

```bash
python main.py
```

**Web Interface:**

```bash
python src/web_app.py
# Opens at http://localhost:5000
```

**REST API:**

```bash
python -m uvicorn src.api:app --reload
# Opens at http://localhost:8000/docs
```

---

## 📖 Usage Guide

### Desktop GUI Application

#### Analysis Tab

- Enter or paste text
- Get instant classification
- View confidence score
- **Shortcuts:** Ctrl+A analyze, Ctrl+C clear

#### Analysis History

- Browse all previous analyses
- Search by keyword
- Filter by confidence score
- Filter by date range

#### Statistics & Charts

- Real-time histogram
- Classification pie chart
- Model performance metrics
- Time series analysis

#### Export

- **CSV** - Spreadsheet applications
- **Excel** - Formatted XLSX
- **JSON** - API integration
- **PDF** - Professional report

#### Settings

- **Theme**: Dark/Light
- **Language**: English/Turkish
- **Font**: 8-14pt
- **Model**: Naive Bayes/SVM/Random Forest

### Web Interface (Flask)

**Start:**

```bash
python src/web_app.py
```

**URL:** http://localhost:5000

**Features:**

- Responsive mobile design
- Real-time analysis
- History browsing
- Statistics dashboard
- Bulk analysis upload

### REST API (FastAPI)

**Start:**

```bash
python -m uvicorn src.api:app --reload
```

**API Documentation:** http://localhost:8000/docs

#### API Endpoints

**Analyze Text:**

```bash
POST /analyze
Content-Type: application/json

{
  "text": "Text to analyze",
  "model_type": "naive_bayes"
}

Response:
{
  "text": "...",
  "prediction": 0,
  "confidence": 0.95,
  "label": "CLEAN TEXT"
}
```

**Get History:**

```bash
GET /api/history?limit=50
```

**Get Statistics:**

```bash
GET /api/statistics
```

**Batch Analysis:**

```bash
POST /batch-analyze
{
  "texts": ["Text 1", "Text 2", "Text 3"]
}
```

**Model Info:**

```bash
GET /api/models
```

**Database Info:**

```bash
GET /api/db-info
```

#### Python Usage Example

```python
from src.preprocessor import TextPreprocessor
from src.model import HateSpeechDetectionModel

# Initialize components
preprocessor = TextPreprocessor()
model = HateSpeechDetectionModel()

# Load trained model
model.load_model('models/hate_speech_model.joblib')

# Analyze text
text = "You should go back to your country"
processed_text = preprocessor.preprocess_string(text)
prediction, confidence = model.predict(processed_text)

# Display results
if prediction == 1:
    print(f"⚠️ HATE SPEECH DETECTED")
    print(f"Confidence: {confidence*100:.2f}%")
else:
    print(f"✓ CLEAN TEXT")
    print(f"Confidence: {confidence*100:.2f}%")
```

#### CSV File Processing

```python
import pandas as pd
from src.preprocessor import TextPreprocessor
from src.model import HateSpeechDetectionModel

# Load components
preprocessor = TextPreprocessor()
model = HateSpeechDetectionModel()
model.load_model('models/hate_speech_model.joblib')

# Read CSV file
df = pd.read_csv('data/texts.csv')

# Process each text
results = []
for idx, row in df.iterrows():
    text = row['text']
    processed = preprocessor.preprocess_string(text)
    prediction, confidence = model.predict(processed)

    results.append({
        'original_text': text,
        'prediction': 'HATE' if prediction == 1 else 'CLEAN',
        'confidence': confidence
    })

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv('analysis_results.csv', index=False)

print(f"Total analyzed: {len(results_df)}")
print(f"Hate speech: {(results_df['prediction'] == 'HATE').sum()}")
print(f"Average confidence: {results_df['confidence'].mean():.2f}")
```

---

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t hate-speech-detector:latest .
```

### Run Container

**Simple:**

```bash
docker run -p 8000:8000 hate-speech-detector:latest
```

**With Volume Mounts:**

```bash
docker run -p 8000:8000 \
  -v $(pwd)/exports:/app/exports \
  -v $(pwd)/models:/app/models \
  hate-speech-detector:latest
```

### Docker Compose

```bash
docker-compose up -d
```

Check logs:

```bash
docker-compose logs -f
```

Stop services:

```bash
docker-compose down
```

**API Access:** http://localhost:8000

---

## 🔍 Troubleshooting

### NLTK Data Error

```
LookupError: Resource punkt not found...
```

**Solution:**

```bash
python -m nltk.downloader punkt_tab stopwords
```

### SQLite Threading Error (FIXED ✓)

Error:

```
SQLite objects created in a thread can only be used in that same thread
```

**Solution Applied:**

- database.py uses thread-local storage (threading.local())
- Each thread gets its own SQLite connection
- check_same_thread=False enables multi-threaded access

Test it:

```bash
python test_threading.py
```

### Port Already in Use

Flask (5000) or API (8000) port errors:

**Solution 1: Use Different Port**

```bash
python src/web_app.py --port 5001
python -m uvicorn src.api:app --port 8001
```

**Solution 2: Kill Existing Process**

```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Linux/Mac
lsof -i :5000
kill -9 <PID>
```

### Import Errors

Missing modules:

```bash
pip install -r requirements.txt --upgrade
```

---

## 📊 Statistics

**Application Size:**

- Source code: 5000+ lines
- Training data: NLTK corpus + custom

**Model Performance:**

- Naive Bayes: ~87% accuracy
- SVM: ~91% accuracy
- Random Forest: ~89% accuracy

**Database:**

- Thread-safe SQLite
- Analysis, Statistics, Session tables
- Automatic cleanup (90 days old data)

---

## 🔐 Security

- **Input Validation**: All inputs sanitized
- **SQL Injection**: Parametrized queries used
- **Thread Safety**: Database ready for multi-threaded access
- **CORS**: Flask/API CORS protected

---

## 📞 Support

For questions or issues:

1. Run `test_threading.py` - Check database status
2. Check launcher logs section
3. Review terminal output - Check for error messages

---

## 📝 License

MIT License - Project can be used freely

---

## ✅ Project Status

**Completion: 100%**

- ✅ All 10 features implemented
- ✅ Tier 1-3 completed
- ✅ Thread-safe database
- ✅ Multi-threaded API
- ✅ Docker ready
- ✅ Documentation complete

**Latest Fix:** SQLite threading error resolved ✓

---

**Updated:** January 2, 2026 | **Version:** 2.0.0
