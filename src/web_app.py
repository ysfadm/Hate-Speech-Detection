"""
Flask Web Interface for Hate Speech Detection
Provides user-friendly web application for desktop and mobile access
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import sys
import os
from datetime import datetime
import json
import io

sys.path.insert(0, os.path.dirname(__file__))

from preprocessor import TextPreprocessor
from model import HateSpeechDetectionModel
from export_manager import ExportManager
from analytics import AnalyticsManager
from database import DatabaseManager


# Get the template and static folders
template_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'templates')
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
CORS(app)

# Initialize components
preprocessor = TextPreprocessor()
model = HateSpeechDetectionModel(model_type='naive_bayes', vectorizer_type='tfidf')
export_manager = ExportManager('exports')
analytics_manager = AnalyticsManager('analytics')
db = DatabaseManager('web_database.db')

# Load model
model_path = "models/hate_speech_model.joblib"
if os.path.exists(model_path):
    model.load_model(model_path)
else:
    # Train default model
    texts = [
        "I love this", "Great!", "You're stupid", "I hate you",
        "Nice day", "Die", "Good morning", "You're awful"
    ]
    labels = [0, 0, 1, 1, 0, 1, 0, 1]
    model.train(texts, labels)
    os.makedirs("models", exist_ok=True)
    model.save_model(model_path)


# ====== ROUTES ======

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Analyze text"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        # Preprocess
        processed = preprocessor.preprocess_string(text)
        
        # Predict
        prediction, confidence = model.predict(processed)
        
        # Store in database
        db.add_analysis(text, prediction, confidence, processed)
        
        return jsonify({
            'text': text,
            'prediction': 'HATE SPEECH' if prediction == 1 else 'CLEAN TEXT',
            'prediction_value': prediction,
            'confidence': float(confidence),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch-analyze', methods=['POST'])
def batch_analyze():
    """Analyze multiple texts"""
    try:
        data = request.get_json()
        texts = data.get('texts', [])
        
        if not texts:
            return jsonify({'error': 'Texts list cannot be empty'}), 400
        
        results = []
        hate_count = 0
        clean_count = 0
        
        for text in texts:
            if not text.strip():
                continue
            
            processed = preprocessor.preprocess_string(text)
            prediction, confidence = model.predict(processed)
            
            if prediction == 1:
                hate_count += 1
            else:
                clean_count += 1
            
            results.append({
                'text': text,
                'prediction': 'HATE SPEECH' if prediction == 1 else 'CLEAN TEXT',
                'confidence': float(confidence)
            })
            
            db.add_analysis(text, prediction, confidence, processed)
        
        return jsonify({
            'total': len(results),
            'hate_speech': hate_count,
            'clean_text': clean_count,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/statistics', methods=['GET'])
def statistics():
    """Get statistics"""
    try:
        stats = db.get_overall_statistics()
        
        total = stats['total_analyzed'] or 0
        hate = stats['hate_detected'] or 0
        clean = stats['clean_text'] or 0
        
        return jsonify({
            'total_analyzed': total,
            'hate_detected': hate,
            'clean_text': clean,
            'hate_percentage': (hate / total * 100) if total > 0 else 0,
            'clean_percentage': (clean / total * 100) if total > 0 else 0,
            'avg_confidence': float(stats['avg_confidence']) if stats['avg_confidence'] else 0
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def history():
    """Get analysis history"""
    try:
        limit = request.args.get('limit', 100, type=int)
        analyses = db.get_all_analyses(limit=limit)
        
        # Convert sqlite3.Row to dict
        results = []
        for row in analyses:
            results.append({
                'id': row[0],
                'timestamp': row[1],
                'text': row[2],
                'prediction': row[3],
                'confidence': row[4],
                'processed_text': row[5],
                'model_type': row[6]
            })
        
        return jsonify({
            'total': len(results),
            'analyses': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/search', methods=['GET'])
def search():
    """Search history"""
    try:
        keyword = request.args.get('q', '').strip()
        
        if not keyword:
            return jsonify({'error': 'Keyword cannot be empty'}), 400
        
        results_rows = db.search_analyses(keyword)
        
        # Convert sqlite3.Row to dict
        results = []
        for row in results_rows:
            results.append({
                'id': row[0],
                'timestamp': row[1],
                'text': row[2],
                'prediction': row[3],
                'confidence': row[4],
                'processed_text': row[5],
                'model_type': row[6]
            })
        
        return jsonify({
            'keyword': keyword,
            'total': len(results),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export/<format_type>', methods=['GET'])
def export(format_type):
    """Export data"""
    try:
        analyses_rows = db.get_all_analyses()
        
        # Convert sqlite3.Row to dict
        results = []
        for row in analyses_rows:
            results.append({
                'id': row[0],
                'timestamp': row[1],
                'text': row[2],
                'prediction': row[3],
                'confidence': row[4],
                'processed_text': row[5],
                'model_type': row[6]
            })
        
        if format_type == 'csv':
            path = export_manager.export_to_csv(results)
        elif format_type == 'json':
            path = export_manager.export_to_json(results)
        elif format_type == 'excel':
            path = export_manager.export_to_excel(results)
        elif format_type == 'pdf':
            path = export_manager.export_to_pdf(results)
        else:
            return jsonify({'error': 'Invalid format'}), 400
        
        return send_file(path, as_attachment=True)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    """Clear all analysis history"""
    try:
        db.clear_analyses()
        return jsonify({
            'message': 'Analysis history cleared successfully!',
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model.is_trained
    })


@app.errorhandler(404)
def not_found(error):
    """404 handler"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    """500 handler"""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
