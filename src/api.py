"""
FastAPI Web API for Hate Speech Detection
Provides REST endpoints for predictions, batch processing, and statistics
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import csv
from datetime import datetime
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from preprocessor import TextPreprocessor
from model import HateSpeechDetectionModel
from database import DatabaseManager
from pydantic import BaseModel


# ====== PYDANTIC MODELS ======

class TextAnalysisRequest(BaseModel):
    """Request model for text analysis"""
    text: str
    model_type: str = 'naive_bayes'


class AnalysisResponse(BaseModel):
    """Response model for analysis result"""
    text: str
    prediction: int
    prediction_label: str
    confidence: float
    timestamp: str
    processed_text: str


class BatchAnalysisRequest(BaseModel):
    """Request model for batch analysis"""
    texts: list


class BatchAnalysisResponse(BaseModel):
    """Response model for batch analysis"""
    total: int
    hate_speech: int
    clean_text: int
    results: list


class StatisticsResponse(BaseModel):
    """Response model for statistics"""
    total_analyzed: int
    hate_detected: int
    clean_text: int
    hate_percentage: float
    clean_percentage: float
    avg_confidence: float


# ====== INITIALIZATION ======

app = FastAPI(
    title="Hate Speech Detection API",
    description="REST API for detecting hate speech in text",
    version="2.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
preprocessor = TextPreprocessor()
model = HateSpeechDetectionModel(model_type='naive_bayes', vectorizer_type='tfidf')
db = DatabaseManager('api_database.db')

# Load model
model_path = "models/hate_speech_model.joblib"
if os.path.exists(model_path):
    model.load_model(model_path)
else:
    # Train default model
    texts = [
        "I love this product", "Great service", "You're stupid", "I hate you",
        "Nice day", "Go kill yourself", "Have a good day", "You're disgusting"
    ]
    labels = [0, 0, 1, 1, 0, 1, 0, 1]
    model.train(texts, labels)
    os.makedirs("models", exist_ok=True)
    model.save_model(model_path)


# ====== ROOT ENDPOINTS ======

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "Hate Speech Detection API v2.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model.is_trained
    }


# ====== ANALYSIS ENDPOINTS ======

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_text(request: TextAnalysisRequest):
    """
    Analyze a single text for hate speech
    
    Args:
        request: TextAnalysisRequest with text to analyze
        
    Returns:
        AnalysisResponse with prediction and confidence
    """
    try:
        if not model.is_trained:
            raise HTTPException(status_code=500, detail="Model not trained")
        
        if not request.text or len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Preprocess
        processed_text = preprocessor.preprocess_string(request.text)
        
        # Predict
        prediction, confidence = model.predict(processed_text)
        
        # Create response
        response = AnalysisResponse(
            text=request.text,
            prediction=prediction,
            prediction_label="HATE SPEECH" if prediction == 1 else "CLEAN TEXT",
            confidence=confidence,
            timestamp=datetime.now().isoformat(),
            processed_text=processed_text
        )
        
        # Store in database
        db.add_analysis(request.text, prediction, confidence, processed_text)
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-analyze", response_model=BatchAnalysisResponse)
async def batch_analyze(request: BatchAnalysisRequest):
    """
    Analyze multiple texts in batch
    
    Args:
        request: BatchAnalysisRequest with list of texts
        
    Returns:
        BatchAnalysisResponse with results and statistics
    """
    try:
        if not model.is_trained:
            raise HTTPException(status_code=500, detail="Model not trained")
        
        if not request.texts or len(request.texts) == 0:
            raise HTTPException(status_code=400, detail="Texts list cannot be empty")
        
        results = []
        hate_count = 0
        clean_count = 0
        
        for text in request.texts:
            if not text or len(text.strip()) == 0:
                continue
            
            processed_text = preprocessor.preprocess_string(text)
            prediction, confidence = model.predict(processed_text)
            
            if prediction == 1:
                hate_count += 1
            else:
                clean_count += 1
            
            results.append({
                "text": text,
                "prediction": prediction,
                "prediction_label": "HATE SPEECH" if prediction == 1 else "CLEAN TEXT",
                "confidence": float(confidence)
            })
            
            # Store in database
            db.add_analysis(text, prediction, confidence, processed_text)
        
        return BatchAnalysisResponse(
            total=len(results),
            hate_speech=hate_count,
            clean_text=clean_count,
            results=results
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-analyze-file")
async def batch_analyze_file(file: UploadFile = File(...)):
    """
    Analyze texts from uploaded CSV file
    
    Args:
        file: CSV file with texts (one per line)
        
    Returns:
        JSON with results and statistics
    """
    try:
        if not model.is_trained:
            raise HTTPException(status_code=500, detail="Model not trained")
        
        contents = await file.read()
        lines = contents.decode('utf-8').split('\n')
        
        results = []
        hate_count = 0
        clean_count = 0
        
        for line in lines:
            if not line.strip():
                continue
            
            processed_text = preprocessor.preprocess_string(line)
            prediction, confidence = model.predict(processed_text)
            
            if prediction == 1:
                hate_count += 1
            else:
                clean_count += 1
            
            results.append({
                "text": line,
                "prediction": prediction,
                "prediction_label": "HATE SPEECH" if prediction == 1 else "CLEAN TEXT",
                "confidence": float(confidence)
            })
            
            db.add_analysis(line, prediction, confidence, processed_text)
        
        return {
            "total": len(results),
            "hate_speech": hate_count,
            "clean_text": clean_count,
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== STATISTICS ENDPOINTS ======

@app.get("/statistics", response_model=StatisticsResponse)
async def get_statistics():
    """Get overall statistics"""
    try:
        stats = db.get_overall_statistics()
        
        total = stats['total_analyzed'] or 0
        hate = stats['hate_detected'] or 0
        clean = stats['clean_text'] or 0
        
        return StatisticsResponse(
            total_analyzed=total,
            hate_detected=hate,
            clean_text=clean,
            hate_percentage=(hate / total * 100) if total > 0 else 0,
            clean_percentage=(clean / total * 100) if total > 0 else 0,
            avg_confidence=stats['avg_confidence'] or 0
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/statistics/{date}")
async def get_daily_statistics(date: str):
    """Get statistics for specific date (YYYY-MM-DD)"""
    try:
        stats = db.get_statistics(date)
        return {"date": date, "statistics": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
async def get_history(limit: int = 100):
    """Get analysis history"""
    try:
        analyses = db.get_all_analyses(limit=limit)
        return {
            "total": len(analyses),
            "analyses": [dict(row) for row in analyses]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/hate-speech")
async def get_hate_speeches():
    """Get all hate speech detections"""
    try:
        analyses = db.get_hate_speech_analyses()
        return {
            "total": len(analyses),
            "analyses": [dict(row) for row in analyses]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== SEARCH ENDPOINTS ======

@app.get("/search")
async def search(keyword: str):
    """Search analysis history"""
    try:
        if not keyword or len(keyword.strip()) == 0:
            raise HTTPException(status_code=400, detail="Keyword cannot be empty")
        
        results = db.search_analyses(keyword)
        return {
            "keyword": keyword,
            "total": len(results),
            "results": [dict(row) for row in results]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== MODEL ENDPOINTS ======

@app.get("/model/info")
async def get_model_info():
    """Get model information"""
    return {
        "model_type": model.model_type,
        "vectorizer_type": model.vectorizer_type,
        "is_trained": model.is_trained,
        "model_path": "models/hate_speech_model.joblib"
    }


@app.post("/model/reload")
async def reload_model():
    """Reload model from disk"""
    try:
        model_path = "models/hate_speech_model.joblib"
        if os.path.exists(model_path):
            model.load_model(model_path)
            return {"status": "success", "message": "Model reloaded"}
        else:
            raise HTTPException(status_code=404, detail="Model file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== DATABASE ENDPOINTS ======

@app.get("/database/info")
async def get_database_info():
    """Get database information"""
    try:
        info = db.get_database_info()
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/database/cleanup")
async def cleanup_database(days: int = 90):
    """Delete old data from database"""
    try:
        deleted = db.cleanup_old_data(days)
        return {"status": "success", "deleted_records": deleted}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== EXPORT ENDPOINTS ======

@app.get("/export/csv")
async def export_csv():
    """Export analysis history to CSV"""
    try:
        output_path = f"export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        db.export_to_csv(output_path)
        return FileResponse(output_path, media_type="text/csv", filename=output_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ====== ERROR HANDLERS ======

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
