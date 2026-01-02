"""
Database Module for persistent storage of analysis history and statistics
Uses SQLite for lightweight, portable storage with thread-safe connections
"""

import sqlite3
import threading
from datetime import datetime
from pathlib import Path


class DatabaseManager:
    """Manages SQLite database for history and statistics storage with thread-safe access"""
    
    def __init__(self, db_path='hate_speech_detector.db'):
        """
        Initialize database manager
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.local = threading.local()
        self.init_database()
    
    def get_connection(self):
        """Get thread-safe database connection using thread-local storage"""
        if not hasattr(self.local, 'conn') or self.local.conn is None:
            self.local.conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=10
            )
            self.local.conn.row_factory = sqlite3.Row
        return self.local.conn
    
    def init_database(self):
        """Initialize database with required tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create analysis table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                text TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                confidence REAL NOT NULL,
                processed_text TEXT,
                model_type TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS statistics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date DATE DEFAULT CURRENT_DATE,
                total_analyzed INTEGER DEFAULT 0,
                hate_detected INTEGER DEFAULT 0,
                clean_text INTEGER DEFAULT 0,
                avg_confidence REAL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT,
                start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                end_time DATETIME,
                total_analyses INTEGER DEFAULT 0,
                notes TEXT
            )
        ''')
        
        conn.commit()
    
    # ====== ANALYSIS OPERATIONS ======
    
    def add_analysis(self, text, prediction, confidence, processed_text=None, model_type='naive_bayes'):
        """
        Add analysis result to database
        
        Args:
            text (str): Original text
            prediction (int): 0 for clean, 1 for hate speech
            confidence (float): Confidence score
            processed_text (str): Preprocessed text
            model_type (str): Type of model used
            
        Returns:
            int: Analysis ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO analyses (text, prediction, confidence, processed_text, model_type)
            VALUES (?, ?, ?, ?, ?)
        ''', (text, prediction, confidence, processed_text, model_type))
        
        conn.commit()
        return cursor.lastrowid
    
    def get_analysis(self, analysis_id):
        """Get specific analysis by ID"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM analyses WHERE id = ?', (analysis_id,))
        return cursor.fetchone()
    
    def get_all_analyses(self, limit=None):
        """Get all analyses"""
        conn = self.get_connection()
        cursor = conn.cursor()
        if limit:
            cursor.execute('SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?', (limit,))
        else:
            cursor.execute('SELECT * FROM analyses ORDER BY created_at DESC')
        return cursor.fetchall()
    
    def get_analyses_by_date(self, date):
        """Get analyses for specific date"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM analyses 
            WHERE DATE(created_at) = DATE(?)
            ORDER BY created_at DESC
        ''', (date,))
        return cursor.fetchall()
    
    def get_hate_speech_analyses(self):
        """Get all hate speech detections"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM analyses WHERE prediction = 1 ORDER BY created_at DESC')
        return cursor.fetchall()
    
    def delete_analysis(self, analysis_id):
        """Delete specific analysis"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM analyses WHERE id = ?', (analysis_id,))
        conn.commit()
    
    def clear_analyses(self):
        """Clear all analyses"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM analyses')
        conn.commit()
    
    # ====== STATISTICS OPERATIONS ======
    
    def update_daily_statistics(self, date=None):
        """Update daily statistics"""
        if date is None:
            date = datetime.now().date()
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Get counts for the day
        cursor.execute('''
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as hate,
                   SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) as clean,
                   AVG(confidence) as avg_conf
            FROM analyses
            WHERE DATE(created_at) = DATE(?)
        ''', (date,))
        
        row = cursor.fetchone()
        total = row['total'] or 0
        hate = row['hate'] or 0
        clean = row['clean'] or 0
        avg_conf = row['avg_conf'] or 0
        
        # Update or insert
        cursor.execute('''
            INSERT OR REPLACE INTO statistics (date, total_analyzed, hate_detected, clean_text, avg_confidence)
            VALUES (?, ?, ?, ?, ?)
        ''', (date, total, hate, clean, avg_conf))
        
        conn.commit()
    
    def get_statistics(self, date=None):
        """Get statistics for specific date"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        if date is None:
            cursor.execute('SELECT * FROM statistics ORDER BY date DESC LIMIT 30')
        else:
            cursor.execute('SELECT * FROM statistics WHERE date = ?', (date,))
        
        return cursor.fetchall()
    
    def get_overall_statistics(self):
        """Get overall statistics across all time"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT 
                COUNT(*) as total_analyzed,
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as hate_detected,
                SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) as clean_text,
                AVG(confidence) as avg_confidence,
                MIN(created_at) as first_analysis,
                MAX(created_at) as last_analysis
            FROM analyses
        ''')
        
        return cursor.fetchone()
    
    # ====== SESSION OPERATIONS ======
    
    def create_session(self, session_name, notes=None):
        """Create new session"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO sessions (session_name, notes)
            VALUES (?, ?)
        ''', (session_name, notes))
        
        conn.commit()
        return cursor.lastrowid
    
    def end_session(self, session_id, total_analyses=0):
        """End session"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE sessions 
            SET end_time = CURRENT_TIMESTAMP, total_analyses = ?
            WHERE id = ?
        ''', (total_analyses, session_id))
        
        conn.commit()
    
    def get_sessions(self, limit=10):
        """Get recent sessions"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM sessions 
            ORDER BY start_time DESC 
            LIMIT ?
        ''', (limit,))
        
        return cursor.fetchall()
    
    # ====== SEARCH & FILTER ======
    
    def search_analyses(self, keyword):
        """Search analyses by text content"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM analyses 
            WHERE text LIKE ? 
            ORDER BY created_at DESC
        ''', (f'%{keyword}%',))
        
        return cursor.fetchall()
    
    def get_analyses_by_confidence(self, min_conf, max_conf=1.0):
        """Get analyses within confidence range"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM analyses 
            WHERE confidence BETWEEN ? AND ?
            ORDER BY confidence DESC
        ''', (min_conf, max_conf))
        
        return cursor.fetchall()
    
    # ====== EXPORT ======
    
    def export_to_csv(self, output_path, analyses=None):
        """Export analyses to CSV"""
        import csv
        
        if analyses is None:
            analyses = self.get_all_analyses()
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['ID', 'Timestamp', 'Text', 'Prediction', 'Confidence'])
            
            for row in analyses:
                prediction = 'HATE SPEECH' if row['prediction'] == 1 else 'CLEAN TEXT'
                writer.writerow([
                    row['id'],
                    row['timestamp'],
                    row['text'],
                    prediction,
                    f"{row['confidence']:.4f}"
                ])
    
    # ====== MAINTENANCE ======
    
    def cleanup_old_data(self, days=90):
        """Delete analyses older than specified days"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            DELETE FROM analyses 
            WHERE created_at < datetime('now', ? || ' days')
        ''', (f'-{days}',))
        
        conn.commit()
        return cursor.rowcount
    
    def get_database_info(self):
        """Get database statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM analyses')
        total_analyses = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM statistics')
        total_stats = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM sessions')
        total_sessions = cursor.fetchone()[0]
        
        return {
            'total_analyses': total_analyses,
            'total_statistics': total_stats,
            'total_sessions': total_sessions,
            'db_size': self.db_path.stat().st_size if self.db_path.exists() else 0
        }
    
    def close(self):
        """Close database connection"""
        if hasattr(self.local, 'conn') and self.local.conn:
            self.local.conn.close()
            self.local.conn = None
    
    def __del__(self):
        """Cleanup on deletion"""
        self.close()
