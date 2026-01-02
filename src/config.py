"""
Configuration and Settings Module for Hate Speech Detection System
Handles themes, preferences, and application settings
"""

import json
import os
from pathlib import Path


class Config:
    """Application configuration management"""
    
    # Default configuration paths
    CONFIG_DIR = Path.home() / '.hate_speech_detector'
    CONFIG_FILE = CONFIG_DIR / 'config.json'
    
    # Default settings
    DEFAULT_CONFIG = {
        'theme': 'light',
        'font_size': 10,
        'font_family': 'Arial',
        'model_type': 'naive_bayes',
        'vectorizer_type': 'tfidf',
        'auto_save_history': True,
        'language': 'en',
        'window_geometry': '1000x700',
        'export_format': 'csv',
        'confidence_threshold': 0.5,
    }
    
    # Theme definitions
    THEMES = {
        'light': {
            'bg': '#f0f0f0',
            'fg': '#000000',
            'button_bg': '#e0e0e0',
            'button_fg': '#000000',
            'text_bg': '#ffffff',
            'text_fg': '#000000',
            'border': '#cccccc',
            'highlight': '#2196F3',
            'success': '#4CAF50',
            'error': '#f44336',
        },
        'dark': {
            'bg': '#1e1e1e',
            'fg': '#ffffff',
            'button_bg': '#2d2d2d',
            'button_fg': '#ffffff',
            'text_bg': '#2d2d2d',
            'text_fg': '#ffffff',
            'border': '#444444',
            'highlight': '#64B5F6',
            'success': '#81C784',
            'error': '#EF5350',
        },
    }
    
    def __init__(self):
        """Initialize configuration"""
        self.config = self.DEFAULT_CONFIG.copy()
        self.load_config()
    
    def load_config(self):
        """Load configuration from file"""
        if self.CONFIG_FILE.exists():
            try:
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    saved_config = json.load(f)
                    self.config.update(saved_config)
            except Exception as e:
                print(f"Error loading config: {e}")
    
    def save_config(self):
        """Save configuration to file"""
        try:
            self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def get(self, key, default=None):
        """Get configuration value"""
        return self.config.get(key, default)
    
    def set(self, key, value):
        """Set configuration value"""
        self.config[key] = value
        self.save_config()
    
    def get_theme(self):
        """Get current theme colors"""
        theme_name = self.get('theme', 'light')
        return self.THEMES.get(theme_name, self.THEMES['light'])
    
    def set_theme(self, theme_name):
        """Set application theme"""
        if theme_name in self.THEMES:
            self.set('theme', theme_name)
            return True
        return False
    
    def get_all_themes(self):
        """Get list of available themes"""
        return list(self.THEMES.keys())
    
    def reset_to_defaults(self):
        """Reset all settings to defaults"""
        self.config = self.DEFAULT_CONFIG.copy()
        self.save_config()


# Localization strings
TRANSLATIONS = {
    'en': {
        'app_title': 'Hate Speech Detection System',
        'detection': 'Detection',
        'batch_analysis': 'Batch Analysis',
        'history': 'History',
        'settings': 'Settings',
        'about': 'About',
        'analyze': 'Analyze Text',
        'clear': 'Clear',
        'export': 'Export',
        'browse': 'Browse',
        'theme': 'Theme',
        'font_size': 'Font Size',
        'language': 'Language',
        'dark_mode': 'Dark Mode',
        'light_mode': 'Light Mode',
        'input_text': 'Input Text',
        'results': 'Analysis Results',
        'hate_speech': 'HATE SPEECH',
        'clean_text': 'CLEAN TEXT',
        'confidence': 'Confidence',
        'error': 'Error',
        'success': 'Success',
        'warning': 'Warning',
        'status_ready': 'Ready',
        'status_analyzing': 'Analyzing...',
        'status_processing': 'Processing...',
    },
    'tr': {
        'app_title': 'Nefret Söylemi Algılama Sistemi',
        'detection': 'Algılama',
        'batch_analysis': 'Toplu Analiz',
        'history': 'Geçmiş',
        'settings': 'Ayarlar',
        'about': 'Hakkında',
        'analyze': 'Metni Analiz Et',
        'clear': 'Temizle',
        'export': 'Dışa Aktar',
        'browse': 'Gözat',
        'theme': 'Tema',
        'font_size': 'Yazı Boyutu',
        'language': 'Dil',
        'dark_mode': 'Koyu Mod',
        'light_mode': 'Açık Mod',
        'input_text': 'Giriş Metni',
        'results': 'Analiz Sonuçları',
        'hate_speech': 'NEFRET SÖYLEMI',
        'clean_text': 'TEMİZ METİN',
        'confidence': 'Güven',
        'error': 'Hata',
        'success': 'Başarılı',
        'warning': 'Uyarı',
        'status_ready': 'Hazır',
        'status_analyzing': 'Analiz ediliyor...',
        'status_processing': 'İşleniyor...',
    }
}


def get_text(key, language='en'):
    """Get translated text"""
    return TRANSLATIONS.get(language, TRANSLATIONS['en']).get(key, key)
