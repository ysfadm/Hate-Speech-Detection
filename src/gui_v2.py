"""
Enhanced Tkinter-based GUI for Hate Speech Detection Application.
Professional interface with themes, export, analytics, and keyboard shortcuts.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
from datetime import datetime
import os
from pathlib import Path
import matplotlib.pyplot as plt

from preprocessor import TextPreprocessor
from model import HateSpeechDetectionModel
from config import Config, get_text
from export_manager import ExportManager, AnalysisReportGenerator
from analytics import AnalyticsManager, create_canvas


class EnhancedHateSpeechDetectorGUI:
    """Professional enhanced GUI with themes, export, and analytics."""
    
    def __init__(self, root):
        """Initialize the GUI application."""
        self.root = root
        self.root.title("Hate Speech Detection System v2.0")
        self.root.geometry("1200x800")
        
        # Initialize configuration
        self.config = Config()
        self.language = self.config.get('language', 'en')
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.model = HateSpeechDetectionModel(model_type='naive_bayes', vectorizer_type='tfidf')
        self.export_manager = ExportManager('exports')
        self.analytics_manager = AnalyticsManager('analytics')
        self.model_loaded = False
        self.analysis_history = []
        self.current_results = []
        
        # Apply theme
        self.apply_theme()
        
        # Create GUI
        self.setup_ui()
        self.setup_keyboard_shortcuts()
        self.load_default_model()
    
    def apply_theme(self):
        """Apply theme colors to the application."""
        self.theme_colors = self.config.get_theme()
        self.root.config(bg=self.theme_colors['bg'])
    
    def setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts."""
        self.root.bind('<Control-a>', lambda e: self.analyze_text())
        self.root.bind('<Control-c>', lambda e: self.clear_input())
        self.root.bind('<Control-s>', lambda e: self.save_results())
        self.root.bind('<Control-e>', lambda e: self.show_export_dialog())
        
        # Additional shortcuts
        self.root.bind('<Control-Shift-h>', lambda e: self.clear_history())
        self.root.bind('<F1>', lambda e: self.show_help())
    
    def setup_ui(self):
        """Set up the user interface."""
        # Create style with theme colors
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure style based on theme
        style.configure('TLabel', background=self.theme_colors['bg'], foreground=self.theme_colors['fg'])
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'), background=self.theme_colors['bg'])
        style.configure('TButton', font=('Arial', 10))
        style.configure('TFrame', background=self.theme_colors['bg'])
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header with menu
        self._create_header(main_frame)
        
        # Notebook (tabs)
        self._create_notebook(main_frame)
        
        # Status bar
        self._create_status_bar(main_frame)
    
    def _create_header(self, parent):
        """Create header with title and menu."""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Title
        title_label = ttk.Label(
            header_frame,
            text=get_text('app_title', self.language),
            style='Title.TLabel'
        )
        title_label.pack(side=tk.LEFT)
        
        # Menu bar
        menubar = tk.Menu(self.root, bg=self.theme_colors['button_bg'], fg=self.theme_colors['button_fg'])
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Export Results", command=self.show_export_dialog)
        file_menu.add_command(label="Load History", command=self.load_history_file)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Clear Input (Ctrl+C)", command=self.clear_input)
        edit_menu.add_command(label="Clear History (Ctrl+Shift+H)", command=self.clear_history)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Settings", command=self.show_settings)
        view_menu.add_command(label="Analytics Dashboard", command=self.show_analytics)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="Keyboard Shortcuts (F1)", command=self.show_help)
        
        # Status label
        self.status_label = ttk.Label(
            header_frame,
            text="Status: Loading model...",
            font=('Arial', 9),
            background=self.theme_colors['bg']
        )
        self.status_label.pack(side=tk.RIGHT)
    
    def _create_notebook(self, parent):
        """Create tabbed interface."""
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Detection Tab
        self.detection_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.detection_tab, text=get_text('detection', self.language))
        self._create_detection_tab(self.detection_tab)
        
        # Batch Analysis Tab
        self.batch_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.batch_tab, text=get_text('batch_analysis', self.language))
        self._create_batch_tab(self.batch_tab)
        
        # Analytics Tab
        self.analytics_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.analytics_tab, text="Analytics")
        self._create_analytics_tab(self.analytics_tab)
        
        # History Tab
        self.history_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.history_tab, text=get_text('history', self.language))
        self._create_history_tab(self.history_tab)
        
        # Settings Tab
        self.settings_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text=get_text('settings', self.language))
        self._create_settings_tab(self.settings_tab)
        
        # About Tab
        self.about_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.about_tab, text=get_text('about', self.language))
        self._create_about_tab(self.about_tab)
    
    def _create_detection_tab(self, parent):
        """Create detection tab with keyboard shortcut hints."""
        # Input section
        input_frame = ttk.LabelFrame(parent, text=get_text('input_text', self.language), padding="10")
        input_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        hint_label = ttk.Label(input_frame, text="Keyboard: Ctrl+A=Analyze, Ctrl+C=Clear, Ctrl+S=Save", 
                               font=('Arial', 8), foreground='gray')
        hint_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.input_text = scrolledtext.ScrolledText(
            input_frame, height=10, width=80, font=('Arial', 10), wrap=tk.WORD
        )
        self.input_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Buttons
        button_frame = ttk.Frame(input_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text=get_text('analyze', self.language), 
                  command=self.analyze_text).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text=get_text('clear', self.language), 
                  command=self.clear_input).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text=get_text('export', self.language), 
                  command=self.show_export_dialog).pack(side=tk.LEFT, padx=5)
        
        # Results section
        results_frame = ttk.LabelFrame(parent, text=get_text('results', self.language), padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.result_text = scrolledtext.ScrolledText(
            results_frame, height=10, width=80, font=('Courier', 10), wrap=tk.WORD, state=tk.DISABLED
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure tags
        self.result_text.tag_config('hate', foreground='#d32f2f', font=('Courier', 10, 'bold'))
        self.result_text.tag_config('clean', foreground='#388e3c', font=('Courier', 10, 'bold'))
        self.result_text.tag_config('neutral', foreground='#1976d2')
    
    def _create_batch_tab(self, parent):
        """Create batch analysis tab."""
        info_frame = ttk.Frame(parent)
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(info_frame, 
                 text="Analyze multiple texts from CSV (format: text,label)").pack(anchor=tk.W)
        
        # File selection
        file_frame = ttk.Frame(parent)
        file_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.file_label = ttk.Label(file_frame, text="No file selected", foreground='gray')
        self.file_label.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(file_frame, text=get_text('browse', self.language), 
                  command=self.select_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(file_frame, text="Analyze Batch", 
                  command=self.analyze_batch).pack(side=tk.LEFT, padx=5)
        
        # Results
        results_frame = ttk.LabelFrame(parent, text="Batch Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.batch_result_text = scrolledtext.ScrolledText(
            results_frame, height=20, width=80, font=('Courier', 9), wrap=tk.WORD, state=tk.DISABLED
        )
        self.batch_result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_analytics_tab(self, parent):
        """Create analytics tab with visualizations."""
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Confidence Distribution", 
                  command=lambda: self.show_chart('confidence')).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Classification Stats", 
                  command=lambda: self.show_chart('classification')).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Save Charts", 
                  command=self.save_all_charts).pack(side=tk.LEFT, padx=5)
        
        self.chart_frame = ttk.Frame(parent)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def _create_history_tab(self, parent):
        """Create history tab."""
        history_frame = ttk.LabelFrame(parent, text="Analysis History", padding="10")
        history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ('Timestamp', 'Text', 'Result', 'Confidence')
        self.history_tree = ttk.Treeview(history_frame, columns=columns, height=20, show='headings')
        
        self.history_tree.heading('Timestamp', text='Timestamp')
        self.history_tree.heading('Text', text='Text')
        self.history_tree.heading('Result', text='Result')
        self.history_tree.heading('Confidence', text='Confidence')
        
        self.history_tree.column('Timestamp', width=150)
        self.history_tree.column('Text', width=400)
        self.history_tree.column('Result', width=100)
        self.history_tree.column('Confidence', width=100)
        
        scrollbar = ttk.Scrollbar(history_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscroll=scrollbar.set)
        
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Clear History", 
                  command=self.clear_history).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Export History", 
                  command=lambda: self.export_results(self.analysis_history)).pack(side=tk.LEFT, padx=5)
    
    def _create_settings_tab(self, parent):
        """Create settings tab."""
        settings_frame = ttk.LabelFrame(parent, text="Application Settings", padding="20")
        settings_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Theme selection
        ttk.Label(settings_frame, text=get_text('theme', self.language)).pack(anchor=tk.W, pady=(10, 5))
        theme_var = tk.StringVar(value=self.config.get('theme', 'light'))
        
        for theme in self.config.get_all_themes():
            ttk.Radiobutton(settings_frame, text=theme, variable=theme_var, value=theme,
                           command=lambda t=theme: self.change_theme(t)).pack(anchor=tk.W)
        
        # Font size
        ttk.Label(settings_frame, text=get_text('font_size', self.language)).pack(anchor=tk.W, pady=(10, 5))
        font_var = tk.IntVar(value=self.config.get('font_size', 10))
        ttk.Scale(settings_frame, from_=8, to=14, orient=tk.HORIZONTAL, variable=font_var,
                 command=lambda v: self.config.set('font_size', int(float(v)))).pack(fill=tk.X)
        
        # Language selection
        ttk.Label(settings_frame, text=get_text('language', self.language)).pack(anchor=tk.W, pady=(10, 5))
        lang_var = tk.StringVar(value=self.language)
        
        for lang in ['en', 'tr']:
            ttk.Radiobutton(settings_frame, text=lang.upper(), variable=lang_var, value=lang,
                           command=lambda l=lang: self.change_language(l)).pack(anchor=tk.W)
        
        # Reset button
        ttk.Button(settings_frame, text="Reset to Defaults",
                  command=lambda: self.reset_settings()).pack(fill=tk.X, pady=10)
    
    def _create_status_bar(self, parent):
        """Create status bar."""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X, pady=(10, 0), side=tk.BOTTOM)
        
        separator = ttk.Separator(status_frame, orient=tk.HORIZONTAL)
        separator.pack(fill=tk.X, pady=(5, 5))
        
        self.progress_label = ttk.Label(status_frame, text=get_text('status_ready', self.language),
                                       font=('Arial', 9), foreground='green')
        self.progress_label.pack(side=tk.LEFT)
    
    def _create_about_tab(self, parent):
        """Create about tab."""
        about_frame = ttk.Frame(parent, padding="20")
        about_frame.pack(fill=tk.BOTH, expand=True)
        
        about_text = scrolledtext.ScrolledText(about_frame, height=25, width=80,
                                              font=('Arial', 10), wrap=tk.WORD, state=tk.NORMAL)
        about_text.pack(fill=tk.BOTH, expand=True)
        
        about_content = """
HATE SPEECH DETECTION SYSTEM v2.0
=============================

FEATURES (v2.0):
✓ Dark/Light Theme Support
✓ Export to PDF, Excel, JSON, CSV
✓ Advanced Analytics & Charts
✓ Keyboard Shortcuts (Ctrl+A, Ctrl+C, Ctrl+S, Ctrl+E)
✓ Multi-language Support (English, Türkçe)
✓ Analysis History with Export
✓ Settings Panel
✓ Confidence Distribution Charts
✓ Classification Statistics
✓ Real-time Analysis

KEYBOARD SHORTCUTS:
Ctrl+A    - Analyze Text
Ctrl+C    - Clear Input
Ctrl+S    - Save Results
Ctrl+E    - Export Dialog
Ctrl+Shift+H - Clear History
F1        - Help

FOR MORE INFORMATION:
See README.md and documentation files
        """
        
        about_text.insert('1.0', about_content)
        about_text.config(state=tk.DISABLED)
    
    # ====== EVENT HANDLERS ======
    
    def analyze_text(self):
        """Analyze input text."""
        if not self.model_loaded:
            messagebox.showerror(get_text('error', self.language), "Model is not loaded")
            return
        
        text = self.input_text.get('1.0', tk.END).strip()
        if not text:
            messagebox.showwarning(get_text('warning', self.language), "Please enter text to analyze")
            return
        
        self.progress_label.config(text=get_text('status_analyzing', self.language), foreground='orange')
        self.root.update()
        
        try:
            processed_text = self.preprocessor.preprocess_string(text)
            prediction, confidence = self.model.predict(processed_text)
            
            result_type = get_text('hate_speech', self.language) if prediction == 1 else get_text('clean_text', self.language)
            confidence_percent = confidence * 100
            
            # Display result
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete('1.0', tk.END)
            
            result_output = f"""
ANALYSIS RESULT
===============================================

Classification: {result_type}
Confidence Score: {confidence_percent:.2f}%

Original Text:
{text}

Processed Text:
{processed_text}

===============================================
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            self.result_text.insert('1.0', result_output)
            if prediction == 1:
                self.result_text.tag_add('hate', '2.0', '2.20')
            else:
                self.result_text.tag_add('clean', '2.0', '2.20')
            
            self.result_text.config(state=tk.DISABLED)
            
            # Add to history
            self.analysis_history.append({
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'text': text[:100] + '...' if len(text) > 100 else text,
                'result': result_type,
                'prediction': prediction,
                'confidence': confidence
            })
            
            self.current_results = [{
                'text': text,
                'prediction': 'HATE' if prediction == 1 else 'CLEAN',
                'confidence': confidence
            }]
            
            self._update_history_display()
            self.progress_label.config(text=get_text('status_ready', self.language), foreground='green')
            messagebox.showinfo(get_text('success', self.language), 
                              f"Analysis complete!\n{result_type}: {confidence_percent:.2f}%")
            
        except Exception as e:
            messagebox.showerror(get_text('error', self.language), f"Analysis failed: {str(e)}")
            self.progress_label.config(text=get_text('error', self.language), foreground='red')
    
    def clear_input(self):
        """Clear input text."""
        self.input_text.delete('1.0', tk.END)
    
    def select_file(self):
        """Select file for batch analysis."""
        filename = filedialog.askopenfilename(title="Select CSV file", filetypes=[("CSV files", "*.csv")])
        if filename:
            self.selected_file = filename
            self.file_label.config(text=f"Selected: {Path(filename).name}", foreground='black')
    
    def analyze_batch(self):
        """Analyze batch of texts."""
        if not hasattr(self, 'selected_file'):
            messagebox.showwarning(get_text('warning', self.language), "Please select a file first")
            return
        
        if not self.model_loaded:
            messagebox.showerror(get_text('error', self.language), "Model is not loaded")
            return
        
        self.progress_label.config(text=get_text('status_processing', self.language), foreground='orange')
        self.root.update()
        
        try:
            import csv
            
            results = []
            hate_count = 0
            clean_count = 0
            
            with open(self.selected_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if len(row) < 1:
                        continue
                    
                    text = row[0]
                    processed_text = self.preprocessor.preprocess_string(text)
                    prediction, confidence = self.model.predict(processed_text)
                    
                    result_type = "HATE" if prediction == 1 else "CLEAN"
                    if prediction == 1:
                        hate_count += 1
                    else:
                        clean_count += 1
                    
                    results.append({
                        'index': idx + 1,
                        'text': text[:50] + '...' if len(text) > 50 else text,
                        'result': result_type,
                        'prediction': prediction,
                        'confidence': confidence
                    })
            
            self.batch_result_text.config(state=tk.NORMAL)
            self.batch_result_text.delete('1.0', tk.END)
            
            batch_output = f"""
BATCH ANALYSIS RESULTS
===============================================

Total Samples: {len(results)}
Hate Speech Detected: {hate_count}
Clean Text: {clean_count}

DETAILED RESULTS:
-----------

"""
            
            for res in results:
                batch_output += f"[{res['index']}] {res['result']:6} | {res['text']}\n"
            
            batch_output += f"""
-----------
Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            self.batch_result_text.insert('1.0', batch_output)
            self.batch_result_text.config(state=tk.DISABLED)
            
            self.current_results = results
            self.progress_label.config(text=get_text('status_ready', self.language), foreground='green')
            messagebox.showinfo(get_text('success', self.language), 
                              f"Batch analysis complete!\nHate Speech: {hate_count}\nClean Text: {clean_count}")
            
        except Exception as e:
            messagebox.showerror(get_text('error', self.language), f"Batch analysis failed: {str(e)}")
            self.progress_label.config(text=get_text('error', self.language), foreground='red')
    
    def show_chart(self, chart_type):
        """Show analytics chart."""
        if not self.current_results:
            messagebox.showwarning(get_text('warning', self.language), "No results to display")
            return
        
        # Clear previous chart
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        try:
            if chart_type == 'confidence':
                fig = self.analytics_manager.plot_confidence_distribution(self.current_results)
            elif chart_type == 'classification':
                fig = self.analytics_manager.plot_classification_stats(self.current_results)
            
            canvas = create_canvas(fig, self.chart_frame)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
        except Exception as e:
            messagebox.showerror(get_text('error', self.language), f"Chart generation failed: {str(e)}")
    
    def save_all_charts(self):
        """Save all charts."""
        if not self.current_results:
            messagebox.showwarning(get_text('warning', self.language), "No results to save")
            return
        
        try:
            paths = {
                'confidence': self.analytics_manager.plot_confidence_distribution(self.current_results, save=True),
                'classification': self.analytics_manager.plot_classification_stats(self.current_results, save=True),
            }
            messagebox.showinfo(get_text('success', self.language), 
                              f"Charts saved to analytics/ folder")
        except Exception as e:
            messagebox.showerror(get_text('error', self.language), f"Failed to save charts: {str(e)}")
    
    def show_export_dialog(self):
        """Show export options dialog."""
        self.export_results(self.current_results)
    
    def export_results(self, results):
        """Export analysis results."""
        if not results:
            messagebox.showwarning(get_text('warning', self.language), "No results to export")
            return
        
        export_window = tk.Toplevel(self.root)
        export_window.title("Export Results")
        export_window.geometry("400x300")
        
        ttk.Label(export_window, text="Choose export format:", font=('Arial', 12, 'bold')).pack(pady=10)
        
        def do_export(fmt):
            try:
                if fmt == 'csv':
                    path = self.export_manager.export_to_csv(results)
                elif fmt == 'excel':
                    path = self.export_manager.export_to_excel(results)
                elif fmt == 'json':
                    path = self.export_manager.export_to_json(results)
                elif fmt == 'pdf':
                    path = self.export_manager.export_to_pdf(results)
                elif fmt == 'all':
                    paths = self.export_manager.export_all_formats(results)
                    messagebox.showinfo(get_text('success', self.language), f"All formats exported!")
                    export_window.destroy()
                    return
                
                messagebox.showinfo(get_text('success', self.language), f"Exported to:\n{path}")
                export_window.destroy()
            except Exception as e:
                messagebox.showerror(get_text('error', self.language), f"Export failed: {str(e)}")
        
        for fmt in ['CSV', 'Excel', 'JSON', 'PDF', 'All Formats']:
            ttk.Button(export_window, text=fmt,
                      command=lambda f=fmt.lower().replace(' ', '_').replace('_formats', ''): do_export(f if f != 'all_formats' else 'all')
                      ).pack(fill=tk.X, padx=20, pady=5)
    
    def save_results(self):
        """Save current results."""
        if not self.current_results:
            messagebox.showwarning(get_text('warning', self.language), "No results to save")
            return
        self.export_results(self.current_results)
    
    def show_settings(self):
        """Show settings tab."""
        self.notebook.select(4)
    
    def show_analytics(self):
        """Show analytics tab."""
        self.notebook.select(2)
    
    def show_about(self):
        """Show about tab."""
        self.notebook.select(5)
    
    def show_help(self):
        """Show keyboard shortcuts help."""
        help_text = """
KEYBOARD SHORTCUTS

Ctrl+A    - Analyze current text
Ctrl+C    - Clear input field
Ctrl+S    - Save/Export results
Ctrl+E    - Open export dialog
Ctrl+Shift+H - Clear all history
F1        - Show this help

MOUSE FEATURES
- Click on history items to view details
- Export in multiple formats
- View analytics charts
- Change application theme
- Multi-language support

For full documentation, see README.md
        """
        messagebox.showinfo("Keyboard Shortcuts & Help", help_text)
    
    def change_theme(self, theme):
        """Change application theme."""
        self.config.set('theme', theme)
        messagebox.showinfo(get_text('success', self.language), 
                          f"Theme changed to {theme}. Please restart the application.")
    
    def change_language(self, language):
        """Change application language."""
        self.language = language
        self.config.set('language', language)
        messagebox.showinfo(get_text('success', self.language), 
                          f"Language changed. Please restart the application.")
    
    def reset_settings(self):
        """Reset settings to defaults."""
        if messagebox.askyesno(get_text('warning', self.language), "Reset all settings to defaults?"):
            self.config.reset_to_defaults()
            messagebox.showinfo(get_text('success', self.language), 
                              "Settings reset. Please restart the application.")
    
    def _update_history_display(self):
        """Update history tree display."""
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        
        for record in reversed(self.analysis_history):
            self.history_tree.insert('', 0, values=(
                record['timestamp'],
                record['text'],
                record['result'],
                f"{record['confidence']*100:.1f}%"
            ))
    
    def clear_history(self):
        """Clear analysis history."""
        if messagebox.askyesno(get_text('warning', self.language), "Clear all history?"):
            self.analysis_history = []
            self._update_history_display()
    
    def load_history_file(self):
        """Load history from file."""
        filename = filedialog.askopenfilename(title="Load history file", filetypes=[("JSON files", "*.json")])
        if filename:
            try:
                import json
                with open(filename, 'r') as f:
                    self.analysis_history = json.load(f)
                self._update_history_display()
                messagebox.showinfo(get_text('success', self.language), "History loaded successfully")
            except Exception as e:
                messagebox.showerror(get_text('error', self.language), f"Failed to load history: {str(e)}")
    
    def load_default_model(self):
        """Load or create default model."""
        model_path = "models/hate_speech_model.joblib"
        
        if os.path.exists(model_path):
            try:
                self.model.load_model(model_path)
                self.model_loaded = True
                self.status_label.config(text="Status: Model loaded successfully")
                self.progress_label.config(text=get_text('status_ready', self.language), foreground='green')
            except Exception as e:
                messagebox.showerror(get_text('error', self.language), f"Failed to load model: {str(e)}")
                self.train_default_model()
        else:
            self.train_default_model()
    
    def train_default_model(self):
        """Train default model."""
        self.progress_label.config(text="Training default model...", foreground='orange')
        self.root.update()
        
        texts = [
            "I love this product, it's amazing!",
            "Great customer service!",
            "You are so stupid and worthless",
            "I hope something bad happens to you",
            "This is a nice day",
            "You should die, nobody likes you",
            "Have a wonderful day",
            "Go back to your country, you don't belong here",
            "I really enjoyed the movie",
            "You're disgusting and vile",
        ]
        
        labels = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1]
        
        try:
            metrics = self.model.train(texts, labels)
            self.model_loaded = True
            
            os.makedirs("models", exist_ok=True)
            self.model.save_model("models/hate_speech_model.joblib")
            
            self.status_label.config(text="Status: Default model trained and ready")
            self.progress_label.config(text=get_text('status_ready', self.language), foreground='green')
        except Exception as e:
            messagebox.showerror(get_text('error', self.language), f"Failed to train model: {str(e)}")
            self.progress_label.config(text=get_text('error', self.language), foreground='red')


def main():
    """Main function to run the application."""
    root = tk.Tk()
    app = EnhancedHateSpeechDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
