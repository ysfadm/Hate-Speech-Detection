"""
Tkinter-based GUI for Hate Speech Detection Application.
Professional interface for analyzing text and detecting hate speech.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
from datetime import datetime
import os
from preprocessor import TextPreprocessor
from model import HateSpeechDetectionModel


class HateSpeechDetectorGUI:
    """Professional GUI for the Hate Speech Detection application."""
    
    def __init__(self, root):
        """
        Initialize the GUI application.
        
        Args:
            root (tk.Tk): Root window
        """
        self.root = root
        self.root.title("Hate Speech Detection System")
        self.root.geometry("1000x700")
        self.root.config(bg="#f0f0f0")
        
        # Set window icon and appearance
        self.root.resizable(True, True)
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.model = HateSpeechDetectionModel(model_type='naive_bayes', vectorizer_type='tfidf')
        self.model_loaded = False
        self.analysis_history = []
        
        # Create GUI
        self.setup_ui()
        self.load_default_model()
    
    def setup_ui(self):
        """Set up the user interface."""
        # Create style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('TLabel', background='#f0f0f0', font=('Arial', 10))
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'), background='#f0f0f0')
        style.configure('TButton', font=('Arial', 10))
        style.configure('TFrame', background='#f0f0f0')
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        self._create_header(main_frame)
        
        # Main content area with notebook (tabs)
        self._create_notebook(main_frame)
        
        # Status bar
        self._create_status_bar(main_frame)
    
    def _create_header(self, parent):
        """Create the header section."""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = ttk.Label(
            header_frame,
            text="Hate Speech Detection System",
            style='Title.TLabel'
        )
        title_label.pack(side=tk.LEFT)
        
        # Model status
        self.status_label = ttk.Label(
            header_frame,
            text="Status: Loading model...",
            font=('Arial', 9),
            background='#f0f0f0'
        )
        self.status_label.pack(side=tk.RIGHT)
    
    def _create_notebook(self, parent):
        """Create the notebook (tabbed interface)."""
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Tab 1: Detection
        self.detection_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.detection_tab, text="Detection")
        self._create_detection_tab(self.detection_tab)
        
        # Tab 2: Batch Analysis
        self.batch_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.batch_tab, text="Batch Analysis")
        self._create_batch_tab(self.batch_tab)
        
        # Tab 3: History
        self.history_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.history_tab, text="History")
        self._create_history_tab(self.history_tab)
        
        # Tab 4: About
        self.about_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.about_tab, text="About")
        self._create_about_tab(self.about_tab)
    
    def _create_detection_tab(self, parent):
        """Create the detection tab."""
        # Input section
        input_frame = ttk.LabelFrame(parent, text="Input Text", padding="10")
        input_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Text input area
        input_label = ttk.Label(input_frame, text="Enter text to analyze:")
        input_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.input_text = scrolledtext.ScrolledText(
            input_frame,
            height=10,
            width=80,
            font=('Arial', 10),
            wrap=tk.WORD
        )
        self.input_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Buttons frame
        button_frame = ttk.Frame(input_frame)
        button_frame.pack(fill=tk.X)
        
        analyze_btn = ttk.Button(
            button_frame,
            text="Analyze Text",
            command=self.analyze_text
        )
        analyze_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = ttk.Button(
            button_frame,
            text="Clear",
            command=lambda: self.input_text.delete('1.0', tk.END)
        )
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Results section
        results_frame = ttk.LabelFrame(parent, text="Analysis Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Result display
        self.result_text = scrolledtext.ScrolledText(
            results_frame,
            height=10,
            width=80,
            font=('Courier', 10),
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure tags for result display
        self.result_text.tag_config('hate', foreground='#d32f2f', font=('Courier', 10, 'bold'))
        self.result_text.tag_config('clean', foreground='#388e3c', font=('Courier', 10, 'bold'))
        self.result_text.tag_config('neutral', foreground='#1976d2')
    
    def _create_batch_tab(self, parent):
        """Create the batch analysis tab."""
        # Instructions
        info_frame = ttk.Frame(parent)
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        
        info_label = ttk.Label(
            info_frame,
            text="Analyze multiple text samples from a CSV file (format: text,label)",
            wraplength=500
        )
        info_label.pack(anchor=tk.W)
        
        # File selection
        file_frame = ttk.Frame(parent)
        file_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.file_label = ttk.Label(file_frame, text="No file selected", foreground='gray')
        self.file_label.pack(side=tk.LEFT, padx=5)
        
        browse_btn = ttk.Button(
            file_frame,
            text="Browse",
            command=self.select_file
        )
        browse_btn.pack(side=tk.LEFT, padx=5)
        
        analyze_batch_btn = ttk.Button(
            file_frame,
            text="Analyze Batch",
            command=self.analyze_batch
        )
        analyze_batch_btn.pack(side=tk.LEFT, padx=5)
        
        # Results display
        results_frame = ttk.LabelFrame(parent, text="Batch Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.batch_result_text = scrolledtext.ScrolledText(
            results_frame,
            height=20,
            width=80,
            font=('Courier', 9),
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.batch_result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_history_tab(self, parent):
        """Create the history tab."""
        # History display
        history_frame = ttk.LabelFrame(parent, text="Analysis History", padding="10")
        history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create Treeview for history
        columns = ('Timestamp', 'Text', 'Result', 'Confidence')
        self.history_tree = ttk.Treeview(
            history_frame,
            columns=columns,
            height=20,
            show='headings'
        )
        
        # Define headings
        self.history_tree.heading('Timestamp', text='Timestamp')
        self.history_tree.heading('Text', text='Text')
        self.history_tree.heading('Result', text='Result')
        self.history_tree.heading('Confidence', text='Confidence')
        
        # Define column widths
        self.history_tree.column('Timestamp', width=150)
        self.history_tree.column('Text', width=400)
        self.history_tree.column('Result', width=100)
        self.history_tree.column('Confidence', width=100)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(history_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscroll=scrollbar.set)
        
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Clear history button
        clear_frame = ttk.Frame(parent)
        clear_frame.pack(fill=tk.X, padx=10, pady=10)
        
        clear_history_btn = ttk.Button(
            clear_frame,
            text="Clear History",
            command=self.clear_history
        )
        clear_history_btn.pack(side=tk.LEFT, padx=5)
    
    def _create_about_tab(self, parent):
        """Create the about tab."""
        about_frame = ttk.Frame(parent, padding="20")
        about_frame.pack(fill=tk.BOTH, expand=True)
        
        about_text = scrolledtext.ScrolledText(
            about_frame,
            height=25,
            width=80,
            font=('Arial', 10),
            wrap=tk.WORD,
            state=tk.NORMAL
        )
        about_text.pack(fill=tk.BOTH, expand=True)
        
        about_content = """
HATE SPEECH DETECTION SYSTEM
=============================

OVERVIEW:
This application uses Natural Language Processing (NLP) and Machine Learning
techniques to automatically detect and classify hate speech in text samples.

FEATURES:
• Real-time text analysis for hate speech detection
• Batch processing of multiple text samples
• Confidence scoring for predictions
• Analysis history tracking
• Professional user interface

TECHNICAL DETAILS:

Libraries Used:
- NLTK (Natural Language Toolkit): Text preprocessing and tokenization
- NumPy: Numerical computations
- Pandas: Data handling
- Scikit-learn: Machine learning algorithms
- Tkinter: GUI framework

Machine Learning Model:
- Algorithm: Multinomial Naive Bayes with TF-IDF vectorization
- Training Data: Preprocessed and labeled hate speech datasets
- Features: Unigrams and bigrams
- Accuracy: Optimized through cross-validation

HOW TO USE:

1. DETECTION TAB:
   - Paste or type text in the input area
   - Click "Analyze Text"
   - View results including classification and confidence score

2. BATCH ANALYSIS:
   - Select a CSV file with text samples
   - Click "Analyze Batch"
   - Results displayed with detailed statistics

3. HISTORY:
   - View all previous analyses
   - Track patterns over time
   - Clear history as needed

CLASSIFICATION RESULTS:
- HATE SPEECH: Text contains offensive, abusive, or hateful language
- CLEAN TEXT: Text does not contain hate speech
- Confidence Score: 0-1 scale indicating prediction certainty

PROJECT INFORMATION:
Developer: Your Name
Version: 1.0.0
Year: 2026
License: MIT
Purpose: Educational and portfolio project

For more information, contact: your.email@example.com
        """
        
        about_text.insert('1.0', about_content)
        about_text.config(state=tk.DISABLED)
    
    def _create_status_bar(self, parent):
        """Create the status bar."""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X, pady=(10, 0), side=tk.BOTTOM)
        
        separator = ttk.Separator(status_frame, orient=tk.HORIZONTAL)
        separator.pack(fill=tk.X, pady=(5, 5))
        
        self.progress_label = ttk.Label(
            status_frame,
            text="Ready",
            font=('Arial', 9),
            foreground='green'
        )
        self.progress_label.pack(side=tk.LEFT)
    
    def load_default_model(self):
        """Load or create a default model."""
        model_path = "models/hate_speech_model.joblib"
        
        # Check if model exists
        if os.path.exists(model_path):
            try:
                self.model.load_model(model_path)
                self.model_loaded = True
                self.status_label.config(text="Status: Model loaded successfully")
                self.progress_label.config(text="Ready", foreground='green')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                self.train_default_model()
        else:
            self.train_default_model()
    
    def train_default_model(self):
        """Train a default model with sample data."""
        self.progress_label.config(text="Training default model...", foreground='orange')
        self.root.update()
        
        # Sample training data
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
            
            # Save the model
            os.makedirs("models", exist_ok=True)
            self.model.save_model("models/hate_speech_model.joblib")
            
            self.status_label.config(text="Status: Default model trained and ready")
            self.progress_label.config(text="Ready", foreground='green')
        except Exception as e:
            messagebox.showerror("Error", f"Failed to train model: {str(e)}")
            self.progress_label.config(text="Error", foreground='red')
    
    def analyze_text(self):
        """Analyze the input text for hate speech."""
        if not self.model_loaded:
            messagebox.showerror("Error", "Model is not loaded")
            return
        
        text = self.input_text.get('1.0', tk.END).strip()
        
        if not text:
            messagebox.showwarning("Warning", "Please enter some text to analyze")
            return
        
        self.progress_label.config(text="Analyzing...", foreground='orange')
        self.root.update()
        
        try:
            # Preprocess text
            processed_text = self.preprocessor.preprocess_string(text)
            
            # Predict
            prediction, confidence = self.model.predict(processed_text)
            
            # Prepare result
            result_type = "HATE SPEECH" if prediction == 1 else "CLEAN TEXT"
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

Result Details:
- Prediction: {prediction} (0=Clean, 1=Hate Speech)
- Confidence: {confidence:.4f}
- Status: Analysis complete

===============================================
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            self.result_text.insert('1.0', result_output)
            
            # Highlight result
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
                'confidence': f"{confidence_percent:.2f}%"
            })
            
            self._update_history_display()
            self.progress_label.config(text="Ready", foreground='green')
            
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed: {str(e)}")
            self.progress_label.config(text="Error", foreground='red')
    
    def select_file(self):
        """Select a file for batch analysis."""
        filename = filedialog.askopenfilename(
            title="Select CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            self.selected_file = filename
            self.file_label.config(text=f"Selected: {os.path.basename(filename)}", foreground='black')
    
    def analyze_batch(self):
        """Analyze batch of texts from file."""
        if not hasattr(self, 'selected_file'):
            messagebox.showwarning("Warning", "Please select a file first")
            return
        
        if not self.model_loaded:
            messagebox.showerror("Error", "Model is not loaded")
            return
        
        self.progress_label.config(text="Processing batch...", foreground='orange')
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
                        'confidence': f"{confidence*100:.2f}%"
                    })
            
            # Display batch results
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
                batch_output += f"[{res['index']}] {res['result']:6} | Confidence: {res['confidence']:7} | {res['text']}\n"
            
            batch_output += f"""
-----------
Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            self.batch_result_text.insert('1.0', batch_output)
            self.batch_result_text.config(state=tk.DISABLED)
            
            messagebox.showinfo("Success", f"Batch analysis complete!\nHate Speech: {hate_count}\nClean Text: {clean_count}")
            self.progress_label.config(text="Ready", foreground='green')
            
        except Exception as e:
            messagebox.showerror("Error", f"Batch analysis failed: {str(e)}")
            self.progress_label.config(text="Error", foreground='red')
    
    def _update_history_display(self):
        """Update the history tree display."""
        # Clear existing items
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        
        # Add new items (latest first)
        for record in reversed(self.analysis_history):
            self.history_tree.insert('', 0, values=(
                record['timestamp'],
                record['text'],
                record['result'],
                record['confidence']
            ))
    
    def clear_history(self):
        """Clear analysis history."""
        if messagebox.askyesno("Confirm", "Clear all history?"):
            self.analysis_history = []
            self._update_history_display()


def main():
    """Main function to run the application."""
    root = tk.Tk()
    app = HateSpeechDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
