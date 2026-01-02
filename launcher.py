#!/usr/bin/env python3
"""
GUI Launcher for Hate Speech Detection System v2.0
This script helps launch the application in different modes with a nice GUI interface
"""

import subprocess
import sys
import os
import webbrowser
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext


class LauncherGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hate Speech Detection System v2.0 - Launcher")
        self.root.geometry("900x700")
        self.root.resizable(False, False)
        
        # Set colors
        self.bg_color = "#1e1e1e"
        self.fg_color = "#ffffff"
        self.button_color = "#007acc"
        self.button_hover = "#005a9e"
        
        self.root.configure(bg=self.bg_color)
        
        # Create main frame
        main_frame = tk.Frame(self.root, bg=self.bg_color)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_frame = tk.Frame(main_frame, bg=self.bg_color)
        title_frame.pack(fill=tk.X, pady=(0, 30))
        
        title_label = tk.Label(
            title_frame,
            text="🚀 HATE SPEECH DETECTION SYSTEM v2.0",
            font=("Arial", 20, "bold"),
            fg="#00d4ff",
            bg=self.bg_color
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            title_frame,
            text="All 10 Features Implemented | Tier 1-3 Complete",
            font=("Arial", 11),
            fg="#888888",
            bg=self.bg_color
        )
        subtitle_label.pack(pady=(5, 0))
        
        # Buttons frame
        button_frame = tk.Frame(main_frame, bg=self.bg_color)
        button_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create button grid (3x2)
        self.create_button(
            button_frame, 0, 0,
            "🖥️ Desktop GUI",
            "Tkinter Application\nFull-featured with themes & export",
            self.launch_desktop_gui
        )
        
        self.create_button(
            button_frame, 0, 1,
            "🌐 Web Interface",
            "Flask Web App\nAccess at http://localhost:5000",
            self.launch_web_interface
        )
        
        self.create_button(
            button_frame, 1, 0,
            "⚡ REST API",
            "FastAPI Server\nDocs at http://localhost:8000/docs",
            self.launch_api_server
        )
        
        self.create_button(
            button_frame, 1, 1,
            "🐳 Docker",
            "Container Deployment\nAll services in Docker",
            self.launch_docker
        )
        
        self.create_button(
            button_frame, 2, 0,
            "🔄 All Services",
            "Launch All Simultaneously\nGUI + Web + API",
            self.launch_all_services
        )
        
        self.create_button(
            button_frame, 2, 1,
            "📖 Documentation",
            "View Project Docs\nSetup and usage guide",
            self.show_documentation
        )
        
        # Footer frame
        footer_frame = tk.Frame(main_frame, bg=self.bg_color)
        footer_frame.pack(fill=tk.X, pady=(30, 0))
        
        footer_label = tk.Label(
            footer_frame,
            text="Version 2.0.0 | MIT License | Updated: January 2, 2026",
            font=("Arial", 9),
            fg="#666666",
            bg=self.bg_color
        )
        footer_label.pack()

    def create_button(self, parent, row, col, title, description, command):
        """Create a styled button"""
        btn_frame = tk.Frame(parent, bg=self.button_color, relief=tk.RAISED)
        btn_frame.grid(row=row, column=col, padx=10, pady=10, sticky="nsew", ipady=15)
        
        parent.grid_rowconfigure(row, weight=1)
        parent.grid_columnconfigure(col, weight=1)
        
        button = tk.Button(
            btn_frame,
            text=f"{title}\n\n{description}",
            font=("Arial", 11, "bold"),
            bg=self.button_color,
            fg=self.fg_color,
            activebackground=self.button_hover,
            activeforeground=self.fg_color,
            border=0,
            cursor="hand2",
            wraplength=200,
            height=4,
            command=command,
            padx=10,
            pady=10
        )
        button.pack(fill=tk.BOTH, expand=True)
        
        # Hover effect
        button.bind("<Enter>", lambda e: button.config(bg=self.button_hover))
        button.bind("<Leave>", lambda e: button.config(bg=self.button_color))

    def launch_desktop_gui(self):
        """Launch desktop GUI application"""
        response = messagebox.showinfo(
            "Desktop GUI",
            "Launching Desktop GUI Application...\n\n"
            "A new window will open with the Tkinter application.\n\n"
            "Features:\n"
            "• Real-time hate speech analysis\n"
            "• Dark/Light themes\n"
            "• Multi-language support\n"
            "• Analysis history\n"
            "• Export (CSV, Excel, JSON, PDF)\n"
            "• Statistics & Charts"
        )
        
        if response:
            try:
                threading.Thread(
                    target=lambda: subprocess.run([sys.executable, 'main.py'], cwd=os.getcwd()),
                    daemon=True
                ).start()
                messagebox.showinfo("Success", "Desktop GUI is launching...")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch: {str(e)}")

    def launch_web_interface(self):
        """Launch web interface"""
        response = messagebox.showinfo(
            "Web Interface",
            "Launching Web Interface (Flask)...\n\n"
            "Access at: http://localhost:5000\n\n"
            "Features:\n"
            "• Browser-based application\n"
            "• Responsive mobile design\n"
            "• Real-time analysis\n"
            "• History browsing\n"
            "• Statistics dashboard\n"
            "• Bulk analysis upload"
        )
        
        if response:
            try:
                threading.Thread(
                    target=lambda: subprocess.Popen([sys.executable, 'src/web_app.py'], cwd=os.getcwd()),
                    daemon=True
                ).start()
                messagebox.showinfo("Started", "Flask server is starting...\n\nOpening http://localhost:5000 in your browser...")
                import time
                time.sleep(2)
                webbrowser.open('http://localhost:5000')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch: {str(e)}")

    def launch_api_server(self):
        """Launch FastAPI server"""
        response = messagebox.showinfo(
            "REST API Server",
            "Launching REST API Server (FastAPI)...\n\n"
            "Access at: http://localhost:8000\n"
            "Swagger Docs: http://localhost:8000/docs\n\n"
            "Features:\n"
            "• 15+ REST API endpoints\n"
            "• JSON request/response\n"
            "• Batch processing\n"
            "• Model information\n"
            "• Interactive Swagger UI"
        )
        
        if response:
            try:
                threading.Thread(
                    target=lambda: subprocess.Popen(
                        [sys.executable, '-m', 'uvicorn', 'src.api:app', 
                         '--host', '0.0.0.0', '--port', '8000'],
                        cwd=os.getcwd()
                    ),
                    daemon=True
                ).start()
                messagebox.showinfo("Started", "FastAPI server is starting...\n\nOpening http://localhost:8000/docs in your browser...")
                import time
                time.sleep(2)
                webbrowser.open('http://localhost:8000/docs')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch: {str(e)}")

    def launch_docker(self):
        """Launch Docker deployment"""
        response = messagebox.showinfo(
            "Docker Deployment",
            "Launching Docker Deployment...\n\n"
            "This will build and start Docker containers.\n\n"
            "Requirements:\n"
            "• Docker must be installed\n"
            "• Docker daemon must be running\n\n"
            "Features:\n"
            "• Containerized deployment\n"
            "• Multi-service orchestration\n"
            "• Volume persistence"
        )
        
        if response:
            try:
                messagebox.showinfo("Info", "Docker deployment will run in a new terminal window...")
                threading.Thread(
                    target=lambda: subprocess.Popen(
                        'docker-compose up',
                        cwd=os.getcwd(),
                        shell=True
                    ),
                    daemon=True
                ).start()
                messagebox.showinfo("Started", "Docker Compose is starting...\n\nCheck the terminal window for progress.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch: {str(e)}")

    def launch_all_services(self):
        """Launch all services"""
        response = messagebox.showinfo(
            "All Services",
            "Launching All Services Simultaneously\n\n"
            "This will start:\n"
            "✓ Desktop GUI (Tkinter)\n"
            "✓ Web Interface (Flask at :5000)\n"
            "✓ REST API (FastAPI at :8000)\n\n"
            "Click OK to proceed..."
        )
        
        if response:
            try:
                # Launch Desktop GUI
                threading.Thread(
                    target=lambda: subprocess.run([sys.executable, 'main.py'], cwd=os.getcwd()),
                    daemon=True
                ).start()
                
                # Launch Web Interface
                import time
                time.sleep(1)
                threading.Thread(
                    target=lambda: subprocess.Popen([sys.executable, 'src/web_app.py'], cwd=os.getcwd()),
                    daemon=True
                ).start()
                
                # Launch API Server
                time.sleep(1)
                threading.Thread(
                    target=lambda: subprocess.Popen(
                        [sys.executable, '-m', 'uvicorn', 'src.api:app', 
                         '--host', '0.0.0.0', '--port', '8000'],
                        cwd=os.getcwd()
                    ),
                    daemon=True
                ).start()
                
                messagebox.showinfo(
                    "All Services Started",
                    "All services are launching...\n\n"
                    "Web Interface: http://localhost:5000\n"
                    "API Server: http://localhost:8000\n"
                    "API Docs: http://localhost:8000/docs"
                )
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch: {str(e)}")

    def show_documentation(self):
        """Show documentation window"""
        doc_window = tk.Toplevel(self.root)
        doc_window.title("Documentation")
        doc_window.geometry("800x600")
        doc_window.configure(bg=self.bg_color)
        
        # Title
        title_label = tk.Label(
            doc_window,
            text="📖 Project Documentation",
            font=("Arial", 14, "bold"),
            fg="#00d4ff",
            bg=self.bg_color
        )
        title_label.pack(pady=10)
        
        # Content
        content_text = scrolledtext.ScrolledText(
            doc_window,
            wrap=tk.WORD,
            bg="#2d2d2d",
            fg="#ffffff",
            font=("Courier", 10),
            padx=15,
            pady=15
        )
        content_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Documentation content
        doc_content = """
📋 PROJECT STRUCTURE
════════════════════════════════════════════════════════════

Key Directories:
  • src/                  - Source code (10 modules)
  • templates/            - HTML templates
  • static/               - CSS/JavaScript files
  • models/               - Trained ML models

════════════════════════════════════════════════════════════
🌐 QUICK LINKS
════════════════════════════════════════════════════════════

Web Interface:    http://localhost:5000
API Documentation: http://localhost:8000/docs
API Endpoint:     http://localhost:8000

════════════════════════════════════════════════════════════
✨ FEATURES IMPLEMENTED
════════════════════════════════════════════════════════════

TIER 1 - Core Features:
✓ Real-time Analysis        - Instant text classification
✓ Professional GUI          - Clean Tkinter interface
✓ Theme Support             - Dark/Light themes
✓ Multi-language Support    - English/Turkish
✓ Analysis History          - Track analyses
✓ Export Formats            - CSV, Excel, JSON, PDF

TIER 2 - Professional Features:
✓ Web Interface             - Flask application
✓ REST API                  - FastAPI endpoints
✓ Database Integration      - SQLite (thread-safe)
✓ Statistics & Reports      - Detailed analytics
✓ Search & Filter          - History search

TIER 3 - Enterprise Features:
✓ Docker Support           - Container deployment
✓ API Documentation        - Swagger UI
✓ Batch Processing         - CSV handling
✓ Model Training           - Custom models
✓ Multi-threaded Access    - Concurrent requests

════════════════════════════════════════════════════════════
🚀 GETTING STARTED
════════════════════════════════════════════════════════════

1. Desktop GUI:
   Python main.py

2. Web Interface:
   Python src/web_app.py
   Then open http://localhost:5000

3. REST API:
   python -m uvicorn src.api:app --port 8000
   Then open http://localhost:8000/docs

4. Docker:
   docker-compose up
   Access at http://localhost:8000

════════════════════════════════════════════════════════════
📊 STATISTICS
════════════════════════════════════════════════════════════

Source Code:        5000+ lines
Models:             3 (Naive Bayes, SVM, Random Forest)
API Endpoints:      15+
Database Tables:    3 (analyses, statistics, sessions)

Model Performance:
• Naive Bayes:      ~87% accuracy
• SVM:              ~91% accuracy
• Random Forest:    ~89% accuracy

════════════════════════════════════════════════════════════
🔐 SECURITY FEATURES
════════════════════════════════════════════════════════════

✓ Input Validation         - Sanitized inputs
✓ SQL Injection Prevention - Parametrized queries
✓ Thread-Safe Database     - threading.local()
✓ CORS Protection          - Flask/API protected

════════════════════════════════════════════════════════════
⚙️ SYSTEM REQUIREMENTS
════════════════════════════════════════════════════════════

Python:    3.7+
RAM:       2GB minimum (4GB recommended)
Disk:      500MB
OS:        Windows, macOS, Linux

════════════════════════════════════════════════════════════
📝 LICENSE & VERSION
════════════════════════════════════════════════════════════

Version:   2.0.0
License:   MIT
Status:    Production Ready
Updated:   January 2, 2026

════════════════════════════════════════════════════════════
        """
        
        content_text.insert(tk.END, doc_content)
        content_text.config(state=tk.DISABLED)


def main():
    """Main function"""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    root = tk.Tk()
    app = LauncherGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
