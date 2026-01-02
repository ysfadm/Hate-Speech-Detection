"""
Analytics Module for generating visualizations and statistics
Includes charts, graphs, and performance metrics
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # Use Tkinter backend
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class AnalyticsManager:
    """Manages analytics, visualizations, and statistics"""
    
    def __init__(self, output_dir='analytics'):
        """
        Initialize analytics manager
        
        Args:
            output_dir (str): Directory for analytics output
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set matplotlib style
        plt.style.use('seaborn-v0_8-darkgrid')
    
    # ====== Confidence Distribution ======
    def plot_confidence_distribution(self, results, save=False):
        """
        Plot confidence score distribution
        
        Args:
            results (list): List of result dictionaries
            save (bool): Whether to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        confidences = [r.get('confidence', 0) for r in results]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(confidences, bins=20, color='#2196F3', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Confidence Score Distribution', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_conf = np.mean(confidences)
        ax.axvline(mean_conf, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_conf:.2f}')
        ax.legend()
        
        if save:
            filename = self.output_dir / f"confidence_distribution_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            return str(filename)
        
        return fig
    
    # ====== Classification Statistics ======
    def plot_classification_stats(self, results, save=False):
        """
        Plot classification statistics
        
        Args:
            results (list): List of result dictionaries
            save (bool): Whether to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        hate_count = sum(1 for r in results if r.get('prediction') == 1 or str(r.get('prediction')).upper() == 'HATE')
        clean_count = len(results) - hate_count
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Pie chart
        labels = ['Clean Text', 'Hate Speech']
        sizes = [clean_count, hate_count]
        colors = ['#4CAF50', '#f44336']
        explode = (0.05, 0.05)
        
        ax1.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
                shadow=True, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax1.set_title('Classification Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        bars = ax2.bar(labels, sizes, color=colors, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title('Classification Counts', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"classification_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            return str(filename)
        
        return fig
    
    # ====== Batch Processing Metrics ======
    def plot_batch_metrics(self, batch_results, save=False):
        """
        Plot batch processing metrics
        
        Args:
            batch_results (list): List of batch result dictionaries
            save (bool): Whether to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        if not batch_results:
            return None
        
        # Extract batch information
        batch_names = [r.get('batch_name', f'Batch {i+1}') for i, r in enumerate(batch_results)]
        accuracies = [r.get('accuracy', 0) for r in batch_results]
        precisions = [r.get('precision', 0) for r in batch_results]
        recalls = [r.get('recall', 0) for r in batch_results]
        f1_scores = [r.get('f1_score', 0) for r in batch_results]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(batch_names))
        width = 0.2
        
        bars1 = ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#2196F3')
        bars2 = ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#4CAF50')
        bars3 = ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#FF9800')
        bars4 = ax.bar(x + 1.5*width, f1_scores, width, label='F1 Score', color='#9C27B0')
        
        ax.set_xlabel('Batch', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Batch Processing Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(batch_names)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.1)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"batch_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            return str(filename)
        
        return fig
    
    # ====== Model Performance Dashboard ======
    def create_performance_dashboard(self, model_metrics, save=False):
        """
        Create model performance dashboard
        
        Args:
            model_metrics (dict): Dictionary with performance metrics
            save (bool): Whether to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # 1. Confusion Matrix (if available)
        if 'confusion_matrix' in model_metrics:
            ax1 = fig.add_subplot(gs[0, 0])
            cm = model_metrics['confusion_matrix']
            im = ax1.imshow(cm, interpolation='nearest', cmap='Blues')
            ax1.set_title('Confusion Matrix', fontweight='bold')
            ax1.set_ylabel('Actual', fontweight='bold')
            ax1.set_xlabel('Predicted', fontweight='bold')
            
            # Add text annotations
            for i in range(2):
                for j in range(2):
                    ax1.text(j, i, str(cm[i][j]), ha='center', va='center', color='white', fontweight='bold')
            
            ax1.set_xticks([0, 1])
            ax1.set_yticks([0, 1])
            ax1.set_xticklabels(['Clean', 'Hate'])
            ax1.set_yticklabels(['Clean', 'Hate'])
        
        # 2. Metrics Bar Chart
        ax2 = fig.add_subplot(gs[0, 1])
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1']
        metrics_values = [
            model_metrics.get('accuracy', 0),
            model_metrics.get('precision', 0),
            model_metrics.get('recall', 0),
            model_metrics.get('f1_score', 0) or model_metrics.get('f1', 0)
        ]
        
        colors_metrics = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
        bars = ax2.bar(metrics_names, metrics_values, color=colors_metrics, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Score', fontweight='bold')
        ax2.set_title('Performance Metrics', fontweight='bold')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # 3. ROC-like visualization (if thresholds available)
        ax3 = fig.add_subplot(gs[1, :])
        if 'thresholds' in model_metrics and 'tpr' in model_metrics and 'fpr' in model_metrics:
            ax3.plot(model_metrics['fpr'], model_metrics['tpr'], 'b-', linewidth=2, label='ROC Curve')
            ax3.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
            ax3.set_xlabel('False Positive Rate', fontweight='bold')
            ax3.set_ylabel('True Positive Rate', fontweight='bold')
            ax3.set_title('ROC Curve', fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. Summary Text
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('off')
        
        summary_text = f"""
        MODEL PERFORMANCE SUMMARY
        
        Accuracy:   {model_metrics.get('accuracy', 0):.4f}
        Precision:  {model_metrics.get('precision', 0):.4f}
        Recall:     {model_metrics.get('recall', 0):.4f}
        F1 Score:   {model_metrics.get('f1', 0):.4f}
        
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        
        ax4.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        if save:
            filename = self.output_dir / f"performance_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            return str(filename)
        
        return fig
    
    # ====== Time Series Analysis ======
    def plot_time_series(self, history_data, save=False):
        """
        Plot time series of analyses
        
        Args:
            history_data (list): List of historical data dictionaries with timestamps
            save (bool): Whether to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        if not history_data:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        timestamps = range(len(history_data))
        hate_values = [1 if r.get('result') == 'HATE SPEECH' else 0 for r in history_data]
        confidences = [r.get('confidence', 0) for r in history_data]
        
        ax2 = ax.twinx()
        
        # Plot confidence as line
        line = ax2.plot(timestamps, confidences, 'o-', color='#FF5722', linewidth=2, markersize=6, label='Confidence')
        ax2.set_ylabel('Confidence Score', fontsize=12, fontweight='bold', color='#FF5722')
        ax2.tick_params(axis='y', labelcolor='#FF5722')
        ax2.set_ylim(0, 1)
        
        # Plot classifications as scatter
        hate_indices = [i for i, v in enumerate(hate_values) if v == 1]
        clean_indices = [i for i, v in enumerate(hate_values) if v == 0]
        
        ax.scatter(clean_indices, [0]*len(clean_indices), color='#4CAF50', s=100, alpha=0.6, label='Clean')
        ax.scatter(hate_indices, [1]*len(hate_indices), color='#f44336', s=100, alpha=0.6, label='Hate')
        
        ax.set_xlabel('Analysis #', fontsize=12, fontweight='bold')
        ax.set_ylabel('Classification', fontsize=12, fontweight='bold')
        ax.set_title('Analysis Time Series', fontsize=14, fontweight='bold')
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Clean', 'Hate'])
        ax.grid(True, alpha=0.3)
        
        # Legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"time_series_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            return str(filename)
        
        return fig


def create_canvas(figure, parent):
    """
    Create Tkinter canvas from matplotlib figure
    
    Args:
        figure: matplotlib.figure.Figure
        parent: Tkinter parent widget
        
    Returns:
        FigureCanvasTkAgg: Canvas widget
    """
    if not MATPLOTLIB_AVAILABLE:
        return None
    
    canvas = FigureCanvasTkAgg(figure, master=parent)
    canvas.draw()
    return canvas
