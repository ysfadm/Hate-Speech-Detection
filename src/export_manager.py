"""
Export Module for generating reports and exporting analysis results
Supports PDF, Excel, CSV, and JSON formats
"""

import json
import csv
from datetime import datetime
from pathlib import Path
import pandas as pd

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
    from reportlab.lib.units import inch
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


class ExportManager:
    """Handles export of analysis results in various formats"""
    
    def __init__(self, output_dir='exports'):
        """
        Initialize export manager
        
        Args:
            output_dir (str): Directory for export files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_filename(self, base_name, extension):
        """Generate unique filename with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"{base_name}_{timestamp}.{extension}"
    
    # ====== CSV Export ======
    def export_to_csv(self, results, filename=None):
        """
        Export results to CSV format
        
        Args:
            results (list): List of result dictionaries
            filename (str): Output filename
            
        Returns:
            str: Path to exported file
        """
        if filename is None:
            filename = self._get_filename('results', 'csv')
        else:
            filename = self.output_dir / filename
        
        if results:
            df = pd.DataFrame(results)
            df.to_csv(filename, index=False, encoding='utf-8')
        
        return str(filename)
    
    # ====== Excel Export ======
    def export_to_excel(self, results, filename=None):
        """
        Export results to Excel format
        
        Args:
            results (list): List of result dictionaries
            filename (str): Output filename
            
        Returns:
            str: Path to exported file
        """
        if filename is None:
            filename = self._get_filename('results', 'xlsx')
        else:
            filename = self.output_dir / filename
        
        if results:
            df = pd.DataFrame(results)
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Analysis Results')
                
                # Format the worksheet
                worksheet = writer.sheets['Analysis Results']
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = (max_length + 2)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
        
        return str(filename)
    
    # ====== JSON Export ======
    def export_to_json(self, results, filename=None):
        """
        Export results to JSON format
        
        Args:
            results (list): List of result dictionaries
            filename (str): Output filename
            
        Returns:
            str: Path to exported file
        """
        if filename is None:
            filename = self._get_filename('results', 'json')
        else:
            filename = self.output_dir / filename
        
        data = {
            'timestamp': datetime.now().isoformat(),
            'total_results': len(results),
            'results': results
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return str(filename)
    
    # ====== PDF Export ======
    def export_to_pdf(self, results, filename=None, title='Analysis Report'):
        """
        Export results to PDF format
        
        Args:
            results (list): List of result dictionaries
            filename (str): Output filename
            title (str): Report title
            
        Returns:
            str: Path to exported file
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError("reportlab is required for PDF export. Install with: pip install reportlab")
        
        if filename is None:
            filename = self._get_filename('report', 'pdf')
        else:
            filename = self.output_dir / filename
        
        # Create PDF
        doc = SimpleDocTemplate(str(filename), pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1976D2'),
            spaceAfter=30,
            alignment=1
        )
        story.append(Paragraph(title, title_style))
        story.append(Spacer(1, 0.3*inch))
        
        # Metadata
        metadata_text = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>Total Results: {len(results)}"
        story.append(Paragraph(metadata_text, styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        # Statistics
        if results:
            hate_count = sum(1 for r in results if r.get('prediction') == 1 or r.get('prediction') == 'HATE')
            clean_count = len(results) - hate_count
            
            stats_text = f"""
            <b>Statistics:</b><br/>
            Total Analyzed: {len(results)}<br/>
            Hate Speech Detected: {hate_count} ({hate_count/len(results)*100:.1f}%)<br/>
            Clean Text: {clean_count} ({clean_count/len(results)*100:.1f}%)
            """
            story.append(Paragraph(stats_text, styles['Normal']))
            story.append(Spacer(1, 0.3*inch))
        
        # Results table
        if results:
            table_data = [['Text', 'Prediction', 'Confidence']]
            
            for result in results[:50]:  # Limit to 50 rows for PDF
                text = str(result.get('text', ''))[:50]
                pred = str(result.get('prediction', 'N/A'))
                conf = f"{result.get('confidence', 0):.2%}"
                table_data.append([text, pred, conf])
            
            table = Table(table_data, colWidths=[3*inch, 1.5*inch, 1.5*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1976D2')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')])
            ]))
            story.append(table)
        
        # Build PDF
        doc.build(story)
        
        return str(filename)
    
    # ====== Statistics Summary ======
    def generate_statistics_report(self, results):
        """
        Generate statistics summary
        
        Args:
            results (list): List of result dictionaries
            
        Returns:
            dict: Statistics dictionary
        """
        if not results:
            return {
                'total': 0,
                'hate_speech': 0,
                'clean_text': 0,
                'hate_percentage': 0,
                'clean_percentage': 0,
                'avg_confidence': 0,
            }
        
        hate_count = 0
        clean_count = 0
        total_confidence = 0
        
        for result in results:
            pred = result.get('prediction')
            
            if isinstance(pred, int):
                if pred == 1:
                    hate_count += 1
                else:
                    clean_count += 1
            elif isinstance(pred, str):
                if pred.upper() == 'HATE':
                    hate_count += 1
                else:
                    clean_count += 1
            
            total_confidence += result.get('confidence', 0)
        
        return {
            'total': len(results),
            'hate_speech': hate_count,
            'clean_text': clean_count,
            'hate_percentage': (hate_count / len(results) * 100) if results else 0,
            'clean_percentage': (clean_count / len(results) * 100) if results else 0,
            'avg_confidence': (total_confidence / len(results)) if results else 0,
        }
    
    # ====== Multi-format Export ======
    def export_all_formats(self, results, base_name='analysis'):
        """
        Export results in all formats simultaneously
        
        Args:
            results (list): List of result dictionaries
            base_name (str): Base filename
            
        Returns:
            dict: Paths to all exported files
        """
        export_paths = {}
        
        try:
            export_paths['csv'] = self.export_to_csv(results, f"{base_name}.csv")
        except Exception as e:
            export_paths['csv'] = f"Error: {e}"
        
        try:
            export_paths['excel'] = self.export_to_excel(results, f"{base_name}.xlsx")
        except Exception as e:
            export_paths['excel'] = f"Error: {e}"
        
        try:
            export_paths['json'] = self.export_to_json(results, f"{base_name}.json")
        except Exception as e:
            export_paths['json'] = f"Error: {e}"
        
        try:
            export_paths['pdf'] = self.export_to_pdf(results, f"{base_name}.pdf")
        except Exception as e:
            export_paths['pdf'] = f"Error: {e}"
        
        return export_paths


class AnalysisReportGenerator:
    """Generate detailed analysis reports"""
    
    @staticmethod
    def create_report(results, title='Hate Speech Detection Analysis Report'):
        """
        Create a detailed text report
        
        Args:
            results (list): List of result dictionaries
            title (str): Report title
            
        Returns:
            str: Report text
        """
        report = f"\n{'='*70}\n"
        report += f"{title:^70}\n"
        report += f"{'='*70}\n\n"
        
        report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += f"Total Results: {len(results)}\n\n"
        
        # Statistics
        manager = ExportManager()
        stats = manager.generate_statistics_report(results)
        
        report += "STATISTICS\n"
        report += "-" * 70 + "\n"
        report += f"Total Analyzed:        {stats['total']}\n"
        report += f"Hate Speech Detected:  {stats['hate_speech']} ({stats['hate_percentage']:.1f}%)\n"
        report += f"Clean Text:            {stats['clean_text']} ({stats['clean_percentage']:.1f}%)\n"
        report += f"Average Confidence:    {stats['avg_confidence']:.2%}\n\n"
        
        # Detailed results
        report += "DETAILED RESULTS\n"
        report += "-" * 70 + "\n"
        report += f"{'#':<5} {'Text':<40} {'Result':<10} {'Confidence':<10}\n"
        report += "-" * 70 + "\n"
        
        for idx, result in enumerate(results, 1):
            text = str(result.get('text', ''))[:35]
            pred = str(result.get('prediction', 'N/A'))
            conf = f"{result.get('confidence', 0):.1%}"
            report += f"{idx:<5} {text:<40} {pred:<10} {conf:<10}\n"
        
        report += "\n" + "="*70 + "\n"
        
        return report
