import csv
import os
from fpdf import FPDF
from .database import get_all_inspections, get_inspection_by_id

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.set_text_color(255, 140, 0) # Orange
        self.cell(0, 10, 'PPE Compliance Auditor Report', 0, 1, 'C')
        self.set_text_color(0, 0, 0)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_csv_report(user_id=None):
    """Generates a CSV report of inspections (filtered by user_id if provided)."""
    csv_path = os.path.join(REPORTS_DIR, 'inspections_report.csv')
    inspections = get_all_inspections(user_id=user_id)
    
    with open(csv_path, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['Inspection ID', 'Timestamp', 'Image/Video Name', 'Total Persons', 
                         'Compliant Workers', 'Non-Compliant Workers', 'Compliance %',
                         'Avg Safety Score', 'High Risk', 'Critical Risk', 
                         'Ambiguous', 'Processing Time (ms)', 'Model'])
        
        for record in inspections:
            writer.writerow([
                record.get('id', ''),
                record.get('timestamp', ''),
                record.get('image_name', '') or record.get('video_filename', ''),
                record.get('total_persons', 0),
                record.get('compliant_workers', 0),
                record.get('non_compliant_workers', 0),
                record.get('compliance_percentage', 0.0),
                record.get('average_safety_score', 0.0),
                record.get('high_risk_workers', 0),
                record.get('critical_risk_workers', 0),
                record.get('ambiguous_associations', 0),
                record.get('inference_time_ms', 0) or record.get('video_processing_time_ms', 0),
                record.get('model_name', 'unknown')
            ])
            
    return csv_path

def generate_excel_report(user_id=None):
    """Generates an Excel report of inspections (filtered by user_id if provided)."""
    try:
        from openpyxl import Workbook
    except ImportError:
        return None
        
    excel_path = os.path.join(REPORTS_DIR, 'inspections_report.xlsx')
    inspections = get_all_inspections(user_id=user_id)
    
    wb = Workbook()
    ws = wb.active
    ws.title = "Inspections"
    
    headers = ['Inspection ID', 'Timestamp', 'Image/Video Name', 'Total Persons', 
               'Compliant Workers', 'Non-Compliant Workers', 'Compliance %',
               'Avg Safety Score', 'High Risk', 'Critical Risk', 
               'Ambiguous', 'Processing Time (ms)', 'Model']
    ws.append(headers)
    
    for record in inspections:
        ws.append([
            record.get('id', ''),
            record.get('timestamp', ''),
            record.get('image_name', '') or record.get('video_filename', ''),
            record.get('total_persons', 0) or record.get('tracked_workers', 0),
            record.get('compliant_workers', 0),
            record.get('non_compliant_workers', 0),
            record.get('compliance_percentage', 0.0),
            record.get('average_safety_score', 0.0),
            record.get('high_risk_workers', 0),
            record.get('critical_risk_workers', 0),
            record.get('ambiguous_associations', 0),
            record.get('inference_time_ms', 0) or record.get('video_processing_time_ms', 0),
            record.get('model_name', 'unknown')
        ])
        
    wb.save(excel_path)
    return excel_path

def generate_pdf_report(inspection_id=None):
    """Generates a PDF report. If inspection_id is provided, generates detailed report for it. Otherwise, summarizes all."""
    pdf = PDFReport()
    pdf.add_page()
    pdf.set_font('Arial', '', 12)
    
    if inspection_id:
        record = get_inspection_by_id(inspection_id)
        if not record:
            return None
            
        pdf_path = os.path.join(REPORTS_DIR, f'inspection_{inspection_id}_report.pdf')
        
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, 'Detailed Inspection Report', 0, 1)
        pdf.set_font('Arial', '', 12)
        
        pdf.cell(50, 10, f"Inspection ID:", border=0)
        pdf.cell(0, 10, str(record.get('id', '')), border=0, ln=1)
        
        pdf.cell(50, 10, f"Date/Time:", border=0)
        pdf.cell(0, 10, str(record.get('timestamp', '')), border=0, ln=1)
        
        pdf.cell(50, 10, f"Image Name:", border=0)
        pdf.cell(0, 10, str(record.get('image_name', '')), border=0, ln=1)
        
        pdf.cell(50, 10, f"Model:", border=0)
        pdf.cell(0, 10, str(record.get('model_name', 'unknown')), border=0, ln=1)
        
        pdf.cell(50, 10, f"Inference Time:", border=0)
        pdf.cell(0, 10, f"{record.get('inference_time_ms', 0)} ms", border=0, ln=1)
        
        pdf.cell(50, 10, f"Total Persons:", border=0)
        pdf.cell(0, 10, str(record.get('total_persons', 0)), border=0, ln=1)
        
        pdf.cell(50, 10, f"Compliant:", border=0)
        pdf.cell(0, 10, str(record.get('compliant_workers', 0)), border=0, ln=1)
        
        pdf.cell(50, 10, f"Non-Compliant:", border=0)
        pdf.cell(0, 10, str(record.get('non_compliant_workers', 0)), border=0, ln=1)
        
        pdf.cell(50, 10, f"Compliance %:", border=0)
        pdf.cell(0, 10, f"{record.get('compliance_percentage', 0.0)}%", border=0, ln=1)
        
        pdf.cell(50, 10, f"Avg Safety Score:", border=0)
        pdf.cell(0, 10, f"{record.get('average_safety_score', 0.0)}/100", border=0, ln=1)
        
        # We can also add the image if it exists
        if 'result_image_path' in record:
            img_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), record['result_image_path'].lstrip('/'))
            if os.path.exists(img_path):
                pdf.ln(5)
                pdf.cell(0, 10, 'Annotated Result:', 0, 1)
                pdf.image(img_path, w=150)
                
        # Worker breakdown
        if 'detailed_results' in record and record['detailed_results']:
            pdf.add_page()
            pdf.set_font('Arial', 'B', 14)
            pdf.cell(0, 10, 'Worker Breakdown', 0, 1)
            pdf.set_font('Arial', '', 10)
            
            for w in record['detailed_results']:
                pdf.set_font('Arial', 'B', 10)
                pdf.cell(0, 8, f"Worker #{w.get('worker_id', '?')} - Score: {w.get('safety_score')} - Risk: {w.get('risk_level')}", 0, 1)
                pdf.set_font('Arial', '', 10)
                if w.get('missing'):
                    pdf.cell(0, 6, f"  Missing: {', '.join(w['missing'])}", 0, 1)
                if w.get('ambiguous'):
                    pdf.cell(0, 6, f"  Ambiguous: {', '.join(w['ambiguous'])}", 0, 1)
                pdf.ln(2)
            
        pdf.output(pdf_path)
        return pdf_path
        
    else:
        # Generate summary report of all
        pdf_path = os.path.join(REPORTS_DIR, 'summary_report.pdf')
        inspections = get_all_inspections()
        
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, 'All Inspections Summary', 0, 1)
        pdf.set_font('Arial', '', 9)
        
        # Table Header
        pdf.cell(15, 10, 'ID', 1)
        pdf.cell(40, 10, 'Timestamp', 1)
        pdf.cell(15, 10, 'Total', 1)
        pdf.cell(15, 10, 'Comp', 1)
        pdf.cell(15, 10, 'Non', 1)
        pdf.cell(20, 10, 'Comp %', 1)
        pdf.cell(20, 10, 'Score', 1)
        pdf.cell(20, 10, 'Critical', 1)
        pdf.cell(20, 10, 'High', 1, 1)
        
        for record in inspections:
            pdf.cell(15, 10, str(record.get('id', '')), 1)
            pdf.cell(40, 10, str(record.get('timestamp', '')), 1)
            pdf.cell(15, 10, str(record.get('total_persons', 0)), 1)
            pdf.cell(15, 10, str(record.get('compliant_workers', 0)), 1)
            pdf.cell(15, 10, str(record.get('non_compliant_workers', 0)), 1)
            pdf.cell(20, 10, f"{record.get('compliance_percentage', 0.0)}%", 1)
            pdf.cell(20, 10, str(record.get('average_safety_score', 0.0)), 1)
            pdf.cell(20, 10, str(record.get('critical_risk_workers', 0)), 1)
            pdf.cell(20, 10, str(record.get('high_risk_workers', 0)), 1, 1)
            
        pdf.output(pdf_path)
        return pdf_path
