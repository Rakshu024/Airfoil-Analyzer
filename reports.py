from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FINDINGS = ROOT / "findings.txt"
STYLES = getSampleStyleSheet()

def text(value, style="BodyText"):
    return Paragraph(value,STYLES[style])

def table(csv_name):
    df = pd.read_csv(REPORTS / csv_name).round(3)
    t = Table([list(df.columns)] + df.astype(str).values.tolist())
    t.setStyle(TableStyle([
        ("GRID", (0,0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0,0), (-1, 0), colors.lightblue),
        ("FONTSIZE", (0,0), (-1,-1),8)
    ]))
    return t

def chart(name, width=360):
    path = FIGURES/ name
    w,h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height = width*h / w)

def main():
    story = [
        text("Airfoil Noise Prediction Report", "Title"),
        text("Data", "Heading2"),
        text("UCI Airfoil Self-Noise: 1,503 wind tunnels records with five"
                  " inputs. The target is scaled sound pressure level (dB)."),
        text("Key findings","Heading2")    
    ]
    for line in FINDINGS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            story.append(text("• " +line.strip()))

    story += [
        text("Model comparison (cross-validation, before tuning)", "Heading2"),
        table("model_comparison.csv"),
        text("Final model(test set)", "Heading2"),
        table("metrics.csv"), Spacer(1,12),
        chart("predicted_vs_measured.png"),
        chart("residuals.png"),
        chart("feature_importance.png"),
        text("Limitation", "Heading2"),
        text("The data covers NACA 0012 airfoils in wind tunnels tests, so the "
             "model should not be applied to tyres or other conditions.")
    ]
    out = REPORTS / "airfoil_report.pdf"
    SimpleDocTemplate(str(out)).build(story)
    print("Saved",out)

if __name__ =="__main__":
    main()
