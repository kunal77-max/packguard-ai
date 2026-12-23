"""Generates samples/powerfuel_bar.pdf: a text-layer packaging proof with deliberate problems.
   python samples/make_powerfuel_pdf.py"""
import os, sys
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A5


def build(path, batch=False):
    c = canvas.Canvas(path, pagesize=A5)
    w, h = A5
    # page 1: front
    c.setFont("Helvetica-Bold", 30); c.drawString(30, h - 90, "PowerFuel")
    c.setFont("Helvetica-Bold", 20); c.drawString(30, h - 120, "Protein Bar")
    c.setFont("Helvetica-Bold", 16); c.drawString(30, h - 170, "15g Protein")
    c.setFont("Helvetica", 12); c.drawString(30, h - 195, "No Added Sugar")
    c.showPage()
    # page 2: back
    y = h - 40
    c.setFont("Helvetica-Bold", 9); c.drawString(24, y, "Ingredients:"); c.setFont("Helvetica", 9)
    c.drawString(80, y, "Whey Protein, Peanuts, Glucose Syrup,"); y -= 12
    c.drawString(24, y, "Sugar, Cocoa Butter, Soy Lecithin."); y -= 16
    c.drawString(24, y, "Allergen Declaration: Contains Milk"); y -= 22
    c.setFont("Helvetica-Bold", 9); c.drawString(24, y, "NUTRITIONAL INFORMATION"); y -= 14
    c.drawString(24, y, "Nutrients"); c.drawString(150, y, "Per 100 g"); c.drawString(215, y, "RDA % per serve"); y -= 4
    c.line(24, y, 300, y); y -= 12; c.setFont("Helvetica", 9)
    for name, v, r in [("Energy (kcal)", "400", "4.0"), ("Protein (g)", "9.0", "-"), ("Carbohydrate (g)", "40.0", "-"),
                       ("Total Sugars (g)", "20.0", "-"), ("Added Sugars (g)", "12.0", "-"), ("Total Fat (g)", "22.7", "6.5"),
                       ("Saturated Fat (g)", "8.0", "7.0"), ("Trans Fat (g)", "0.0", "0.0"),
                       ("Cholesterol (mg)", "0.0", "-"), ("Sodium (mg)", "150.0", "1.5")]:
        c.drawString(24, y, name); c.drawString(160, y, v); c.drawString(230, y, r); y -= 13
    y -= 8
    if batch:
        c.drawString(24, y, "BATCH No.:"); c.drawString(110, y, "PF2601A"); y -= 13
    c.drawString(24, y, "MFD:"); c.drawString(110, y, "10/08/2026"); y -= 13
    c.drawString(24, y, "USE BY:"); c.drawString(110, y, "10/02/2027"); y -= 13
    c.drawString(24, y, "MRP:"); c.drawString(110, y, "99.00"); y -= 13
    c.drawString(24, y, "NET WEIGHT:"); c.drawString(110, y, "60g"); y -= 18
    c.drawString(24, y, "FSSAI Lic. No. 10020022000123"); y -= 13
    c.drawString(24, y, "Customer care: 1800-123-4567, care@powerfuel.example")
    c.showPage(); c.save()
    return path


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "powerfuel_bar.pdf")
    print(build(out))
