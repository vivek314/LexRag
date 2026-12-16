"""Creates web/sample-handbook.pdf, a made-up staff handbook for the demo."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=15, leading=20, spaceBefore=14, spaceAfter=6)
T = ParagraphStyle("t", parent=H, fontSize=26, leading=32)
P = ParagraphStyle("p", fontName="Helvetica", fontSize=10.5, leading=15.5, spaceAfter=7)
PAGES = [
    [(T, "Marlow Freight staff handbook"), (P, "Sample document. Marlow Freight is a made-up company, created for this demo. Version 4, effective 1 July 2026."),
     (H, "1. Working hours"), (P, "Standard hours are 9:30 am to 6:30 pm, Monday to Friday, with a one-hour lunch break. Core hours, when everyone must be reachable, are 11 am to 4 pm."),
     (P, "Warehouse teams work in shifts. The shift roster is published every Thursday for the following week. Swaps must be agreed with the shift lead at least 24 hours ahead."),
     (H, "2. Working from home"), (P, "Office staff may work from home up to 2 days a week. Choose the days with your manager and mark them in the team calendar by Friday of the week before."),
     (P, "New joiners work from the office for their first 60 days. Warehouse and dispatch roles cannot be done from home.")],
    [(H, "3. Leave"), (P, "Full-time staff receive 21 days of paid leave each calendar year, plus 10 public holidays. Leave builds up at 1.75 days a month."),
     (P, "Up to 8 unused days carry over to the next year. Carried-over days must be used by 31 March or they lapse. Unused leave is not paid out, except when you leave the company."),
     (P, "Sick leave is separate: 10 paid days a year. A doctor's note is needed for absences of 3 or more days in a row."),
     (P, "Parental leave is 26 weeks for the birthing parent and 4 weeks for the other parent, at full pay."),
     (H, "4. Notice period"), (P, "The notice period is 30 days during probation and 60 days after it. Probation lasts 6 months.")],
    [(H, "5. Expenses and purchases"), (P, "Claim expenses in the finance portal within 30 days of spending. Claims without a receipt are refused above Rs 500."),
     (P, "Who approves a purchase depends on its value. Up to Rs 10,000: your team lead. From Rs 10,001 to Rs 50,000: your department head. Above Rs 50,000: the finance director, with two supplier quotes."),
     (P, "Laptops are replaced every 4 years. A laptop request counts as a purchase and follows the same approval limits."),
     (P, "Travel: economy class for flights under 6 hours. The hotel limit is Rs 6,500 a night in metro cities and Rs 4,000 elsewhere."),
     (H, "6. Shipments and customer claims"), (P, "Log every damaged shipment in the claims system within 24 hours, with at least 3 photos. Customers must report hidden damage within 7 days of delivery."),
     (P, "Refunds up to Rs 15,000 can be approved by a customer care lead. Larger refunds go to the operations manager.")],
    [(H, "7. Data and devices"), (P, "Never share passwords. Two-step sign-in is required on email, the finance portal and the shipment tracker. Report a lost laptop or phone to IT within 2 hours, at any time of day."),
     (P, "Customer addresses and phone numbers may only be used to deliver a shipment. They must not be copied to personal devices."),
     (H, "8. Raising a concern"), (P, "Speak to your manager or the people team. If you prefer, use the confidential line, which is answered by an outside firm. Nobody may be treated unfairly for raising a concern in good faith.")],
]


def build(path):
    story = []
    for i, page in enumerate(PAGES):
        story += [PageBreak()] if i else []
        for style, text in page:
            story += [Paragraph(text, style), Spacer(1, 1)]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=64, rightMargin=64, topMargin=60, title="Marlow Freight staff handbook (sample)").build(story)


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent / "web" / "sample-handbook.pdf")
