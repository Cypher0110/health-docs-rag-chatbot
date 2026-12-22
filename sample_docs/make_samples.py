"""Create the sample PDFs. Riverside Clinic is fictional and nothing here is medical advice."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

DOCS = {
    "patient-guide.pdf": [
        ("Appointments", [
            "Riverside Clinic is open Monday to Friday from 8:00 to 18:00, and on Saturday from 9:00 to 13:00. The clinic is closed on Sundays and public holidays.",
            "You can book an appointment online, by phone on 555-0142 or at the front desk. New patients should arrive 15 minutes early to complete a registration form.",
            "To cancel or move an appointment, tell us at least 24 hours before it starts. Missed appointments without notice are charged a fee of 20 dollars.",
            "Video appointments last 15 minutes and are available on weekday afternoons. You will receive a private link by email one hour before the call.",
        ]),
        ("Before your visit", [
            "Bring a photo ID, your insurance card and a list of the medicines you take. Parents or guardians must attend with patients under 16.",
            "An interpreter is available at no cost. Please request one when you book, at least three working days before your visit.",
            "Free parking is available behind the building for up to two hours. The entrance on Mill Street has step-free access and an elevator.",
        ]),
        ("Prescriptions and records", [
            "Repeat prescriptions take two working days to prepare. Request them through the patient portal or at the pharmacy desk.",
            "You can download your medical records from the patient portal. Paper copies cost 5 dollars and are ready within ten working days.",
            "We never share your records with an employer without your written consent.",
        ]),
    ],
    "lab-and-imaging.pdf": [
        ("Blood tests", [
            "The laboratory is open for blood tests from 7:30 to 11:00 on weekdays. No appointment is needed, but you must bring your request form.",
            "If your request form says fasting, do not eat for 8 hours before the blood test. You may drink plain water. Ask your doctor before changing any medicine.",
            "Most blood test results are ready in two working days. Your doctor reviews them first, and then they appear in the patient portal.",
        ]),
        ("Imaging", [
            "X-rays are done without an appointment between 9:00 and 16:00. Ultrasound and MRI scans must be booked in advance.",
            "Tell the imaging team before an MRI scan if you have a pacemaker, a metal implant or could be pregnant.",
            "An MRI scan takes 30 to 45 minutes. You may bring one person with you to the waiting area.",
        ]),
    ],
    "billing-and-insurance.pdf": [
        ("Paying for care", [
            "We accept cash, debit cards, credit cards and bank transfer. Payment is due on the day of your visit unless your insurer pays us directly.",
            "A standard consultation costs 60 dollars and a follow-up within 14 days costs 30 dollars.",
            "If you cannot pay the full amount, ask for a payment plan. Plans run for up to six months and carry no interest.",
        ]),
        ("Insurance", [
            "We work directly with Northwind Health and Contoso Care. With any other insurer, pay first and send them your receipt for a refund.",
            "Some insurers need pre-approval before an MRI scan. Our billing team can send the request, which usually takes five working days.",
            "To question a bill, email billing@riverside.example within 30 days. We reply within three working days.",
        ]),
    ],
}


def main() -> None:
    styles = getSampleStyleSheet()
    for name, pages in DOCS.items():
        story = []
        for number, (title, paragraphs) in enumerate(pages):
            if number:
                story.append(PageBreak())
            story += [Paragraph(f"{title}.", styles["Heading1"]), Spacer(1, 8)]
            for text in paragraphs:
                story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
        path = Path(__file__).with_name(name)
        SimpleDocTemplate(str(path), pagesize=A4, title=name, invariant=1, pageCompression=0).build(story)
        path.write_bytes(path.read_bytes().replace(b"\x93\x8c\x8b\x9e", b"text", 1))  # keep the file plain ASCII


if __name__ == "__main__":
    main()
