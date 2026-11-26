import os
from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(0, 10, 'DEPARTMENT OF TECHNICAL EDUCATION, GOVT OF RAJASTHAN', 0, 1, 'C')
        self.ln(5)

    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 14)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)

    def chapter_body(self, text):
        self.set_font('helvetica', '', 12)
        self.multi_cell(0, 7, text)
        self.ln(6)

def create_pdf(filename, title, body):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font('helvetica', 'I', 12)
    pdf.cell(0, 10, title, 0, 1, 'C')
    pdf.ln(10)
    
    pdf.chapter_title('Official Notification')
    pdf.chapter_body(body)
    
    pdf.output(filename)

# Ensure directory exists
out_dir = os.path.join("data", "sample_pdfs")
os.makedirs(out_dir, exist_ok=True)

documents = [
    {
        "filename": "fee_structure_2026.pdf",
        "title": "B.Tech Fee Structure 2026-27",
        "body": "The tuition fee for government engineering colleges is fixed at Rs. 60,000 per annum. For private affiliated colleges, the fee regulatory committee has set the tuition fee range from Rs. 75,000 to Rs. 95,000 per annum. In addition, an NBA accreditation fee of Rs. 3000 is applicable for accredited branches. Hostel fees are separate and range from Rs. 40,000 to Rs. 65,000 per year."
    },
    {
        "filename": "eligibility_criteria.pdf",
        "title": "B.Tech Eligibility Guidelines",
        "body": "Candidates must have passed 10+2 with Physics and Mathematics as mandatory subjects. They must secure at least 45% (40% for reserved categories). A valid JEE Main 2026 rank is mandatory for out-of-state candidates, while Rajasthan domiciles can also be admitted based on 12th board merit if JEE seats remain vacant."
    },
    {
        "filename": "counselling_schedule.pdf",
        "title": "REAP 2026 Counselling Schedule",
        "body": "Registration starts on 15th May 2026. Choice filling ends on 5th July 2026. First round allotment will be published on 15th July 2026. Upward movement round will be held on 28th July 2026. Spot round (if seats are vacant) will be conducted at institute level from 10th August to 14th August 2026."
    },
    {
        "filename": "document_checklist.pdf",
        "title": "Mandatory Documents for Admission",
        "body": "Candidates must bring the original and two sets of photocopies of: 10th mark sheet, 12th mark sheet, JEE Main scorecard, Domicile certificate, Caste certificate (if applicable), Medical fitness certificate, and Transfer Certificate. Anti-ragging affidavit must be submitted online."
    },
    {
        "filename": "reservation_policy.pdf",
        "title": "Seat Reservation Policy",
        "body": "Reservation quotas: SC - 16%, ST - 12%, OBC (NCL) - 21%, MBC (NCL) - 5%, EWS - 10%. Additionally, a horizontal reservation of 25% is maintained for women candidates in all respective categories. 3% seats are reserved for ex-servicemen dependents."
    },
    {
        "filename": "hostel_facilities.pdf",
        "title": "Hostel Accommodation Guidelines",
        "body": "Hostel seats are limited and allotted strictly on a merit and distance basis. First-year students are given priority for on-campus hostels. The annual mess charges (Rs. 35,000) must be paid in advance. Use of electrical appliances like heaters is strictly prohibited."
    },
    {
        "filename": "scholarship_schemes.pdf",
        "title": "State Scholarship Schemes",
        "body": "The Chief Minister Higher Education Scholarship offers Rs. 5000 per annum to meritorious students of poor economic backgrounds. Additionally, the Samaj Kalyan Vibhag provides full tuition fee reimbursement for SC/ST/OBC students whose family income is below Rs. 2.5 Lakhs per annum."
    },
    {
        "filename": "seat_matrix.pdf",
        "title": "Institute-wise Seat Matrix",
        "body": "Out of total intake, 70% seats are reserved for Rajasthan state candidates, 15% for out-of-state candidates (via JEE Main), and 15% are management quota seats for private institutions. Government colleges do not have management quota seats."
    },
    {
        "filename": "tfws_guidelines.pdf",
        "title": "Tuition Fee Waiver Scheme (TFWS)",
        "body": "Under TFWS, 5% supernumerary seats are available. Candidates whose parents' annual income is less than Rs. 8 Lakhs are eligible. These candidates are fully exempted from paying the tuition fee, but must pay development and university fees."
    },
    {
        "filename": "lateral_entry_btech.pdf",
        "title": "LEEP 2026 - Lateral Entry Admission",
        "body": "Diploma holders and B.Sc graduates can apply for direct admission to the 2nd year (3rd semester) of B.Tech through LEEP 2026. The candidate must have secured a minimum of 45% marks in their qualifying examination."
    }
]

for doc in documents:
    filepath = os.path.join(out_dir, doc["filename"])
    create_pdf(filepath, doc["title"], doc["body"])

print(f"Successfully generated {len(documents)} mock PDFs in {out_dir}")
