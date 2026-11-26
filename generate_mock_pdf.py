from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(0, 10, 'DEPARTMENT OF TECHNICAL EDUCATION, GOVT OF RAJASTHAN', 0, 1, 'C')
        self.set_font('helvetica', 'I', 12)
        self.cell(0, 10, 'B.Tech Admission Circular 2026-27', 0, 1, 'C')
        self.ln(10)

    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 14)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)

    def chapter_body(self, text):
        self.set_font('helvetica', '', 12)
        self.multi_cell(0, 7, text)
        self.ln(6)

pdf = PDF()
pdf.add_page()

# 1. Eligibility
pdf.chapter_title('1. Eligibility Criteria for B.Tech Admissions')
pdf.chapter_body(
    "Candidates must have passed 10+2 examination with Physics and Mathematics as compulsory subjects "
    "along with one of the Chemistry/Biotechnology/Biology/Technical Vocational subject. "
    "General category candidates must secure at least 45% marks in the above subjects taken together. "
    "For reserved category candidates belonging to SC/ST/OBC (Non creamy layer)/MBC (Non creamy layer) "
    "of Rajasthan state, the minimum marks required is 40%. "
    "Candidates must have a valid JEE Main 2026 rank."
)

# 2. Admission Process & Counselling
pdf.chapter_title('2. Admission Process (REAP 2026)')
pdf.chapter_body(
    "Admissions will be strictly made through Rajasthan Engineering Admission Process (REAP) 2026. "
    "The counseling process includes online registration, choice filling, document verification, and seat allotment. "
    "Candidates must register on the official REAP portal (reap2026.rajasthan.gov.in) before the application deadline. "
    "Allotment of seats will be based on the merit list prepared using JEE Main scores (primary) and 12th board marks (secondary)."
)

# 3. Important Dates & Deadlines
pdf.chapter_title('3. Important Dates & Application Deadline')
pdf.chapter_body(
    "Commencement of online application: 15th May 2026\n"
    "Last date to fill online application: 30th June 2026\n"
    "Last date for choice filling and locking: 5th July 2026\n"
    "First round of seat allotment: 15th July 2026\n"
    "Document verification and reporting to allotted institutes: 18th July to 25th July 2026."
)

# 4. Fees Structure
pdf.chapter_title('4. Fee Structure')
pdf.chapter_body(
    "The application fee for REAP 2026 counseling is Rs. 295 (non-refundable). "
    "The tuition fee for government engineering colleges is approximately Rs. 60,000 per annum. "
    "For private affiliated colleges, the tuition fee ranges from Rs. 75,000 to Rs. 95,000 per annum as decided by the fee regulatory committee. "
    "A one-time caution money deposit of Rs. 7,500 (refundable) must be paid at the time of admission."
)

# 5. Documents Required
pdf.chapter_title('5. Documents Required at the Time of Reporting')
pdf.chapter_body(
    "1. Printout of REAP 2026 Seat Allotment Letter.\n"
    "2. 10th and 12th original mark sheets and passing certificates.\n"
    "3. JEE Main 2026 Scorecard.\n"
    "4. Domicile Certificate (if applicable).\n"
    "5. Caste/Category Certificate (if claiming reservation).\n"
    "6. Income Certificate for TFWS (Tuition Fee Waiver Scheme) candidates.\n"
    "7. Migration Certificate and Transfer Certificate (TC)."
)

# 6. Reservation Policy
pdf.chapter_title('6. Reservation Policy')
pdf.chapter_body(
    "Reservation of seats is as per the policy of the Government of Rajasthan. "
    "16% seats are reserved for SC candidates, 12% for ST candidates, 21% for OBC (NCL), and 5% for MBC (NCL). "
    "Additionally, 10% seats are reserved for Economically Weaker Sections (EWS). "
    "There is also a horizontal reservation of 5% for Persons with Disabilities (PwD) and 25% for women candidates across all categories."
)

# 7. Contact Information
pdf.chapter_title('7. Contact Information and Support')
pdf.chapter_body(
    "For any queries regarding the admission process, candidates can contact the centralized helpdesk:\n"
    "Email: support.reap2026@rajasthan.gov.in\n"
    "Helpline Number: 0141-2706001 (Available 10 AM to 5 PM, Mon-Sat)\n"
    "Address: Department of Technical Education, W-6 Residency Road, Jodhpur, Rajasthan - 342032."
)

pdf_file_path = "c:/Users/manik/Downloads/CP 1/admission-chatbot/data/raw/official_pdfs/official_circular_2026.pdf"
pdf.output(pdf_file_path)
print(f"Generated mock PDF at {pdf_file_path}")
