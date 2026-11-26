import os
import sys
import csv
import random
import logging
from itertools import product

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Bootstrapping a massive dataset using combinatorial templates
# This simulates a "large web dataset" of thousands of examples.

TEMPLATES = {
    "eligibility": [
        (["What are", "Tell me", "I need to know", "Can you explain"], ["the eligibility criteria", "the qualifications", "the requirements"], ["for admission", "to apply", "for B.Tech", ""]),
        (["Am I", "Who is", "Are students"], ["eligible", "qualified"], ["for admission", "to apply", "for B.Tech", ""]),
        (["What is", "What's"], ["the minimum percentage", "the minimum score", "the cutoff marks"], ["required", "needed", "for 12th class", "for JEE"]),
        (["प्रवेश के लिए", "एडमिशन के लिए"], ["पात्रता मानदंड", "क्या योग्यता", "कितने प्रतिशत अंक"], ["क्या हैं?", "चाहिए?", "जरूरी है?"]),
    ],
    "fees": [
        (["What is", "Tell me", "I want to know", "Show me"], ["the fee structure", "the fees", "the tuition fee", "the total cost", "hostel fee"], ["for B.Tech", "for admission", "per semester", "per year", ""]),
        (["How much", "What amount"], ["do I have to pay", "is the fee", "are the charges"], ["for admission", "for hostel", "in total", ""]),
        (["Is there", "Do you have"], ["an installment option", "fee concession", "a fee refund policy"], ["available?", "for students?", ""]),
        (["फीस", "ट्यूशन फीस", "हॉस्टल फीस"], ["कितनी है?", "क्या है?", "का स्ट्रक्चर क्या है?"]),
    ],
    "admission_process": [
        (["What is", "Explain", "Describe"], ["the admission process", "the application process", "the procedure", "the steps"], ["for B.Tech", "to get in", ""]),
        (["How do I", "Where can I", "How can we"], ["apply for admission", "submit the application", "fill the form", "register"], ["online", "offline", ""]),
        (["प्रवेश", "एडमिशन"], ["प्रक्रिया", "का तरीका", "फॉर्म"], ["क्या है?", "कैसे भरें?", "कहाँ जमा करें?"]),
    ],
    "application_deadline": [
        (["What is", "Tell me", "Do you know"], ["the last date", "the deadline", "the due date"], ["for admission", "to apply", "for registration", ""]),
        (["When is", "When does"], ["the application deadline", "the last date", "registration close"], ["?", "for B.Tech?"]),
        (["Can I apply", "Is it possible to register"], ["after the deadline", "late", "now"], ["?", "with a late fee?"]),
        (["आवेदन की", "एडमिशन की"], ["अंतिम तिथि", "लास्ट डेट"], ["क्या है?", "कब है?"]),
    ],
    "documents_required": [
        (["What", "Which"], ["documents", "certificates", "papers"], ["are required", "do I need", "should I bring"], ["for admission", "for verification", ""]),
        (["Do I need", "Is it compulsory to have"], ["a migration certificate", "a domicile certificate", "original documents", "a character certificate"], ["?", "for admission?"]),
        (["प्रवेश के लिए", "एडमिशन के लिए"], ["कौन से दस्तावेज़", "क्या डाक्यूमेंट्स"], ["आवश्यक हैं?", "चाहिए?"]),
    ],
    "reservation": [
        (["What is", "Tell me about", "Explain"], ["the reservation policy", "the quota system", "the seat reservation"], ["for SC/ST", "for OBC", "for EWS", ""]),
        (["How many seats", "What percentage of seats"], ["are reserved", "are available"], ["for SC/ST", "for OBC", "for general category", ""]),
        (["आरक्षण", "रिजर्वेशन"], ["नीति", "कोटा"], ["क्या है?", "कैसे काम करता है?"]),
    ],
    "counselling": [
        (["When is", "What is the date for", "Tell me the schedule of"], ["the counselling", "the counselling process", "the seat allotment"], ["?", "for B.Tech?"]),
        (["How does", "Explain how"], ["the counselling process", "the choice filling"], ["work", "happen"], ["?", "online?"]),
        (["काउंसलिंग", "सीट अलॉटमेंट"], ["कब है?", "कैसे होगी?", "की प्रक्रिया क्या है?"]),
    ],
    "seat_allocation": [
        (["How are", "On what basis are"], ["seats allocated", "the seats distributed", "the merit lists prepared"], ["?", "for candidates?"]),
        (["What is", "Tell me"], ["the seat allocation process", "the total number of seats", "the cutoff for seats"], ["?", "available?"]),
        (["सीट आवंटन", "सीट अलॉटमेंट"], ["कैसे होता है?", "की प्रक्रिया क्या है?"]),
    ],
    "scholarship": [
        (["Are there", "Do you provide", "What are"], ["any scholarships", "financial aid options", "merit-based scholarships"], ["available?", "for students?", "for B.Tech?"]),
        (["How to", "Where can I", "What is the process to"], ["apply for scholarship", "get a scholarship", "claim financial aid"], ["?", "online?"]),
        (["क्या कोई", "कैसे मिलेगी"], ["छात्रवृत्ति", "स्कॉलरशिप"], ["उपलब्ध है?", "मिल सकती है?"]),
    ],
    "important_dates": [
        (["What are", "Tell me", "Show me"], ["the important dates", "the academic calendar", "the schedule"], ["for admission", "for exams", "for the semester", ""]),
        (["When do", "What date do"], ["classes begin", "the orientation program start", "exams start"], ["?", "for first year?"]),
        (["महत्वपूर्ण", "इम्पॉर्टेन्ट"], ["तिथियां", "डेट्स"], ["क्या हैं?", "बताएं?"]),
    ],
    "admission_status": [
        (["How can I", "Where do I", "What is the link to"], ["check my admission status", "track my application", "see my results", "check the merit list"], ["?", "online?"]),
        (["I haven't received", "When will I get"], ["my admission confirmation", "the admission results", "my allotment letter"], ["?", "from the college?"]),
        (["मेरे प्रवेश की", "मेरे एप्लीकेशन की"], ["स्थिति", "स्टेटस"], ["कैसे जांचें?", "क्या है?"]),
    ],
    "contact_information": [
        (["How can I", "Where do I"], ["contact the admissions office", "call the helpline", "email the support team"], ["?", "for queries?"]),
        (["What is", "Tell me"], ["the helpline number", "the contact email", "the office address", "the WhatsApp number"], ["for admission", "for the college", ""]),
        (["प्रवेश कार्यालय", "हेल्पलाइन"], ["से कैसे संपर्क करें?", "का नंबर क्या है?"]),
    ],
    "out_of_domain": [
        (["What is", "Tell me"], ["the weather today", "the stock price of Reliance", "the capital of France", "the best recipe for biryani"], ["?", "please."]),
        (["Who is", "Can you name"], ["the prime minister of India", "the winner of the cricket match", "the best actor"], ["?", "in the world?"]),
        (["Play", "Sing", "Write"], ["a song", "a joke", "a poem", "my math homework"], ["for me", "now", ""]),
        (["आज", "कल"], ["मौसम", "स्टॉक मार्केट"], ["कैसा है?", "का क्या हाल है?"]),
    ],
    "ambiguous": [
        (["Tell me", "I want", "Can you give me"], ["about admission", "information", "some help", "details"], ["?", "please."]),
        (["What", "How"], ["should I do", "is it possible", "can we proceed"], ["?", "now?"]),
        (["मुझे", "हमें"], ["जानकारी चाहिए", "मदद चाहिए", "बताएं"], ["!", "कृप्या।"]),
    ]
}

def generate_combinations():
    dataset = []
    
    for intent, rules in TEMPLATES.items():
        intent_sentences = set()
        for rule in rules:
            # Generate Cartesian product of all lists in the rule
            for combo in product(*rule):
                sentence = " ".join(part for part in combo if part).strip()
                # Clean up punctuation spacing
                sentence = sentence.replace(" ?", "?").replace(" .", ".").replace(" !", "!")
                
                # Determine language (simple heuristic)
                lang = "hi" if any(ord(c) > 127 for c in sentence) else "en"
                
                intent_sentences.add((sentence, lang))
        
        for sentence, lang in intent_sentences:
            dataset.append({"text": sentence, "intent": intent, "language": lang})
            
    return dataset

def split_and_save(dataset):
    # Shuffle dataset
    random.seed(config.RANDOM_SEED)
    random.shuffle(dataset)
    
    # We want a 70/15/15 split
    n = len(dataset)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    
    train = dataset[:n_train]
    val = dataset[n_train:n_train+n_val]
    test = dataset[n_train+n_val:]
    
    train_path = os.path.join(config.INTENTS_DIR, "train.csv")
    val_path = os.path.join(config.INTENTS_DIR, "validation.csv")
    test_path = os.path.join(config.INTENTS_DIR, "test.csv")
    
    os.makedirs(config.INTENTS_DIR, exist_ok=True)
    
    for data, path in zip([train, val, test], [train_path, val_path, test_path]):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["text", "intent", "language"])
            writer.writeheader()
            writer.writerows(data)
            
    logger.info(f"Generated massive dataset with {n} total examples.")
    logger.info(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test

def load_dataset(filepath: str):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data

def generate_and_save_dataset():
    logger.info("Generating large dataset...")
    data = generate_combinations()
    return split_and_save(data)

if __name__ == "__main__":
    generate_and_save_dataset()
