import os
import re
import json
import csv
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from flask import Flask, render_template, request, jsonify, session as flask_session
from flask_cors import CORS
import secrets

# Hugging Face imports
try:
    from transformers import AutoTokenizer, AutoModel, pipeline
    import torch
    HF_AVAILABLE = True
except ImportError:
    print(" Please install: pip install transformers torch flask flask-cors")
    HF_AVAILABLE = False

# Flask App Setup
app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
CORS(app)

# Config
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NER_MODEL = "dslim/bert-base-NER"
RETRIEVAL_THRESHOLD = 0.65
FUZZY_MATCH_THRESHOLD = 0.85

# CSV file paths - all in current directory
CUSTOMERS_CSV = "customers.csv"
CHAT_LOGS_CSV = "chat_logs.csv"
CHAT_SESSIONS_CSV = "chat_sessions.csv"

# CSV Helper Functions
def ensure_csv_files():
    """Ensure all CSV files exist with proper headers"""
    # Chat logs CSV
    if not os.path.exists(CHAT_LOGS_CSV):
        with open(CHAT_LOGS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'session_id', 'issue_id', 'timestamp', 'customer_id', 
                'speaker', 'message_type', 'message_content'
            ])
            writer.writeheader()

    # Chat sessions CSV
    if not os.path.exists(CHAT_SESSIONS_CSV):
        with open(CHAT_SESSIONS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'session_id', 'issue_id', 'customer_id', 'customer_name', 
                'mobile', 'start_time', 'end_time', 'resolved', 'ticket_id',
                'primary_intent', 'issue_type', 'zip', 'since'
            ])
            writer.writeheader()

def load_customers() -> List[Dict]:
    """Load all customers from CSV"""
    customers = []
    try:
        if os.path.exists(CUSTOMERS_CSV):
            with open(CUSTOMERS_CSV, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    customers.append(row)
    except FileNotFoundError:
        pass
    return customers

def save_customer(customer: Dict):
    """Append a new customer to CSV"""
    file_exists = os.path.exists(CUSTOMERS_CSV)

    with open(CUSTOMERS_CSV, 'a', newline='', encoding='utf-8') as f:
        fieldnames = [
            'id', 'name', 'dob', 'mobile', 'account_status', 
            'plan', 'address', 'created_at', 'updated_at'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        # Write header only if file is new
        if not file_exists:
            writer.writeheader()

        writer.writerow(customer)

def find_customer_by_identity(name: str, dob: str, mobile: str) -> Optional[Dict]:
    """Find customer by name, DOB, and mobile"""
    customers = load_customers()
    for customer in customers:
        name_match = fuzzy_match(name, customer["name"]) >= FUZZY_MATCH_THRESHOLD
        dob_match = customer["dob"] == dob
        mobile_match = customer["mobile"] == mobile

        if name_match and dob_match and mobile_match:
            return customer

    return None

def generate_customer_id() -> str:
    """Generate next customer ID based on existing customers"""
    customers = load_customers()
    if not customers:
        return "CUST001"

    # Extract numbers from existing IDs
    max_num = 0
    for customer in customers:
        cust_id = customer.get('id', '')
        match = re.search(r'CUST(\d+)', cust_id)
        if match:
            num = int(match.group(1))
            if num > max_num:
                max_num = num

    return f"CUST{max_num + 1:03d}"

def create_customer(name: str, dob: str, mobile: str, address: str, plan: str) -> Dict:
    """Create a new customer and save to CSV"""
    now = datetime.now().isoformat()
    customer = {
        'id': generate_customer_id(),
        'name': name,
        'dob': dob,
        'mobile': mobile,
        'account_status': 'active',
        'plan': plan,
        'address': address,
        'created_at': now,
        'updated_at': now
    }
    save_customer(customer)
    return customer

def log_message(session_id: str, issue_id: str, customer_id: str, 
                speaker: str, msg_type: str, content: str):
    """Log a single message to chat_logs.csv"""
    with open(CHAT_LOGS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'session_id', 'issue_id', 'timestamp', 'customer_id', 
            'speaker', 'message_type', 'message_content'
        ])
        writer.writerow({
            'session_id': session_id,
            'issue_id': issue_id,
            'timestamp': datetime.now().isoformat(),
            'customer_id': customer_id or '',
            'speaker': speaker,
            'message_type': msg_type,
            'message_content': content
        })

def init_chat_session(session_id: str, issue_id: str, customer_id: str = '', 
                      customer_name: str = '', mobile: str = ''):
    """Initialize a new chat session record"""
    with open(CHAT_SESSIONS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'session_id', 'issue_id', 'customer_id', 'customer_name', 
            'mobile', 'start_time', 'end_time', 'resolved', 'ticket_id',
            'primary_intent', 'issue_type', 'zip', 'since'
        ])
        writer.writerow({
            'session_id': session_id,
            'issue_id': issue_id,
            'customer_id': customer_id,
            'customer_name': customer_name,
            'mobile': mobile,
            'start_time': datetime.now().isoformat(),
            'end_time': '',
            'resolved': '',
            'ticket_id': '',
            'primary_intent': '',
            'issue_type': '',
            'zip': '',
            'since': ''
        })

def finalize_chat_session(session_id: str, issue_id: str, customer_id: str,
                         customer_name: str, mobile: str, resolved: bool,
                         ticket_id: str, intent: str, issue_type: str,
                         zip_code: str, since: str):
    """Update chat session with final details"""
    # Read all sessions
    sessions = []
    with open(CHAT_SESSIONS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        sessions = list(reader)

    # Update the matching session
    for session in sessions:
        if session['session_id'] == session_id and session['issue_id'] == issue_id:
            session['customer_id'] = customer_id
            session['customer_name'] = customer_name
            session['mobile'] = mobile
            session['end_time'] = datetime.now().isoformat()
            session['resolved'] = 'true' if resolved else 'false'
            session['ticket_id'] = ticket_id
            session['primary_intent'] = intent
            session['issue_type'] = issue_type
            session['zip'] = zip_code
            session['since'] = since
            break

    # Write back
    with open(CHAT_SESSIONS_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'session_id', 'issue_id', 'customer_id', 'customer_name', 
            'mobile', 'start_time', 'end_time', 'resolved', 'ticket_id',
            'primary_intent', 'issue_type', 'zip', 'since'
        ])
        writer.writeheader()
        writer.writerows(sessions)

# Mock Outages (can stay in code for now)
MOCK_OUTAGES = {
    "SW1A": {"active": False, "eta": None},
    "E1": {"active": True, "eta": "2 hours", "reason": "Maintenance"},
    "M1": {"active": False, "eta": None}
}

def check_outage(postcode: str) -> Dict:
    """Check if there's an outage in the area"""
    # Extract postcode area (first part)
    postcode_area = postcode.split()[0] if postcode else ""
    return MOCK_OUTAGES.get(postcode_area, {"active": False, "eta": None})

# Hugging Face Models
class HFModels:
    def __init__(self):
        self.embed_tokenizer = None
        self.embed_model = None
        self.ner_pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_embedder(self):
        if not HF_AVAILABLE:
            return
        print("Loading embedding model...")
        self.embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.embed_model = AutoModel.from_pretrained(EMBED_MODEL).to(self.device)
        print("Embedding model loaded!")

    def load_ner(self):
        if not HF_AVAILABLE:
            return
        print("Loading NER model...")
        self.ner_pipeline = pipeline(
            "ner",
            model=NER_MODEL,
            device=0 if self.device == "cuda" else -1,
            aggregation_strategy="simple"
        )
        print("NER model loaded!")

    def get_embedding(self, text: str) -> List[float]:
        if not self.embed_model:
            self.load_embedder()

        inputs = self.embed_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings[0].cpu().numpy().tolist()

    def extract_entities(self, text: str) -> List[Dict]:
        if not self.ner_pipeline:
            self.load_ner()

        try:
            entities = self.ner_pipeline(text)
            return entities
        except:
            return []

# Global model instance
hf_models = HFModels()

# Utilities
def fuzzy_match(s1: str, s2: str) -> float:
    """Returns similarity ratio between 0 and 1"""
    return SequenceMatcher(None, s1.lower(), s2.lower()).ratio()

def extract_date(text: str) -> Optional[str]:
    """Extract and normalize date from various formats"""
    # Try DD/MM/YYYY or DD-MM-YYYY
    pattern1 = r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})'
    match = re.search(pattern1, text)
    if match:
        day, month, year = match.groups()
        try:
            dt = datetime(int(year), int(month), int(day))
            return dt.strftime("%Y-%m-%d")
        except:
            pass

    # Try Month Day, Year
    pattern2 = r'(\w+)\s+(\d{1,2}),?\s+(\d{4})'
    match = re.search(pattern2, text)
    if match:
        month_str, day, year = match.groups()
        try:
            dt = datetime.strptime(f"{month_str} {day} {year}", "%B %d %Y")
            return dt.strftime("%Y-%m-%d")
        except:
            try:
                dt = datetime.strptime(f"{month_str} {day} {year}", "%b %d %Y")
                return dt.strftime("%Y-%m-%d")
            except:
                pass

    return None

def extract_mobile(text: str) -> Optional[str]:
    """Extract 10-digit mobile number"""
    digits = re.sub(r'\D', '', text)

    if len(digits) == 10:
        return digits
    elif len(digits) == 11 and digits.startswith('0'):
        return digits
    elif len(digits) > 10:
        match = re.search(r'\d{10,11}', digits)
        if match:
            return match.group()

    return None

def validate_uk_postcode(postcode: str) -> bool:
    """Validate UK postcode format"""
    uk_postcode_pattern = r'^[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}$'
    return bool(re.match(uk_postcode_pattern, postcode.strip().upper()))

def extract_uk_postcode(text: str) -> Optional[str]:
    """Extract UK postcode from text"""
    uk_pattern = r'\b([A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2})\b'
    match = re.search(uk_pattern, text.upper())
    if match:
        return match.group(1)
    return None

# Knowledge Base - Step Blocks
STEP_BLOCKS = {
    "airplane_toggle": {
        "title": "Toggle Airplane Mode",
        "steps": [
            "Open Settings on your phone",
            "Turn ON Airplane Mode",
            "Wait 10 seconds",
            "Turn OFF Airplane Mode",
            "Wait 30 seconds for network to reconnect"
        ],
        "keywords": ["airplane", "network reset", "reconnect"]
    },
    "network_mode": {
        "title": "Check Network Mode Settings",
        "steps": [
            "Go to Settings → Mobile Network",
            "Tap 'Preferred Network Type'",
            "Select '4G/5G' or 'LTE/5G'",
            "Restart your phone",
            "Check if data speed improves"
        ],
        "keywords": ["4g", "5g", "lte", "network mode"]
    },
    "wifi_calling": {
        "title": "Enable Wi-Fi Calling",
        "steps": [
            "Go to Settings → Cellular/Mobile",
            "Find 'Wi-Fi Calling' option",
            "Toggle it ON",
            "This helps when cellular signal is weak indoors",
            "Your calls will route through Wi-Fi"
        ],
        "keywords": ["wifi calling", "indoor", "weak signal"]
    },
    "reset_network": {
        "title": "Reset Network Settings",
        "steps": [
            "This will reset Wi-Fi passwords and Bluetooth pairings",
            "Go to Settings → System → Reset Options",
            "Select 'Reset Wi-Fi, mobile & Bluetooth'",
            "Confirm and restart your phone",
            "Reconnect to Wi-Fi and test"
        ],
        "keywords": ["reset network", "network settings"]
    },
    "sim_reseat": {
        "title": "Check SIM Card",
        "steps": [
            "Power off your phone completely",
            "Remove the SIM tray carefully",
            "Check for dust or damage on SIM card",
            "Reinsert SIM firmly",
            "Power on and test"
        ],
        "keywords": ["sim", "sim card", "physical sim"]
    },
    "esim_reprovision": {
        "title": "Reprovision eSIM",
        "steps": [
            "Open MyTel app",
            "Go to Settings → SIM Management",
            "Select 'Reprovision eSIM'",
            "Follow the on-screen instructions",
            "Your eSIM will refresh in 2-3 minutes"
        ],
        "keywords": ["esim", "digital sim"]
    },
    "check_bill": {
        "title": "View Your Bill Details",
        "steps": [
            "Open MyTel app or visit mytel.com",
            "Go to 'Billing' section",
            "Select the statement month",
            "View itemized charges",
            "Download PDF if needed"
        ],
        "keywords": ["bill", "charges", "statement"]
    },
    "enable_autopay": {
        "title": "Set Up AutoPay",
        "steps": [
            "Open MyTel app → Billing",
            "Tap 'AutoPay Settings'",
            "Add or select payment method",
            "Choose payment date (due date or earlier)",
            "Enable AutoPay",
            "You'll get confirmation email"
        ],
        "keywords": ["autopay", "automatic payment"]
    },
    "dispute_charge": {
        "title": "Dispute a Charge",
        "steps": [
            "Note the charge amount and date",
            "Open MyTel app → Billing → Disputes",
            "Select 'File a Dispute'",
            "Provide details and reason",
            "Upload supporting documents if any",
            "You'll get response within 5-7 business days"
        ],
        "keywords": ["dispute", "wrong charge", "overcharge"]
    },
    "sim_replacement": {
        "title": "Replace Lost/Damaged SIM",
        "steps": [
            "Option 1 - eSIM (Instant):",
            "  • Open MyTel app → SIM Management",
            "  • Select 'Switch to eSIM'",
            "  • Follow activation steps",
            "Option 2 - Physical SIM:",
            "  • Visit nearest MyTel store",
            "  • Bring valid photo ID",
            "  • £10 replacement fee applies"
        ],
        "keywords": ["lost sim", "damaged sim", "replace sim"]
    },
    "plan_upgrade": {
        "title": "Upgrade Your Plan",
        "steps": [
            "Open MyTel app or visit mytel.com",
            "Go to 'My Plan' section",
            "Browse available plans",
            "Select your preferred plan",
            "Confirm upgrade - changes take effect immediately",
            "You'll be charged pro-rata for the current month"
        ],
        "keywords": ["upgrade", "better plan", "more data"]
    },
    "plan_downgrade": {
        "title": "Downgrade Your Plan",
        "steps": [
            "Open MyTel app or visit mytel.com",
            "Go to 'My Plan' section",
            "Select a lower-tier plan",
            "Confirm downgrade",
            "Changes take effect at the start of next billing cycle",
            "You'll receive confirmation email"
        ],
        "keywords": ["downgrade", "cheaper plan", "reduce cost"]
    },
    "roaming_setup": {
        "title": "Enable International Roaming",
        "steps": [
            "Open MyTel app → Settings",
            "Select 'International Roaming'",
            "Choose your destination country",
            "Review roaming rates",
            "Enable roaming for your trip dates",
            "You'll receive confirmation SMS"
        ],
        "keywords": ["roaming", "international", "travel", "abroad"]
    },
    "number_port": {
        "title": "Port Your Number to MyTel",
        "steps": [
            "Have your current account number ready",
            "Visit mytel.com/port or use MyTel app",
            "Enter your current number and account details",
            "Upload proof of ownership (recent bill)",
            "Submit port request",
            "Porting completes within 1-3 business days"
        ],
        "keywords": ["port", "transfer number", "keep number", "switch carrier"]
    }
}

# Precompute embeddings for step blocks
print("Initializing knowledge base...")
STEP_EMBS = []
for block_id, data in STEP_BLOCKS.items():
    text = f"{data['title']} {' '.join(data['keywords'])}"
    emb = hf_models.get_embedding(text)
    STEP_EMBS.append((block_id, emb, data))
print("Knowledge base ready!")

# Dialog State Management
@dataclass
class CustomerSession:
    session_id: str = ""
    issue_id: str = ""
    name: Optional[str] = None
    dob: Optional[str] = None
    mobile: Optional[str] = None
    verified: bool = False
    verification_attempts: int = 0
    customer_data: Optional[Dict] = None
    current_intent: Optional[str] = None
    slots: Dict[str, Any] = field(default_factory=dict)
    conversation_stage: str = "greeting"
    steps_tried: List[str] = field(default_factory=list)
    issue_resolved: bool = False
    escalation_needed: bool = False
    current_step_index: int = 0
    current_resolution_guide: List[str] = field(default_factory=list)
    waiting_for_step_completion: bool = False
    waiting_for_resolution_confirmation: bool = False
    ticket_id: Optional[str] = None
    issue_session_started: bool = False

# Store sessions by session ID
sessions = {}

def get_session() -> CustomerSession:
    """Get or create session for current user"""
    session_id = flask_session.get('session_id')
    if not session_id:
        session_id = secrets.token_hex(16)
        flask_session['session_id'] = session_id

    if session_id not in sessions:
        sessions[session_id] = CustomerSession(session_id=session_id)

    return sessions[session_id]

def generate_issue_id() -> str:
    """Generate unique issue ID"""
    import time
    return f"ISSUE{int(time.time() * 1000) % 1000000}"

# Intent Detection & Slot Extraction
INTENT_KEYWORDS = {
    "network": ["network", "signal", "data", "slow", "speed", "connection", "outage", "5g", "4g", "3g", "coverage", "bars", "internet", "wifi", "mobile data", "connectivity", "disconnected", "no service", "poor reception", "buffering", "lag"],
    "billing": ["bill", "billing", "charge", "payment", "autopay", "due", "invoice", "overcharge", "dispute", "refund", "cost", "price", "fee", "balance", "statement", "pay", "money", "expensive"],
    "sim": ["sim", "esim", "lost sim", "damaged sim", "replace sim", "sim card", "sim swap", "sim not working", "sim error", "no sim", "invalid sim"],
    "plans": ["plan", "upgrade", "downgrade", "change plan", "data plan", "unlimited", "package", "tariff", "subscription", "contract", "switch plan"],
    "roaming": ["roaming", "international", "travel", "abroad", "overseas", "foreign", "europe", "usa", "outside uk", "holiday", "vacation"],
    "port": ["port", "transfer number", "keep number", "switch carrier", "move number", "port in", "change provider", "bring number"]
}

def detect_intent(text: str) -> Optional[str]:
    """Detect primary intent from user message"""
    text_lower = text.lower()

    scores = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[intent] = score

    if scores:
        return max(scores, key=scores.get)

    return None

def extract_slots(text: str, intent: str) -> Dict[str, Any]:
    """Extract relevant slots based on intent"""
    slots = {}
    text_lower = text.lower()

    postcode = extract_uk_postcode(text)
    if postcode:
        slots["postcode"] = postcode

    if any(word in text_lower for word in ["yesterday", "last night"]):
        slots["since"] = "yesterday"
    elif any(word in text_lower for word in ["today", "this morning", "this evening"]):
        slots["since"] = "today"
    elif "hours" in text_lower:
        match = re.search(r'(\d+)\s*hours?', text_lower)
        if match:
            slots["since"] = f"{match.group(1)} hours ago"
    elif "days" in text_lower:
        match = re.search(r'(\d+)\s*days?', text_lower)
        if match:
            slots["since"] = f"{match.group(1)} days ago"

    if intent == "network":
        if any(word in text_lower for word in ["no signal", "no bars", "no service"]):
            slots["issue_type"] = "no_signal"
        elif any(word in text_lower for word in ["slow", "speed", "buffering", "lag"]):
            slots["issue_type"] = "slow_data"
        elif any(word in text_lower for word in ["dropped", "call drop", "disconnects"]):
            slots["issue_type"] = "dropped_calls"

        if any(word in text_lower for word in ["indoor", "inside", "home", "office", "building"]):
            slots["location_type"] = "indoor"
        elif any(word in text_lower for word in ["outdoor", "outside", "everywhere"]):
            slots["location_type"] = "outdoor"

    if intent == "billing":
        if any(word in text_lower for word in ["overcharge", "wrong", "incorrect", "extra"]):
            slots["issue_type"] = "dispute"
        elif any(word in text_lower for word in ["autopay", "automatic"]):
            slots["issue_type"] = "autopay"
        elif any(word in text_lower for word in ["due", "when", "date"]):
            slots["issue_type"] = "due_date"

    if intent == "sim":
        if any(word in text_lower for word in ["lost", "missing"]):
            slots["issue_type"] = "lost"
        elif any(word in text_lower for word in ["damaged", "broken", "not working"]):
            slots["issue_type"] = "damaged"
        elif any(word in text_lower for word in ["esim", "digital"]):
            slots["sim_type"] = "esim"
        else:
            slots["sim_type"] = "physical"

    if intent == "plans":
        if any(word in text_lower for word in ["upgrade", "better", "more data"]):
            slots["issue_type"] = "upgrade"
        elif any(word in text_lower for word in ["downgrade", "cheaper", "reduce"]):
            slots["issue_type"] = "downgrade"

    return slots

# Resolution Guides
def get_network_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for network issues"""
    issue_type = slots.get("issue_type", "unknown")
    location_type = slots.get("location_type", "unknown")

    resolution_guide = ["airplane_toggle"]

    if issue_type == "slow_data":
        resolution_guide.append("network_mode")
        if location_type == "indoor":
            resolution_guide.append("wifi_calling")
        resolution_guide.append("reset_network")
    elif issue_type == "no_signal":
        resolution_guide.append("sim_reseat")
        resolution_guide.append("network_mode")
        resolution_guide.append("esim_reprovision")
    elif issue_type == "dropped_calls":
        resolution_guide.append("network_mode")
        resolution_guide.append("wifi_calling")
        resolution_guide.append("reset_network")
    else:
        resolution_guide.append("network_mode")
        resolution_guide.append("reset_network")

    return resolution_guide

def get_billing_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for billing issues"""
    issue_type = slots.get("issue_type", "unknown")

    if issue_type == "dispute":
        return ["check_bill", "dispute_charge"]
    elif issue_type == "autopay":
        return ["enable_autopay"]
    else:
        return ["check_bill"]

def get_sim_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for SIM issues"""
    return ["sim_replacement"]

def get_plans_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for plan changes"""
    issue_type = slots.get("issue_type", "unknown")
    
    if issue_type == "upgrade":
        return ["plan_upgrade"]
    elif issue_type == "downgrade":
        return ["plan_downgrade"]
    else:
        return ["plan_upgrade"]

def get_roaming_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for roaming"""
    return ["roaming_setup"]

def get_port_resolution_guide(slots: Dict) -> List[str]:
    """Return ordered list of step block IDs for number porting"""
    return ["number_port"]

# Message Processing
def process_message(user_message: str, session: CustomerSession) -> List[Dict]:
    """Process user message and return bot responses"""
    responses = []

    # Handle greeting stage
    if session.conversation_stage == "greeting":
        responses.append({
            "type": "text",
            "content": "Hello! Welcome to MyTel Customer Support! "
        })
        responses.append({
            "type": "text",
            "content": "I'm your AI assistant, here to help you 24/7."
        })
        responses.append({
            "type": "text",
            "content": "To get started, I'll need to verify your account. May I have your full name as it appears on your account?"
        })
        session.conversation_stage = "verification_name"
        return responses

    # Handle verification stages
    if session.conversation_stage == "verification_name":
        if not user_message.strip():
            responses.append({
                "type": "text",
                "content": "I didn't catch that. Please provide your full name."
            })
            return responses

        session.name = user_message.strip()
        session.conversation_stage = "verification_dob"
        responses.append({
            "type": "text",
            "content": f"Thank you, {session.name}."
        })
        responses.append({
            "type": "text",
            "content": "Please confirm your date of birth (DD/MM/YYYY or Month Day, Year)."
        })
        return responses

    if session.conversation_stage == "verification_dob":
        dob = extract_date(user_message)

        if not dob:
            responses.append({
                "type": "text",
                "content": "I couldn't parse that date. Please use format DD/MM/YYYY (e.g., 14/09/1993)."
            })
            return responses

        session.dob = dob
        session.conversation_stage = "verification_mobile"
        responses.append({
            "type": "text",
            "content": "Got it. What's the 10 or 11-digit mobile number on your account?"
        })
        return responses

    if session.conversation_stage == "verification_mobile":
        mobile = extract_mobile(user_message)

        if not mobile:
            responses.append({
                "type": "text",
                "content": "Please provide a valid UK mobile number (10 or 11 digits)."
            })
            return responses

        session.mobile = mobile

        responses.append({
            "type": "text",
            "content": "Let me verify your account... "
        })

        customer = find_customer_by_identity(session.name, session.dob, session.mobile)

        if customer:
            session.verified = True
            session.customer_data = customer
            session.conversation_stage = "issue_collection"
            responses.append({
                "type": "text",
                "content": f"Verification successful! Welcome back, {customer['name']}!"
            })
            responses.append({
                "type": "text",
                "content": f"I can see you're on our {customer['plan']} plan."
            })
            responses.append({
                "type": "text",
                "content": "How can I help you today? Please describe your issue."
            })
        else:
            # Customer not found - offer registration
            session.conversation_stage = "registration_offer"
            responses.append({
                "type": "text",
                "content": "I couldn't find an account with these details."
            })
            responses.append({
                "type": "text",
                "content": "Would you like to register as a new MyTel customer? We currently serve UK customers only. (yes/no)"
            })

        return responses

    # Handle registration offer
    if session.conversation_stage == "registration_offer":
        user_lower = user_message.lower()
        if 'yes' in user_lower or 'yeah' in user_lower or 'sure' in user_lower:
            session.conversation_stage = "registration_address"
            responses.append({
                "type": "text",
                "content": "Great! Let's get you registered. "
            })
            responses.append({
                "type": "text",
                "content": "Please share your full UK address including postcode (e.g., 123 High Street, London, SW1A 1AA)."
            })
        else:
            responses.append({
                "type": "text",
                "content": "No problem. You can register later via our app or website at mytel.com."
            })
            responses.append({
                "type": "text",
                "content": "For now, I can only provide limited support without an account. Have a great day! "
            })
            session.conversation_stage = "ended"
        return responses

    # Handle registration - address
    if session.conversation_stage == "registration_address":
        address = user_message.strip()
        postcode = extract_uk_postcode(address)
        
        if not postcode or not validate_uk_postcode(postcode):
            responses.append({
                "type": "text",
                "content": "Please provide a valid UK postcode (e.g., SW1A 1AA, M1 1AA, E1 6AN). We currently only serve UK customers."
            })
            return responses
        
        session.slots["address"] = address
        session.conversation_stage = "registration_plan"
        responses.append({
            "type": "text",
            "content": "Perfect! Which plan would you like to start with?\n\n **Basic Plan** - £15/month\n• 5GB data\n• Unlimited calls & texts\n• 4G coverage\n\n **Family Plan** - £35/month\n• 20GB shared data\n• 2 lines included\n• Unlimited calls & texts\n• 4G/5G coverage\n\n **Unlimited Plus** - £45/month\n• Unlimited data\n• 5G access\n• International calls to 50+ countries\n• Premium support\n\nPlease type: Basic, Family, or Unlimited"
        })
        return responses

    # Handle registration - plan
    if session.conversation_stage == "registration_plan":
        plan_input = user_message.strip()
        # Simple plan matching
        if 'basic' in plan_input.lower():
            plan = "Basic Plan"
        elif 'family' in plan_input.lower():
            plan = "Family Plan"
        elif 'unlimited' in plan_input.lower() or 'plus' in plan_input.lower():
            plan = "Unlimited Plus"
        else:
            responses.append({
                "type": "text",
                "content": "Please choose one of the available plans: Basic, Family, or Unlimited"
            })
            return responses

        session.slots["plan"] = plan

        # Create customer
        responses.append({
            "type": "text",
            "content": "Creating your account... "
        })

        customer = create_customer(
            name=session.name,
            dob=session.dob,
            mobile=session.mobile,
            address=session.slots["address"],
            plan=plan
        )

        session.verified = True
        session.customer_data = customer
        session.conversation_stage = "issue_collection"

        responses.append({
            "type": "text",
            "content": f"Registration successful! Your customer ID is {customer['id']}."
        })
        responses.append({
            "type": "text",
            "content": f"Welcome to MyTel, {customer['name']}! You're now on our {customer['plan']}."
        })
        responses.append({
            "type": "text",
            "content": "**Activation Timeline:** Your service will be activated within 24-48 hours."
        })
        responses.append({
            "type": "text",
            "content": "**Payment:** A secure payment link will be sent to your mobile number ({}) shortly to complete your setup.".format(session.mobile)
        })
        responses.append({
            "type": "text",
            "content": "How can I help you today? Please describe your issue or question."
        })

        return responses

    # Handle issue collection
    if session.conversation_stage == "issue_collection":
        return handle_issue_collection(user_message, session)

    # Handle resolution
    if session.conversation_stage == "resolution":
        return handle_resolution_response(user_message, session)

    # Handle followup
    if session.conversation_stage == "followup":
        return handle_followup(user_message, session)

    return responses

def handle_issue_collection(user_message: str, session: CustomerSession) -> List[Dict]:
    """Handle issue collection stage"""
    responses = []

    # Check for exit
    if user_message.lower() in ['exit', 'quit', 'bye', 'goodbye']:
        responses.append({
            "type": "text",
            "content": "Thank you for contacting MyTel! Have a great day!"
        })
        return responses

    # Detect intent if not already set
    if not session.current_intent:
        intent = detect_intent(user_message)
        if intent:
            session.current_intent = intent

            # Generate new issue ID for this issue
            session.issue_id = generate_issue_id()
            session.issue_session_started = True

            # Initialize chat session for this issue
            init_chat_session(
                session_id=session.session_id,
                issue_id=session.issue_id,
                customer_id=session.customer_data.get('id', ''),
                customer_name=session.customer_data.get('name', ''),
                mobile=session.customer_data.get('mobile', '')
            )

            responses.append({
                "type": "text",
                "content": f"I understand you're having a {intent} issue. Let me help you with that."
            })
        else:
            responses.append({
                "type": "text",
                "content": "I'm not sure I understand. Could you describe your issue? For example:\n• Network or signal problems\n• Billing or payment questions\n• SIM card issues\n• Plan changes\n• International roaming\n• Number porting"
            })
            return responses

    # Extract slots from user input
    new_slots = extract_slots(user_message, session.current_intent)
    session.slots.update(new_slots)

    # Ask for missing critical slots based on intent
    if session.current_intent == "network":
        if "postcode" not in session.slots:
            if session.customer_data and "address" in session.customer_data:
                address = session.customer_data["address"]
                postcode = extract_uk_postcode(address)
                if postcode:
                    session.slots["postcode"] = postcode
                    responses.append({
                        "type": "text",
                        "content": f"I see you're in {address}. Let me check the network status there."
                    })
                else:
                    responses.append({
                        "type": "text",
                        "content": "What's your postcode?"
                    })
                    return responses
            else:
                responses.append({
                    "type": "text",
                    "content": "What's your postcode?"
                })
                return responses

        if "issue_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "What exactly is happening? Is it:\n• No signal/bars\n• Slow data speed\n• Dropped calls"
            })
            return responses

        if "since" not in session.slots:
            responses.append({
                "type": "text",
                "content": "When did this start? (e.g., yesterday, 2 hours ago)"
            })
            return responses

        if "location_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "Does this happen indoors, outdoors, or everywhere?"
            })
            return responses

        # All slots filled, move to resolution
        session.conversation_stage = "resolution"
        return start_resolution(session)

    elif session.current_intent == "billing":
        if "issue_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "What billing issue are you experiencing?\n• Question about charges\n• Set up AutoPay\n• Dispute a charge"
            })
            return responses

        session.conversation_stage = "resolution"
        return start_resolution(session)

    elif session.current_intent == "sim":
        if "issue_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "Is your SIM lost or damaged?"
            })
            return responses

        if "sim_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "Are you using a physical SIM or eSIM?"
            })
            return responses

        session.conversation_stage = "resolution"
        return start_resolution(session)

    elif session.current_intent == "plans":
        if "issue_type" not in session.slots:
            responses.append({
                "type": "text",
                "content": "Would you like to upgrade or downgrade your plan?"
            })
            return responses

        session.conversation_stage = "resolution"
        return start_resolution(session)

    elif session.current_intent == "roaming":
        session.conversation_stage = "resolution"
        return start_resolution(session)

    elif session.current_intent == "port":
        session.conversation_stage = "resolution"
        return start_resolution(session)

    return responses

def start_resolution(session: CustomerSession) -> List[Dict]:
    """Start the resolution process"""
    responses = []
    intent = session.current_intent
    slots = session.slots

    responses.append({
        "type": "text",
        "content": "Let me help you resolve this. "
    })

    # Check for outages first if network issue
    if intent == "network" and "postcode" in slots:
        outage_info = check_outage(slots["postcode"])
        if outage_info["active"]:
            responses.append({
                "type": "text",
                "content": f"I found an active outage in your area ({slots['postcode']})."
            })
            responses.append({
                "type": "text",
                "content": f"Reason: {outage_info.get('reason', 'Network maintenance')}"
            })
            responses.append({
                "type": "text",
                "content": f"Expected resolution: {outage_info.get('eta', 'within 2-4 hours')}"
            })
            responses.append({
                "type": "text",
                "content": "In the meantime, you can enable Wi-Fi Calling to stay connected."
            })

            # Mark as resolved (outage is external)
            session.issue_resolved = True
            session.conversation_stage = "followup"

            # Finalize this issue session
            finalize_chat_session(
                session_id=session.session_id,
                issue_id=session.issue_id,
                customer_id=session.customer_data.get('id', ''),
                customer_name=session.customer_data.get('name', ''),
                mobile=session.customer_data.get('mobile', ''),
                resolved=True,
                ticket_id='',
                intent=session.current_intent,
                issue_type=session.slots.get('issue_type', ''),
                zip_code=session.slots.get('postcode', ''),
                since=session.slots.get('since', '')
            )

            responses.append({
                "type": "text",
                "content": "Is there anything else I can help you with today?"
            })
            return responses

    # Get appropriate resolution guide
    if intent == "network":
        resolution_guide = get_network_resolution_guide(slots)
    elif intent == "billing":
        resolution_guide = get_billing_resolution_guide(slots)
    elif intent == "sim":
        resolution_guide = get_sim_resolution_guide(slots)
    elif intent == "plans":
        resolution_guide = get_plans_resolution_guide(slots)
    elif intent == "roaming":
        resolution_guide = get_roaming_resolution_guide(slots)
    elif intent == "port":
        resolution_guide = get_port_resolution_guide(slots)
    else:
        responses.append({
            "type": "text",
            "content": "Let me connect you with a specialist who can help better."
        })
        session.escalation_needed = True
        session.conversation_stage = "escalated"
        return responses

    session.current_resolution_guide = resolution_guide
    session.current_step_index = 0

    responses.append({
        "type": "text",
        "content": f"I have {len(resolution_guide)} steps that should resolve this. Let's go through them together."
    })

    # Show first step
    responses.extend(show_current_step(session))

    return responses

def show_current_step(session: CustomerSession) -> List[Dict]:
    """Show the current troubleshooting step"""
    responses = []

    if session.current_step_index >= len(session.current_resolution_guide):
        return handle_escalation(session)

    step_id = session.current_resolution_guide[session.current_step_index]
    step_data = STEP_BLOCKS[step_id]

    session.steps_tried.append(step_id)

    # Format steps
    steps_html = f"<div class='troubleshooting-step'>"
    steps_html += f"<h4> Step {session.current_step_index + 1}: {step_data['title']}</h4>"
    steps_html += "<ol>"
    for instruction in step_data['steps']:
        if instruction.startswith("  •") or instruction.startswith("  -"):
            steps_html += f"<li style='list-style-type: none;'>{instruction}</li>"
        elif instruction.startswith("Option"):
            steps_html += f"<li style='list-style-type: none; font-weight: bold;'>{instruction}</li>"
        else:
            steps_html += f"<li>{instruction}</li>"
    steps_html += "</ol></div>"

    responses.append({
        "type": "html",
        "content": steps_html
    })

    responses.append({
        "type": "text",
        "content": "Have you completed this step? (yes/no/skip)"
    })

    session.waiting_for_step_completion = True

    return responses

def handle_resolution_response(user_message: str, session: CustomerSession) -> List[Dict]:
    """Handle user responses during resolution"""
    responses = []
    user_lower = user_message.lower()

    if session.waiting_for_step_completion:
        if 'skip' in user_lower:
            session.waiting_for_step_completion = False
            session.current_step_index += 1
            responses.append({
                "type": "text",
                "content": "Okay, moving to the next step."
            })
            responses.extend(show_current_step(session))
        elif 'no' in user_lower or 'not' in user_lower:
            responses.append({
                "type": "text",
                "content": "No problem. Take your time and let me know when you're ready, or type 'skip' to move to the next step."
            })
        else:
            session.waiting_for_step_completion = False
            session.waiting_for_resolution_confirmation = True
            responses.append({
                "type": "text",
                "content": "Did this resolve your issue? (yes/no)"
            })

    elif session.waiting_for_resolution_confirmation:
        if 'yes' in user_lower or 'yeah' in user_lower or 'fixed' in user_lower:
            session.issue_resolved = True
            session.waiting_for_resolution_confirmation = False
            responses.append({
                "type": "text",
                "content": "Excellent! I'm so glad we got that fixed! 🎉"
            })
            session.conversation_stage = "followup"

            # Finalize this issue session as resolved
            finalize_chat_session(
                session_id=session.session_id,
                issue_id=session.issue_id,
                customer_id=session.customer_data.get('id', ''),
                customer_name=session.customer_data.get('name', ''),
                mobile=session.customer_data.get('mobile', ''),
                resolved=True,
                ticket_id='',
                intent=session.current_intent,
                issue_type=session.slots.get('issue_type', ''),
                zip_code=session.slots.get('postcode', ''),
                since=session.slots.get('since', '')
            )

            responses.append({
                "type": "text",
                "content": "Is there anything else I can help you with today?"
            })
        else:
            session.waiting_for_resolution_confirmation = False
            session.current_step_index += 1
            if session.current_step_index < len(session.current_resolution_guide):
                responses.append({
                    "type": "text",
                    "content": "Okay, let's try the next step."
                })
                responses.extend(show_current_step(session))
            else:
                responses.extend(handle_escalation(session))

    return responses

def handle_escalation(session: CustomerSession) -> List[Dict]:
    """Handle case escalation"""
    responses = []

    responses.append({
        "type": "text",
        "content": "We've tried all the standard troubleshooting steps."
    })
    responses.append({
        "type": "text",
        "content": "I'd like to create a support ticket and have a specialist reach out to you."
    })

    import time
    case_id = f"CASE{int(time.time()) % 100000}"
    session.ticket_id = case_id

    summary_html = f"""
    <div class='case-summary'>
        <h4>Your ticket ID is: {case_id}</h4>
        <p><strong>Summary:</strong></p>
        <ul>
            <li>Customer: {session.customer_data['name']} ({session.customer_data['mobile']})</li>
            <li>Issue: {session.current_intent} - {session.slots.get('issue_type', 'general')}</li>
            <li>Location: {session.slots.get('postcode', 'N/A')}</li>
            <li>Since: {session.slots.get('since', 'N/A')}</li>
            <li>Steps tried: {', '.join(session.steps_tried)}</li>
        </ul>
    </div>
    """

    responses.append({
        "type": "html",
        "content": summary_html
    })

    responses.append({
        "type": "text",
        "content": "A specialist will call you within 24 hours. You can also visit your nearest MyTel store."
    })

    session.escalation_needed = True
    session.conversation_stage = "followup"

    # Finalize this issue session as unresolved with ticket
    finalize_chat_session(
        session_id=session.session_id,
        issue_id=session.issue_id,
        customer_id=session.customer_data.get('id', ''),
        customer_name=session.customer_data.get('name', ''),
        mobile=session.customer_data.get('mobile', ''),
        resolved=False,
        ticket_id=case_id,
        intent=session.current_intent,
        issue_type=session.slots.get('issue_type', ''),
        zip_code=session.slots.get('postcode', ''),
        since=session.slots.get('since', '')
    )

    responses.append({
        "type": "text",
        "content": "Is there anything else I can help you with today?"
    })

    return responses

def handle_followup(user_message: str, session: CustomerSession) -> List[Dict]:
    """Handle followup stage"""
    responses = []
    user_lower = user_message.lower()

    if any(word in user_lower for word in ['no', 'nope', 'nothing', "that's all", 'all good']):
        responses.append({
            "type": "text",
            "content": "Perfect! Thank you for choosing MyTel. Have a wonderful day!"
        })
        responses.append({
            "type": "text",
            "content": "If you need help in the future, I'm always here 24/7."
        })
        session.conversation_stage = "ended"
    else:
        # Reset for new issue - treat as separate ticketed conversation
        session.current_intent = None
        session.slots = {}
        session.steps_tried = []
        session.issue_resolved = False
        session.current_step_index = 0
        session.current_resolution_guide = []
        session.waiting_for_step_completion = False
        session.waiting_for_resolution_confirmation = False
        session.escalation_needed = False
        session.ticket_id = None
        session.issue_id = ""  # Will be generated when new intent detected
        session.issue_session_started = False
        session.conversation_stage = "issue_collection"

        responses.append({
            "type": "text",
            "content": "Sure! What else can I help you with?"
        })

    return responses


# Flask Routes
@app.route('/')
def index():
    """Serve the chat interface"""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    try:
        data = request.json
        user_message = data.get('message', '')

        session = get_session()

        # Log user message
        customer_id = session.customer_data.get('id', '') if session.customer_data else ''
        log_message(
            session_id=session.session_id,
            issue_id=session.issue_id,
            customer_id=customer_id,
            speaker='user',
            msg_type='text',
            content=user_message
        )

        # Process message
        responses = process_message(user_message, session)

        # Log bot responses
        for resp in responses:
            log_message(
                session_id=session.session_id,
                issue_id=session.issue_id,
                customer_id=customer_id,
                speaker='bot',
                msg_type=resp['type'],
                content=resp['content']
            )

        return jsonify({
            'success': True,
            'responses': responses
        })

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/reset', methods=['POST'])
def reset():
    """Reset the conversation"""
    session_id = flask_session.get('session_id')
    if session_id and session_id in sessions:
        del sessions[session_id]
    flask_session.clear()

    return jsonify({'success': True})

if __name__ == "__main__":
    # Ensure CSV files exist
    ensure_csv_files()

    if not HF_AVAILABLE:
        print("Please install required packages:")
        print("   pip install transformers torch flask flask-cors")
    else:
        print("Starting MyTel Customer Support Chatbot...")
        print("Open your browser and go to: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)