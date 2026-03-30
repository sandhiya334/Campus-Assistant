"""
AUBIT RAG Chatbot — Flask Application
Features: User Login/Register, Admin Panel, Query-to-Admin system (SQLite)
AI Engine Priority:
  1. Enhanced Local RAG  — pattern match (FREE, instant)
  2. Gemini API          — rotates across 3 API keys for free-tier headroom
  3. Static fallback     — contact info when everything fails
"""
from __future__ import annotations

import re, math, logging, smtplib, datetime, json, sqlite3, hashlib, os
from pathlib import Path
from collections import defaultdict
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from functools import wraps
from flask import (Flask, render_template, request, jsonify,
                   session, redirect, url_for, flash)

try:
    import urllib.request as urlreq
    import urllib.error   as urlerr
except ImportError:
    pass

# ── Spell correction (optional) ───────────────────────────────────────
try:
    from spellchecker import SpellChecker
    spell = SpellChecker()
    COLLEGE_WORDS = [
        "aubit","tiruchirappalli","trichy","petrochemical","pharmaceutical",
        "biotechnology","bio","nanoscience","bioinformatics","vlsi","ece","eee",
        "cse","mca","mba","btech","mtech","phd","ug","pg","dbt","dst","ugc",
        "aicte","drdo","icmr","nfdd","nfbp","teqip","nirf","nba","fist",
        "anna","aukdc","fimis","gcort","ncbsmm","serb","tnscst","dsir","tepp",
        "hostel","dept","sem","ongc","iocl","mrpl","fact","cpcl","essar",
        "biocon","wipro","sanmar","placements","admission","scholarship",
        "automobile","mechanical","electrical","electronics","communication",
        "computer","information","management","physics","mathematics","english",
        "chemistry","pharmaceutical","petrochemical","civil","structural",
        "environmental","pervasive","nanobiotechnology",
    ]
    spell.word_frequency.load_words(COLLEGE_WORDS)
    SPELL_OK = True
except ImportError:
    SPELL_OK = False

# ── App setup ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "aubit_secret_key_2025_change_in_production"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
DB_PATH  = Path(__file__).parent / "aubit.db"

# ── Admin credentials (static) ─────────────────────────────────────────
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin@123"

# ── Gemini API Keys ───────────────────────────────────────────────────
GEMINI_API_KEY_1 = "AIzaSyCKQVpBBCKsypOaLCvtzX_ecDwUvMUAqH4"
GEMINI_API_KEY_2 = "AIzaSyBCmEBeJ3WaNv5srmYD8CjDcK6ghAQ_3r8"
GEMINI_API_KEY_3 = "AIzaSyB1LDLKS_UsofSfUsqpdzpHwiCVQEGzrNk"
GEMINI_KEYS = [k.strip() for k in [GEMINI_API_KEY_1, GEMINI_API_KEY_2, GEMINI_API_KEY_3] if k.strip()]
GEMINI_MODELS = ["gemini-2.5-flash","gemini-1.5-flash","gemini-2.0-flash","gemini-1.0-pro"]
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"

import time as _time
_gemini_exhausted: dict = {}
GEMINI_QUOTA_RESET_SECS = 60

# ══════════════════════════════════════════════════════════════════════
#  DATABASE SETUP (SQLite)
# ══════════════════════════════════════════════════════════════════════
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    # Users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            mobile TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Admin queries table
    c.execute("""
        CREATE TABLE IF NOT EXISTS admin_queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            username TEXT NOT NULL,
            query TEXT NOT NULL,
            response TEXT,
            status TEXT DEFAULT 'pending',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            responded_at DATETIME,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    conn.commit()
    conn.close()
    logger.info("Database initialised at %s", DB_PATH)

def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

# ── Auth helpers ───────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated

# ══════════════════════════════════════════════════════════════════════
#  TF-IDF ENGINE
# ══════════════════════════════════════════════════════════════════════
STOP = {
    "a","an","the","or","but","in","on","at","to","for","of","with",
    "is","are","was","were","be","been","have","has","had","do","does","did",
    "will","would","could","should","may","might","can","i","you","he","she",
    "it","we","they","this","that","these","those"
}

def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOP and len(w) > 1]

class TFIDFIndex:
    def __init__(self):
        self.docs, self.tf, self.idf = [], [], {}

    def build(self, docs):
        self.docs = docs
        N = len(docs)
        df = defaultdict(int)
        for doc in docs:
            tokens = tokenize(doc["text"])
            freq = defaultdict(int)
            for t in tokens:
                freq[t] += 1
            total = max(len(tokens), 1)
            self.tf.append({t: c / total for t, c in freq.items()})
            for t in freq:
                df[t] += 1
        self.idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}
        logger.info("TF-IDF index built: %d chunks", N)

    def query(self, text, k=8):
        q_tokens = tokenize(text)
        if not q_tokens:
            return []
        q_lower = text.lower()
        scores = []
        for i, tf_doc in enumerate(self.tf):
            score = sum(tf_doc.get(t, 0) * self.idf.get(t, 1.0) for t in q_tokens)
            if q_lower in self.docs[i]["text"].lower():
                score += 5.0
            chunk_lower = self.docs[i]["text"].lower()
            hit_ratio = sum(1 for t in q_tokens if t in chunk_lower) / max(len(q_tokens), 1)
            score += hit_ratio * 1.5
            scores.append((score, i))
        scores.sort(key=lambda x: -x[0])
        return [self.docs[i]["text"] for s, i in scores[:k] if s > 0]

index = TFIDFIndex()

def load_documents():
    docs = []
    for txt in sorted(DATA_DIR.glob("*.txt")):
        content = txt.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue
        for i, para in enumerate([p.strip() for p in content.split("\n\n") if p.strip()]):
            if len(para) > 600:
                chunk = ""
                for s in re.split(r"(?<=[.!?])\s+", para):
                    if len(chunk) + len(s) < 500:
                        chunk += " " + s
                    else:
                        if chunk.strip():
                            docs.append({"id": "%s_%d_%d" % (txt.stem, i, len(docs)),
                                         "text": chunk.strip(), "source": txt.stem})
                        chunk = s
                if chunk.strip():
                    docs.append({"id": "%s_%d_%d" % (txt.stem, i, len(docs)),
                                 "text": chunk.strip(), "source": txt.stem})
            else:
                docs.append({"id": "%s_%d" % (txt.stem, i), "text": para, "source": txt.stem})
    logger.info("Loaded %d chunks", len(docs))
    return docs

def retrieve(query, k=8):
    results = index.query(query, k=k)
    if not results:
        q = query.lower()
        scored = [(sum(1 for w in tokenize(q) if w in d["text"].lower()), d["text"])
                  for d in index.docs]
        scored.sort(key=lambda x: -x[0])
        results = [t for s, t in scored[:k] if s > 0]
    return results

def correct_spelling(text):
    if not SPELL_OK:
        return text, False
    words, corrected, changed = text.split(), [], False
    for word in words:
        clean = re.sub(r"[^a-zA-Z]", "", word).lower()
        if (not clean or len(clean) <= 2 or any(c.isdigit() for c in word)
                or word.isupper() or clean in COLLEGE_WORDS):
            corrected.append(word); continue
        fixed = spell.correction(clean)
        if fixed and fixed != clean:
            corrected.append(fixed.capitalize() if word[0].isupper() else fixed)
            changed = True
        else:
            corrected.append(word)
    return " ".join(corrected), changed

# ══════════════════════════════════════════════════════════════════════
#  LOCAL PATTERN ANSWERS (copied from original)
# ══════════════════════════════════════════════════════════════════════
SIMPLE_PATTERNS = [
    (r"fee.*(ug|undergrad|be|btech|b\.e|b\.tech)",              "fee_ug"),
    (r"fee.*(pg|postgrad|me|mtech|m\.e|m\.tech)",               "fee_pg"),
    (r"(fee|cost|price|charges).*(mca)",                        "fee_mca"),
    (r"(fee|cost|price|charges).*(mba)",                        "fee_mba"),
    (r"(fee|cost|price|charges|fees?).*(hostel)|(hostel).*(fee|cost|price|charges|fees?)", "fee_hostel"),
    (r"^fees?$",                                                "fee_general"),
    (r"^fee (structure|details?|summary|list)$",                "fee_general"),
    (r"(fees? (structure|details?|summary)|fee list|how much.*fee|what.*fee|tuition fee)", "fee_general"),
    (r"(phone|contact|number|call|reach|helpdesk|help desk)",   "contact"),
    (r"(email|mail|address.*email|write to)",                   "contact"),
    (r"(address|location|where is|how to reach|map|tiruchirappalli|trichy)", "contact"),
    (r"(hostel|accommodation|room|stay|dormitory)",             "hostel"),
    (r"(scholarship|financial aid|stipend|fellowship|bc|mbc|dnc|sc/st)", "scholarship"),
    (r"(placement|recruit|campus|job|company|hire|package|ctc|lpa)", "placement"),
    (r"(admission|apply|application|eligibility|entrance|tnea)", "admission"),
    (r"(cse|computer science|information technology|it dept)",  "dept_cse"),
    (r"(ece|electronics|communication engineering|vlsi)",        "dept_ece"),
    (r"(eee|electrical|power systems|power engineering)",        "dept_eee"),
    (r"(civil|structural|environmental engineering)",            "dept_civil"),
    (r"(mechanical|automobile|thermal|manufacturing|energy engg)", "dept_mech"),
    (r"(biotech|bio-tech|biotechnology|bioinformatics)",        "dept_bio"),
    (r"(pharma|pharmaceutical|drug|medicine)",                   "dept_pharma"),
    (r"(petro|petrochemical|chemical engineering)",              "dept_petro"),
    (r"(mca|computer applications)",                            "dept_mca"),
    (r"(mba|management|business administration)",               "dept_mba"),
    (r"(physics|nano|nanoscience)",                             "dept_physics"),
    (r"(about|overview|established|history|anna university|bit campus)", "about"),
    (r"(research|funded|dbt|dst|ugc|aicte|drdo|sponsored project)", "research"),
    (r"(nirf|ranking|nba|accredited|naac)",                     "nirf"),
    (r"(teqip|quality improvement)",                            "teqip"),
    (r"(sports|games|athletic|physical education|pe)",          "sports"),
    (r"(library|books|journals|reading)",                        "library"),
    (r"(anti.?ragging|ragging)",                                "anti_ragging"),
    (r"(nfdd|drug development|national facility)",              "nfdd"),
]

LOCAL_ANSWERS = {
"fee_ug": """💰 **UG Programme Fees (B.E./B.Tech)**

All UG programmes (B.E./B.Tech) cost **₹30,000 per year**.

This covers:
- B.E. Automobile / Mechanical / Civil / EEE / ECE / CSE
- B.Tech Information Technology / Bio-Technology / Petrochemical / Pharmaceutical

> ⚠️ *Fees are approximate. Always verify with the official Fee Structure PDF on the AUBIT website.*""",

"fee_pg": """💰 **PG Programme Fees (M.E./M.Tech)**

All PG programmes (M.E./M.Tech) cost **₹40,000 per year**.

Available in: Civil, Mechanical, EEE, ECE, CSE/IT, Physics, Biotechnology, Petrochemical, Pharmaceutical

> ⚠️ *Fees are approximate. Always verify with the official Fee Structure PDF.*""",

"fee_mca": "💰 **MCA Programme Fee: ₹36,000 per year** (Full-Time, 2 Years). Lateral Entry also available.",
"fee_mba": "💰 **MBA Programme Fee: ₹60,000 per year** (Full-Time, 2 Years). Eligibility: Any UG degree from recognized university.",
"fee_hostel": """🏠 **Hostel Fees**

Hostel fees vary each academic year. Components include:
- Room rent + Establishment charges
- Electricity & Water charges
- Caution deposit + Mess advance

> 📄 Refer to the latest **Hostel Fees Structure 2025** PDF on the AUBIT website under *Important News*.
> 📞 For queries: **0431-2407946** | 🌐 info@aubit.edu.in""",

"fee_general": """💰 **AUBIT Fee Structure Summary**

| Programme | Fee per Year |
|-----------|-------------|
| B.E. / B.Tech (UG) | ₹30,000 |
| M.E. / M.Tech (PG) | ₹40,000 |
| MCA | ₹36,000 |
| MBA | ₹60,000 |

Hostel fees are separate — see the Hostel Fees Structure PDF.

> ⚠️ *Always verify with the official College Fees Structure PDF on the AUBIT website before payment.*""",

"contact": """📞 **AUBIT Contact Information**

🏛️ **Address:** University College of Engineering, BIT Campus, Anna University, Tiruchirappalli – 620 024, Tamil Nadu

📞 **College Phone:** 0431-2407946
📟 **Help Desk:** 0431-2407095 | Dr. P. Gopal
📧 **Email:** info@aubit.edu.in
📧 **Help Desk Email:** helpdesk_ucebit@annauniv.edu""",

"hostel": """🏠 **Hostel Facilities at AUBIT**

Separate hostels for boys and girls:
- **Boys:** Vaigai, Marutham (~1300 students)
- **Girls:** Mullai, Kothai, New Girls Hostel (~1200 students)

**Facilities:** 24×7 water supply, RO drinking water, Wi-Fi, TV/Indoor games, vegetarian & non-vegetarian mess, 24×7 security.

> 📄 Refer to the **Hostel Fees Structure 2025** and **Hostel Rules & Regulations** PDF for detailed info.""",

"scholarship": """🏆 **Scholarships at AUBIT**

Available categories:
- BC / MBC / DNC / SC / ST / Minority scholarships
- Fresh & Renewal scholarships
- TEQIP scholarships

**How to Apply:**
1. Download form from the AUBIT website
2. Check eligibility in latest circular
3. Submit with community certificate, income certificate, mark statements, bank details

> 📞 Contact Student Affairs: **0431-2407946** | helpdesk_ucebit@annauniv.edu""",

"placement": """💼 **Placement Cell — AUBIT**

**Coordinator:** Dr. S. Venkatesan, Associate Professor (Petrochemical)

**Training (from 3rd year):** Aptitude, Technical Skills, Communication, Soft Skills, Interview Prep

**Key Recruiters:** Shell International, IOCL, L&T, ONGC, MRPL, CPCL, Reliance, Wipro, BIOCON, Sanmar, Asian Paints, Transocean and many more MNCs.

> 📞 Placement Cell: **0431-2407946** | info@aubit.edu.in""",

"admission": """📝 **Admissions at AUBIT**

**Eligibility:**
- UG (B.E./B.Tech): 10+2 with Physics, Chemistry, Mathematics
- PG (M.E./M.Tech): Relevant B.E./B.Tech degree
- MCA: Any UG degree with Mathematics
- MBA: Any UG degree from recognized university

**Process:** Through TNEA (Tamil Nadu Engineering Admissions) for UG.

> 📞 Help Desk: **0431-2407095** | helpdesk_ucebit@annauniv.edu""",

"about": """🏛️ **About AUBIT**

**University College of Engineering, BIT Campus, Anna University**
📍 Tiruchirappalli – 620 024, Tamil Nadu
📞 0431-2407946 | 📧 info@aubit.edu.in

- **Established:** 1999 (as BIT under Bharathidasan University)
- **Anna University campus:** Since 2007
- **Departments:** 14+ departments including Engineering, Technology, Management, Sciences
- **Programmes:** UG, PG, MCA, MBA, MS, Ph.D
- **Special Facilities:** DST-FIST labs, National Facilities (NFDD, NFBP), TEQIP support""",

"dept_cse": """💻 **Department of CSE / IT**

**Programmes:** B.Tech IT, B.E. CSE, B.E. CSE (Data Science), B.E. CSE (AI & ML), M.E. CSE, M.E. Software Engineering, M.E. Pervasive Computing

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Facilities:** 4 UG labs, 2 PG labs, 1 R&D lab, ~543 computers, 12 Mbps fibre internet

**MoUs:** ICT Academy, CISCO, CDAC""",

"dept_ece": """📡 **Department of ECE**

**Programmes:** B.E. ECE, B.E. ECE (VLSI Design & Technology), M.E. Communication Systems

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Research Areas:** Biometrics, VLSI, Signal/Image Processing, Wireless Networks, Mobile Communications, Network Security""",

"dept_eee": """⚡ **Department of EEE**

**Programmes:** B.E. EEE, B.E. Electrical & Computer Engineering, M.E. Power Systems Engineering

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Research:** Power Systems, Power Electronics, Embedded Systems, Alternative Energy""",

"dept_civil": """🏗️ **Department of Civil Engineering**

**Programmes:** B.E. Civil, B.E. Civil (Environmental Engineering), B.E. Civil (Tamil Medium), M.E. Structural Engineering, M.E. Environmental Engineering

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Services:** Consultancy in construction, water resources, highways""",

"dept_mech": """⚙️ **Department of Automobile/Mechanical Engineering**

**Programmes:** B.E. Automobile, B.E. Mechanical, B.E. Mechanical & Smart Manufacturing, B.E. Mechanical (Tamil Medium), M.E. Thermal/Manufacturing/Energy Engineering

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr""",

"dept_bio": """🧬 **Department of Bio-Technology** (DST-FIST Sponsored)

**Programmes:** B.Tech Biotechnology, M.Tech Biotechnology (Bioinformatics)

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Research:** Gene therapy, Nanobiotechnology, Biomarkers, Biofuels, Biosensors

**Funded by:** DBT, DST, DRDO, ICMR, UGC (worth several hundred lakhs)""",

"dept_pharma": """💊 **Department of Pharmaceutical Technology** (DST-FIST, NBA Accredited)

**Programmes:** B.Tech Pharmaceutical Technology, M.Tech Pharmaceutical Biotechnology, MS, Ph.D

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**National Facilities:** NFDD (Drug Development), NFBP (Bioactive Peptides)

**Funding:** ~₹20 crores from various agencies""",

"dept_petro": """🏭 **Department of Petrochemical Technology** (NBA Accredited)

**Programmes:** B.Tech Petrochemical Technology, M.Tech Chemical Engineering

**Fee:** UG ₹30,000/yr | PG ₹40,000/yr

**Top Recruiters:** Shell, IOCL, ONGC, MRPL, CPCL, Reliance, L&T, Transocean

**Research Funding:** ~₹73 lakhs (DST, DBT, UGC, TEQIP)""",

"dept_mca": """🖥️ **Department of Computer Applications (MCA)**

**Programme:** MCA (2 Years, Full-Time), MCA Lateral Entry, Ph.D

**Fee:** ₹36,000/yr

**Research:** Data Mining, Cloud Computing, Mobile Ad-hoc Networking, Grid Computing""",

"dept_mba": """📊 **Department of Management Studies (MBA)**

**Programme:** MBA (2 Years, Full-Time), Ph.D in Management

**Fee:** ₹60,000/yr

**Eligibility:** Any UG degree from recognized university

**Industry Connect:** District Industries Centre partnerships, Entrepreneurship development""",

"dept_physics": """🔭 **Department of Physics**

**Programme:** M.Tech Nanoscience & Technology, Ph.D

**Fee:** PG ₹40,000/yr

**Research:** Nonlinear Optics, Crystal Growth, Thin Films, Nanomaterials, Lasers

**Patents:** 1 international, 2 national | **DST Projects:** ₹18.47L + ₹29.97L""",

"research": """🔬 **Research & Funded Projects at AUBIT**

| Department | Funding |
|------------|---------|
| Pharmaceutical Technology | ~₹20 crores |
| Petrochemical Technology | ~₹73 lakhs (research) + ₹45.7 lakhs (consultancy) |
| Physics | ₹18.47L + ₹29.97L (DST) |
| Biotechnology | Several hundred lakhs (DBT, DST, DRDO, ICMR, UGC) |
| CSE/IT | UGC, AICTE, MIT funded projects |

**National Facilities:** NFDD (Drug Development), NFBP (Bioactive Peptides) — both DST sponsored""",

"nirf": "📊 **NIRF 2025** — AUBIT submits data under both *Overall* and *Engineering* categories. Download PDFs from the official AUBIT website under the NIRF section.",
"teqip": "📈 **TEQIP** — Technical Education Quality Improvement Programme. TEQIP Coordinator: Dr. P. Suresh Kumar. Supports academic quality, infrastructure, faculty training, and research at AUBIT.",
"sports": "⚽ **Sports at AUBIT** — Excellent infrastructure. Students participate at Zonal, Inter-Zonal, District, State and National competitions. Regular coaching for boys and girls. Managed by the Department of Physical Education (est. 2007).",
"library": "📚 **Library** — Well-stocked with national/international journals, digital resources, and quiet reading spaces for all UG, PG and research students.",
"anti_ragging": "🛡️ **Anti-Ragging Cell** — AUBIT has a dedicated Anti-Ragging cell. Any ragging incidents should be reported immediately. Contact the college office: **0431-2407946**.",
"nfdd": """🔬 **National Facility for Drug Development (NFDD)**

- **Established:** 2010 | **Funding:** ~₹6 crores (DST) + ₹1.5 crores in-house
- Located in Dept. of Pharmaceutical Technology
- One of the unique research centres in South India
- Focuses on drug discovery, novel formulations, pharmacology, and training
- Open to researchers from universities and industries""",
}

COLLEGE_SUMMARY = """AUBIT (University College of Engineering, BIT Campus, Anna University) is located in Tiruchirappalli – 620 024, Tamil Nadu. Phone: 0431-2407946, Email: info@aubit.edu.in. Established in 1999, became Anna University campus in 2007. Offers UG (B.E./B.Tech at ₹30,000/yr), PG (M.E./M.Tech at ₹40,000/yr), MCA (₹36,000/yr), MBA (₹60,000/yr), MS, and PhD programmes. Key departments: Automobile, Bio-Technology, Civil, EEE, ECE, CSE/IT, Petrochemical, Pharmaceutical, MCA, MBA, Physics. Help Desk: 0431-2407095, Dr. P. Gopal. Placement Coordinator: Dr. S. Venkatesan. Research funding: ~₹20 crores (Pharmaceutical), ~₹73 lakhs (Petrochemical). National facilities: NFDD, NFBP (DST sponsored). NIRF ranked. NBA accredited departments."""

def try_local_answer(query: str):
    q = query.lower().strip()
    for pattern, key in SIMPLE_PATTERNS:
        if re.search(pattern, q):
            ans = LOCAL_ANSWERS.get(key)
            if ans:
                return ans
    return None

# ── Gemini API call ────────────────────────────────────────────────────
def call_gemini(query: str, context: str):
    now = _time.time()
    system_prompt = (
        "You are AUBIT AI Assistant for University College of Engineering, BIT Campus, Anna University, Tiruchirappalli. "
        "Answer questions using the provided context. Be concise and helpful. "
        "If the question cannot be answered from the context, reply exactly: ASK_MANAGEMENT"
    )
    #fine tuning gemini flash-2.5 model(llm)
    payload = json.dumps({
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": f"Context:\n{context}\n\nQuestion: {query}"}]}],
        "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.3},
    }).encode()

    for model in GEMINI_MODELS:
        for idx, key in enumerate(GEMINI_KEYS):
            combo = (idx, model)
            exhausted_at = _gemini_exhausted.get(combo)
            if exhausted_at and (now - exhausted_at) < GEMINI_QUOTA_RESET_SECS:
                continue
            try:
                url = f"{GEMINI_BASE}{model}:generateContent?key={key}"
                req = urlreq.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"}, method="POST")
                with urlreq.urlopen(req, timeout=18) as resp:
                    data = json.loads(resp.read())
                text = (data.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [{}])[0]
                            .get("text", "")).strip()
                if text:
                    return text, True
            except urlerr.HTTPError as e:
                body = ""
                try: body = e.read().decode()[:200]
                except: pass
                if e.code == 429:
                    _gemini_exhausted[combo] = now
                elif e.code == 404:
                    break
            except Exception as e:
                logger.warning("Gemini %s key #%d error: %s", model, idx + 1, e)

    return None, False

def context_is_relevant(query, chunks):
    if not chunks:
        return False
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return True
    combined = " ".join(chunks).lower()
    hit = sum(1 for t in q_tokens if t in combined)
    return hit >= 1 or (hit / max(len(q_tokens), 1)) >= 0.2

def rag_extract_answer(query, chunks):
    if not chunks:
        return None
    q_tokens = set(tokenize(query))
    scored = []
    for chunk in chunks:
        c_lower = chunk.lower()
        hits = sum(1 for t in q_tokens if t in c_lower)
        scored.append((hits, chunk))
    scored.sort(key=lambda x: -x[0])
    best = [c for h, c in scored[:3] if h > 0]
    if not best:
        return None
    answer = "\n\n".join(best[:2])
    if len(answer) > 1200:
        answer = answer[:1200].rsplit(". ", 1)[0] + "."
    return answer + "\n\n> 📞 For more details: **0431-2407946** | 📧 info@aubit.edu.in"

def get_answer(query, chunks):
    local = try_local_answer(query)
    if local:
        return local, False
    context = COLLEGE_SUMMARY + "\n\n---\n\n" + "\n\n---\n\n".join(chunks) if chunks else COLLEGE_SUMMARY
    reply, ok = call_gemini(query, context)
    if ok and reply:
        if "ASK_MANAGEMENT" in reply:
            return None, True  # signal to ask admin
        return reply, False
    rag_answer = rag_extract_answer(query, chunks)
    if rag_answer:
        return rag_answer, False
    return (
        "I'm sorry, all AI services are temporarily at capacity.\n\n"
        "Please try again in a minute, or contact us directly:\n"
        "• 📞 **Phone:** 0431-2407946\n"
        "• 📟 **Help Desk:** 0431-2407095\n"
        "• 📧 **Email:** info@aubit.edu.in"
    ), False

# ══════════════════════════════════════════════════════════════════════
#  AUTH ROUTES
# ══════════════════════════════════════════════════════════════════════
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("home"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        mobile   = request.form.get("mobile", "").strip()
        password = request.form.get("password", "").strip()
        confirm  = request.form.get("confirm_password", "").strip()

        error = None
        if not all([username, email, mobile, password, confirm]):
            error = "All fields are required."
        elif password != confirm:
            error = "Passwords do not match."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif not re.match(r"^[^@]+@[^@]+\.[^@]+$", email):
            error = "Please enter a valid email address."
        elif not re.match(r"^\d{10}$", mobile):
            error = "Mobile number must be 10 digits."

        if not error:
            try:
                conn = get_db()
                conn.execute(
                    "INSERT INTO users (username, email, mobile, password_hash) VALUES (?,?,?,?)",
                    (username, email, mobile, hash_password(password))
                )
                conn.commit()
                conn.close()
                flash("Registration successful! Please login.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError as e:
                if "username" in str(e):
                    error = "Username already taken."
                elif "email" in str(e):
                    error = "Email already registered."
                else:
                    error = "Registration failed. Please try again."

        return render_template("register.html", error=error,
                               username=username, email=email, mobile=mobile)
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("home"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username=? AND password_hash=?",
            (username, hash_password(password))
        ).fetchone()
        conn.close()
        if user:
            session["user_id"]  = user["id"]
            session["username"] = user["username"]
            session["is_admin"] = False
            return redirect(url_for("home"))
        return render_template("login.html", error="Invalid username or password.", username=username)
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ══════════════════════════════════════════════════════════════════════
#  ADMIN ROUTES
# ══════════════════════════════════════════════════════════════════════
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if session.get("is_admin"):
        return redirect(url_for("admin_panel"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["is_admin"]    = True
            session["admin_user"]  = username
            return redirect(url_for("admin_panel"))
        return render_template("admin_login.html", error="Invalid admin credentials.")
    return render_template("admin_login.html")

@app.route("/admin/logout")
def admin_logout():
    session.clear()
    return redirect(url_for("admin_login"))

@app.route("/admin")
@admin_required
def admin_panel():
    conn = get_db()
    queries = conn.execute(
        "SELECT * FROM admin_queries ORDER BY created_at DESC"
    ).fetchall()
    stats = {
        "total":    conn.execute("SELECT COUNT(*) FROM admin_queries").fetchone()[0],
        "pending":  conn.execute("SELECT COUNT(*) FROM admin_queries WHERE status='pending'").fetchone()[0],
        "answered": conn.execute("SELECT COUNT(*) FROM admin_queries WHERE status='answered'").fetchone()[0],
        "users":    conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
    }
    conn.close()
    return render_template("admin.html", queries=queries, stats=stats)

@app.route("/admin/respond/<int:query_id>", methods=["POST"])
@admin_required
def admin_respond(query_id):
    response = request.form.get("response", "").strip()
    if response:
        conn = get_db()
        conn.execute(
            "UPDATE admin_queries SET response=?, status='answered', responded_at=? WHERE id=?",
            (response, datetime.datetime.now(), query_id)
        )
        conn.commit()
        conn.close()
    return redirect(url_for("admin_panel"))

@app.route("/admin/delete/<int:query_id>", methods=["POST"])
@admin_required
def admin_delete_query(query_id):
    conn = get_db()
    conn.execute("DELETE FROM admin_queries WHERE id=?", (query_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("admin_panel"))

# ══════════════════════════════════════════════════════════════════════
#  USER QUERY ROUTES
# ══════════════════════════════════════════════════════════════════════
@app.route("/api/ask_admin", methods=["POST"])
@login_required
def ask_admin():
    data  = request.json or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"success": False, "message": "Query cannot be empty."})
    conn = get_db()
    conn.execute(
        "INSERT INTO admin_queries (user_id, username, query) VALUES (?,?,?)",
        (session["user_id"], session["username"], query)
    )
    conn.commit()
    conn.close()
    return jsonify({"success": True, "message": "Your query has been sent to the admin. Check 'My Queries' for a response."})

@app.route("/my-queries")
@login_required
def my_queries():
    conn = get_db()
    queries = conn.execute(
        "SELECT * FROM admin_queries WHERE user_id=? ORDER BY created_at DESC",
        (session["user_id"],)
    ).fetchall()
    conn.close()
    return render_template("my_queries.html", queries=queries)

# ══════════════════════════════════════════════════════════════════════
#  MAIN ROUTES
# ══════════════════════════════════════════════════════════════════════
@app.route("/")
@login_required #decorator
def home():
    return render_template("home.html",
                           username=session.get("username"))

@app.route("/chatbot")
@login_required
def chatbot():
    return render_template("chatbot.html",
                           username=session.get("username"))

# ── Chat API ───────────────────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    data     = request.json or {}
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"reply": "Please enter a message.", "ask_admin": False})
    raw_query = messages[-1].get("content", "").strip()
    if not raw_query:
        return jsonify({"reply": "Please enter a message.", "ask_admin": False})

    corrected_query, was_corrected = correct_spelling(raw_query)
    working_query = corrected_query if was_corrected else raw_query

    chunks = retrieve(working_query, k=8)
    reply, ask_admin_flag = get_answer(working_query, chunks)

    if ask_admin_flag:
        reply = (
            "Hello there for specific information for that query.\n\n"
            "You can send your question directly to the AUBIT administration using the **📨 Ask Admin** button below.\n\n"
            "You can also contact:\n"
            "• 📞 **Phone:** 0431-2407946\n"
            "• 📟 **Help Desk:** 0431-2407095\n"
            "• 📧 **Email:** info@aubit.edu.in"
        )

    return jsonify({
        "reply":           reply,
        "corrected_query": corrected_query if was_corrected else raw_query,
        "ask_admin":       ask_admin_flag,
    })

# ── Init & Run ─────────────────────────────────────────────────────────
init_db()
docs = load_documents()
index.build(docs)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
