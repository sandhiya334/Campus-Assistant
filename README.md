# AUBIT RAG Chatbot v2

Official AI Chatbot for **University College of Engineering, BIT Campus, Anna University, Tiruchirappalli**.

## What's New in v2
- ✅ **Gemini API** replaces HuggingFace + Anthropic (free tier)
- ✅ **3-key rotation** — automatically switches Gemini keys when one hits the free quota limit
- ✅ **Enhanced RAG** — improved TF-IDF with exact phrase matching + keyword density scoring
- ✅ **Always-visible "📬 Ask Management" button** — users can email admin at any time
- ✅ **Phone field** in Ask Management form
- ✅ **More local answers** — scholarships, hostels, placements, departments, admission covered without API

## Setup

### 1. Install dependencies
```bash
pip install flask pyspellchecker
```

### 2. Set Gemini API keys
Get free API keys from: https://aistudio.google.com/apikey

```bash
# Linux/Mac
export GEMINI_API_KEY_1="your_key_1"
export GEMINI_API_KEY_2="your_key_2"
export GEMINI_API_KEY_3="your_key_3"

# Windows
set GEMINI_API_KEY_1=your_key_1
set GEMINI_API_KEY_2=your_key_2
set GEMINI_API_KEY_3=your_key_3
```

### 3. Run
```bash
python app.py
```
Open http://localhost:5000

## How the AI Pipeline Works

```
User Query
    │
    ▼
1. Spell Correction (local, free)
    │
    ▼
2. Local Pattern Match → instant answer for common questions
   (fees, contact, eligibility, scholarships, hostel, placement…)
    │  (if no match)
    ▼
3. Enhanced TF-IDF RAG → retrieve top 8 relevant chunks from 28 data files
    │
    ▼
4. Gemini 1.5 Flash API → generate answer from context
   (rotates Key 1 → Key 2 → Key 3 on 429 quota errors)
    │  (if all keys fail)
    ▼
5. Static fallback → contact information
```

## SMTP Email (Enable for Real Email Sending)
Uncomment the SMTP block in `app.py` and set:
```bash
export SMTP_USER="your_gmail@gmail.com"
export SMTP_PASS="your_gmail_app_password"
```
Generate App Password: Google Account → Security → 2-Step Verification → App Passwords

## File Structure
```
aubit_rag/
├── app.py                    # Main Flask app
├── requirements.txt
├── .env.example
├── README.md
├── data/                     # 28 knowledge base text files
│   ├── courses_all_ug_pg.txt
│   ├── hostel_details.txt
│   ├── placement_cell.txt
│   ├── scholarships.txt
│   └── ... (department files)
└── templates/
    ├── home.html
    └── chatbot.html
```
