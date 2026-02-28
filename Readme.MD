✨ Features


🔍 Module 1  Tender Detection & Analysis
Upload a tender PDF or paste text and instantly get:

Relevance score (0–100) against your company profile
Extracted requirements, certifications, and keywords
Bid recommendation: APPLY / REVIEW / SKIP with reasoning
Deadline, budget, domain, and issuing organization detection

👤 Module 2  Expert CV Matching

Single expert mode: Deep match analysis with skill gap report
Multi-expert mode: Rank a full team and get optimal composition
Match score, compliance score, strengths, missing skills
Suggested role for each expert in the bid

📄 Module 3  Document Generation

Technical Offer: Full structured proposal auto-generated from tender + expert data
Standardized CV: Reformat any CV into tender-submission format
Export everything as JSON for further use


🛠 Tech Stack
LayerTechnologyFrontendStreamlitLLMGroq API — llama-3.3-70b-versatilePDF ProcessingPyMuPDF (fitz)Configpython-dotenvLanguagePython 3.11+





🏗 Architecture
┌─────────────────────────────────────────────┐
│              ① INPUT LAYER                  │
│  Tender PDF │ Tender Text │ CV PDF │ Profile │
└──────────────────────┬──────────────────────┘
                       ▼


┌─────────────────────────────────────────────┐
│           ② PROCESSING LAYER                │
│   PyMuPDF extraction → Chunking → Prompting │
└──────────────────────┬──────────────────────┘
                       ▼


┌─────────────────────────────────────────────┐
│         ③ AI ENGINE (Groq Cloud)            │
│       llama-3.3-70b-versatile               │
│     Structured JSON output (~300 tok/s)     │
└──────────────────────┬──────────────────────┘
                       ▼


┌──────────────────────────────────────────────────────┐
│                ④ APPLICATION MODULES                 │
│  Tender Analysis │ CV Matching │ Document Generation │
└──────────────────────┬───────────────────────────────┘
                       ▼


┌─────────────────────────────────────────────┐
│              ⑤ OUTPUT LAYER                 │
│   Streamlit Dashboard + JSON Export         │
└─────────────────────────────────────────────┘




🎬 Demo



📺 Watch the full demo here:


https://drive.google.com/drive/folders/1s1WyBLtdbWDIcaNRwWw5WTUU0pj2QLNt?usp=sharing



⚠️ Known Limitations

Documents are truncated to ~4000 characters  very long PDFs may lose tail content
No persistent storage  data resets on page refresh
Requires internet connection and active Groq API key
Arabic PDF extraction may be inconsistent depending on font encoding


🔮 Future Improvements

 Automated tender scraping from tuneps.tn, ted.europa.eu
 PostgreSQL database for storing tenders and expert profiles
 Export to Word/PDF instead of JSON only
 Multi-user authentication with company workspaces
 Fine-tuned model on historical tendering data
