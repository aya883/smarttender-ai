

import os
import streamlit as st
import tempfile
import json
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI
import fitz  # PyMuPDF

load_dotenv(dotenv_path=r"C:\Users\Aya\Desktop\Tender\.env")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))



def extract_text_from_pdf(pdf_path):
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


def call_groq(prompt, temperature=0.1):
    """Generic Groq LLM call returning parsed JSON."""
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are an expert in public and private sector tendering. Always return clean JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            response_format={"type": "json_object"}
        )
        raw = response.choices[0].message.content.strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        return json.loads(raw.strip())
    except Exception as e:
        return {"error": str(e)}




def analyze_tender_document(tender_text):
    prompt = f"""
Analyze this tender document and extract structured information.

Return ONLY valid JSON:
{{
  "tender_title": "Title of the tender",
  "issuing_organization": "Name of the organization",
  "deadline": "Submission deadline if mentioned",
  "estimated_budget": "Budget if mentioned",
  "domain": "IT / Infrastructure / Consulting / Other",
  "relevance_score": (0-100, how relevant for an IT services company like Inetum),
  "key_requirements": ["Requirement 1", "Requirement 2", "Requirement 3"],
  "required_certifications": ["ISO 27001", "etc"],
  "required_expertise": ["Domain 1", "Domain 2"],
  "mandatory_keywords": ["keyword1", "keyword2"],
  "summary": "2-3 sentence plain-language summary of what is asked",
  "recommended_action": "APPLY / REVIEW / SKIP",
  "reasoning": "Why this recommendation"
}}

Tender Document:
{tender_text[:4000]}
"""
    return call_groq(prompt)




def match_expert_to_tender(cv_text, tender_requirements):
    prompt = f"""
You are a staffing manager at an IT services company responding to a tender.

Evaluate how well this expert profile matches the tender requirements.

Return ONLY valid JSON:
{{
  "match_score": (0-100),
  "compliance_score": (0-100, how well the profile meets mandatory requirements),
  "matched_skills": ["Skill1", "Skill2"],
  "missing_skills": ["Skill3"],
  "matched_certifications": ["Cert1"],
  "missing_certifications": ["Cert2"],
  "strengths": ["Strength1", "Strength2"],
  "gaps": ["Gap1"],
  "profile_summary": "2-sentence summary of why this expert is or isn't a fit",
  "recommendation": "STRONG FIT / GOOD FIT / PARTIAL FIT / NOT RECOMMENDED",
  "suggested_role_in_bid": "e.g. Project Manager / Lead Developer / Subject Matter Expert"
}}

Expert CV:
{cv_text[:3000]}

Tender Requirements:
{tender_requirements[:2000]}
"""
    return call_groq(prompt)


def rank_experts(expert_profiles, tender_requirements):
    """Rank a list of expert summaries against a tender."""
    profiles_text = "\n\n".join([
        f"Expert {i+1} ({p['name']}):\nSkills: {', '.join(p.get('skills', []))}\nExperience: {p.get('experience', 'N/A')}"
        for i, p in enumerate(expert_profiles)
    ])

    prompt = f"""
You are ranking experts for a tender bid.

Rank each expert and return ONLY valid JSON:
{{
  "ranking": [
    {{
      "rank": 1,
      "expert_name": "Name",
      "score": 85,
      "justification": "Why this rank",
      "suggested_role": "Role in the bid"
    }}
  ],
  "team_recommendation": "Which combination of experts forms the best team",
  "coverage_gaps": ["Any requirements not covered by available experts"]
}}

Experts:
{profiles_text}

Tender Requirements:
{tender_requirements[:1500]}
"""
    return call_groq(prompt, temperature=0.2)




def generate_technical_offer(tender_analysis, matched_experts, company_name="Inetum Tunisie"):
    experts_summary = "\n".join([
        f"- {e.get('name', 'Expert')}: {e.get('role', 'N/A')} — Match score: {e.get('score', 'N/A')}%"
        for e in matched_experts
    ])

    prompt = f"""
Generate a structured technical offer response for this tender.

Return ONLY valid JSON:
{{
  "document_title": "Technical Offer - [Tender Title]",
  "company_name": "{company_name}",
  "executive_summary": "3-4 sentences presenting the company and offer",
  "understanding_of_requirements": "2-3 sentences showing understanding of tender needs",
  "proposed_approach": {{
    "methodology": "How the company proposes to deliver",
    "phases": [
      {{"phase": "Phase 1", "duration": "X weeks", "deliverables": ["D1", "D2"]}},
      {{"phase": "Phase 2", "duration": "X weeks", "deliverables": ["D3", "D4"]}}
    ]
  }},
  "team_composition": [
    {{"role": "Project Manager", "profile": "Brief description", "allocation": "100%"}}
  ],
  "why_us": ["Differentiator 1", "Differentiator 2", "Differentiator 3"],
  "compliance_statement": "Statement confirming compliance with requirements",
  "next_steps": "What happens after submission"
}}

Tender Title: {tender_analysis.get('tender_title', 'N/A')}
Key Requirements: {', '.join(tender_analysis.get('key_requirements', []))}
Domain: {tender_analysis.get('domain', 'N/A')}

Proposed Experts:
{experts_summary}
"""
    return call_groq(prompt, temperature=0.3)


def generate_standardized_cv(cv_text, tender_title, role_in_bid):
    prompt = f"""
Reformat this expert CV into a standardized tender submission format.

The expert will be proposed for the role of: {role_in_bid}
For the tender: {tender_title}

Return ONLY valid JSON:
{{
  "standardized_cv": {{
    "full_name": "Expert name",
    "proposed_role": "{role_in_bid}",
    "years_of_experience": "X years",
    "education": [
      {{"degree": "Degree", "institution": "Institution", "year": "Year"}}
    ],
    "certifications": ["Cert1", "Cert2"],
    "key_skills": ["Skill1", "Skill2", "Skill3"],
    "relevant_experience": [
      {{
        "project": "Project name",
        "client": "Client",
        "duration": "Duration",
        "role": "Role",
        "description": "What was done",
        "technologies": ["Tech1", "Tech2"]
      }}
    ],
    "languages": [
      {{"language": "French", "level": "Native"}},
      {{"language": "English", "level": "Professional"}}
    ],
    "availability": "Immediate / X weeks notice"
  }}
}}

Raw CV Text:
{cv_text[:3500]}
"""
    return call_groq(prompt, temperature=0.1)



st.set_page_config(
    page_title="SmartTender AI — Inetum",
    page_icon="📋",
    layout="wide"
)

st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #003087; }
    .sub-header { font-size: 1.05rem; color: #555; margin-bottom: 1.5rem; }
    .badge-green { background:#d4edda; color:#155724; padding:4px 10px; border-radius:20px; font-weight:600; }
    .badge-yellow { background:#fff3cd; color:#856404; padding:4px 10px; border-radius:20px; font-weight:600; }
    .badge-red { background:#f8d7da; color:#721c24; padding:4px 10px; border-radius:20px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📋 SmartTender AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Tendering Workflow — Tender Detection · CV Matching · Document Generation</div>', unsafe_allow_html=True)
st.markdown("---")

tab1, tab2, tab3 = st.tabs([
    "🔍 Tender Analysis",
    "👤 Expert CV Matching",
    "📄 Document Generation"
])




with tab1:
    st.header("🔍 Tender Detection & Analysis")
    st.markdown("Upload a tender document (PDF or paste text) to instantly extract requirements, assess relevance, and get a bid recommendation.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📎 Upload Tender Document")
        uploaded_tender = st.file_uploader("Upload Tender (PDF)", type=["pdf"], key="tender_pdf")
        st.markdown("**or**")
        tender_text_input = st.text_area(
            "Paste tender text directly:",
            height=250,
            placeholder="Paste the full tender / call for tender text here..."
        )

    with col2:
        st.markdown("#### ⚙️ Analysis Settings")
        company_profile = st.text_area(
            "Your company's expertise (optional):",
            height=120,
            placeholder="e.g. IT services, ERP implementation, cybersecurity, cloud migration, DevOps, AI/ML..."
        )
        st.info("💡 The AI will assess tender relevance against your company profile if provided.")

    st.markdown("---")

    if st.button("🚀 Analyze Tender", type="primary", use_container_width=True):
        tender_content = ""

        if uploaded_tender:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_tender.getbuffer())
                tmp_path = tmp.name
            tender_content = extract_text_from_pdf(tmp_path)
            os.unlink(tmp_path)
        elif tender_text_input.strip():
            tender_content = tender_text_input.strip()

        if not tender_content or len(tender_content) < 100:
            st.error("❌ Please provide a tender document (PDF or text, minimum 100 characters)")
        else:
            if company_profile.strip():
                tender_content = f"Company expertise context: {company_profile}\n\n---\n\n{tender_content}"

            with st.spinner("🧠 Analyzing tender with AI (Groq 120B)..."):
                result = analyze_tender_document(tender_content)

            if "error" in result:
                st.error(f"❌ Error: {result['error']}")
            else:
                st.success("✅ Tender analyzed successfully!")
                st.session_state['tender_analysis'] = result
                st.session_state['tender_text'] = tender_content

                # Key metrics
                col1, col2, col3, col4 = st.columns(4)
                score = result.get("relevance_score", 0)
                col1.metric("Relevance Score", f"{score}/100")
                col2.metric("Domain", result.get("domain", "N/A"))
                col3.metric("Deadline", result.get("deadline", "N/A"))
                col4.metric("Budget", result.get("estimated_budget", "N/A"))

                st.progress(score / 100)

                # Recommendation badge
                rec = result.get("recommended_action", "REVIEW")
                if rec == "APPLY":
                    st.success(f"✅ **Recommendation: {rec}** — {result.get('reasoning', '')}")
                elif rec == "REVIEW":
                    st.warning(f"🔎 **Recommendation: {rec}** — {result.get('reasoning', '')}")
                else:
                    st.error(f"❌ **Recommendation: {rec}** — {result.get('reasoning', '')}")

                st.markdown("### 📝 Summary")
                st.info(result.get("summary", "N/A"))

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 📋 Key Requirements")
                    for req in result.get("key_requirements", []):
                        st.markdown(f"- {req}")

                    st.markdown("### 🏆 Required Certifications")
                    certs = result.get("required_certifications", [])
                    if certs:
                        for c in certs:
                            st.markdown(f"- 🏅 {c}")
                    else:
                        st.caption("None specified")

                with col2:
                    st.markdown("### 🛠️ Required Expertise")
                    for exp in result.get("required_expertise", []):
                        st.markdown(f"- 💡 {exp}")

                    st.markdown("### 🔑 Mandatory Keywords")
                    keywords = result.get("mandatory_keywords", [])
                    if keywords:
                        st.success(" · ".join(keywords))

               
                st.markdown("---")
                st.download_button(
                    "📥 Export Tender Analysis (JSON)",
                    json.dumps(result, indent=2, ensure_ascii=False),
                    f"tender_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    "application/json"
                )




with tab2:
    st.header("👤 Expert CV Matching")
    st.markdown("Upload expert CVs and match them against tender requirements.")

    mode = st.radio(
        "Mode:",
        ["Match single expert", "Rank multiple experts"],
        horizontal=True
    )

    
    st.markdown("#### 📋 Tender Requirements")

    if 'tender_analysis' in st.session_state:
        st.success("✅ Using tender analyzed in Tab 1")
        tender_reqs = "\n".join(st.session_state['tender_analysis'].get('key_requirements', []))
        tender_title = st.session_state['tender_analysis'].get('tender_title', 'Tender')
    else:
        tender_title = st.text_input("Tender title:", placeholder="e.g. ERP Implementation for Ministry of Finance")
        tender_reqs = st.text_area(
            "Paste tender requirements:",
            height=150,
            placeholder="List the technical and functional requirements from the tender..."
        )

    st.markdown("---")

    if mode == "Match single expert":
        st.markdown("#### 📎 Upload Expert CV")
        expert_cv = st.file_uploader("Expert CV (PDF)", type=["pdf"], key="expert_cv_single")
        expert_name = st.text_input("Expert name:", placeholder="e.g. Meriem Ben Ali")

        if st.button("🎯 Match Expert to Tender", type="primary"):
            if not expert_cv:
                st.error("❌ Please upload an expert CV")
            elif not tender_reqs.strip():
                st.error("❌ Please provide tender requirements")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(expert_cv.getbuffer())
                    tmp_path = tmp.name
                cv_text = extract_text_from_pdf(tmp_path)
                os.unlink(tmp_path)

                with st.spinner("🔍 Matching expert profile against tender..."):
                    result = match_expert_to_tender(cv_text, tender_reqs)

                if "error" in result:
                    st.error(f"❌ {result['error']}")
                else:
                    st.success("✅ Matching complete!")
                    st.session_state['matched_expert'] = {
                        "name": expert_name or "Expert",
                        "cv_text": cv_text,
                        "match_result": result
                    }

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Match Score", f"{result.get('match_score', 0)}%")
                    col2.metric("Compliance Score", f"{result.get('compliance_score', 0)}%")
                    col3.metric("Suggested Role", result.get('suggested_role_in_bid', 'N/A'))

                    rec = result.get("recommendation", "")
                    if "STRONG" in rec:
                        st.success(f"🎉 {rec}")
                    elif "GOOD" in rec:
                        st.info(f"👍 {rec}")
                    elif "PARTIAL" in rec:
                        st.warning(f"🤔 {rec}")
                    else:
                        st.error(f"❌ {rec}")

                    st.info(result.get("profile_summary", ""))

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**✅ Matched Skills**")
                        for s in result.get("matched_skills", []):
                            st.markdown(f"- {s}")
                        st.markdown("**🏅 Matched Certifications**")
                        for c in result.get("matched_certifications", []):
                            st.markdown(f"- {c}")
                    with col2:
                        st.markdown("**⚠️ Missing Skills**")
                        for s in result.get("missing_skills", []):
                            st.markdown(f"- {s}")
                        st.markdown("**❌ Missing Certifications**")
                        for c in result.get("missing_certifications", []):
                            st.markdown(f"- {c}")

                    st.download_button(
                        "📥 Export Match Report (JSON)",
                        json.dumps({"expert": expert_name, "tender": tender_title, "result": result}, indent=2),
                        f"expert_match_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                        "application/json"
                    )

    else:  
        st.markdown("#### 📎 Upload Multiple Expert CVs")
        expert_cvs = st.file_uploader("Expert CVs (PDF, multiple)", type=["pdf"], accept_multiple_files=True, key="expert_cvs_multi")

        if st.button("🏆 Rank All Experts", type="primary"):
            if not expert_cvs:
                st.error("❌ Please upload at least 2 CVs")
            elif not tender_reqs.strip():
                st.error("❌ Please provide tender requirements")
            else:
                expert_profiles = []

                with st.spinner("📊 Extracting expert profiles..."):
                    for cv_file in expert_cvs:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(cv_file.getbuffer())
                            tmp_path = tmp.name
                        cv_text = extract_text_from_pdf(tmp_path)
                        os.unlink(tmp_path)

                       
                        quick = call_groq(f"""
Extract from this CV: name, top 5 skills, years of experience.
Return JSON: {{"name":"","skills":[],"experience":""}}
CV: {cv_text[:1500]}
""")
                        quick["cv_text"] = cv_text
                        expert_profiles.append(quick)

                with st.spinner("🎯 Ranking experts against tender..."):
                    ranking_result = rank_experts(expert_profiles, tender_reqs)

                st.success("✅ Ranking complete!")
                st.session_state['expert_profiles'] = expert_profiles
                st.session_state['ranking'] = ranking_result

                if "error" not in ranking_result:
                    st.markdown("### 🏆 Expert Ranking")

                    for expert in ranking_result.get("ranking", []):
                        rank = expert.get("rank", "?")
                        score = expert.get("score", 0)
                        color = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "🔸"

                        with st.expander(f"{color} #{rank} — {expert.get('expert_name', 'N/A')} — Score: {score}%"):
                            st.write(f"**Suggested role:** {expert.get('suggested_role', 'N/A')}")
                            st.write(f"**Justification:** {expert.get('justification', 'N/A')}")

                    st.markdown("### 💡 Team Recommendation")
                    st.success(ranking_result.get("team_recommendation", "N/A"))

                    gaps = ranking_result.get("coverage_gaps", [])
                    if gaps:
                        st.markdown("### ⚠️ Coverage Gaps")
                        for g in gaps:
                            st.warning(f"- {g}")




with tab3:
    st.header("📄 AI Document Generation")
    st.markdown("Generate standardized tender documents: technical offer and expert CVs.")

    doc_type = st.radio(
        "Document to generate:",
        ["📝 Technical Offer", "👤 Standardized Expert CV"],
        horizontal=True
    )

    if doc_type == "📝 Technical Offer":
        st.markdown("### 📝 Generate Technical Offer")

        company_name = st.text_input("Company name:", value="Inetum Tunisie")

        if 'tender_analysis' in st.session_state:
            st.success("✅ Tender data loaded from Tab 1")
            tender_data = st.session_state['tender_analysis']
        else:
            tender_title_gen = st.text_input("Tender title:", key="gen_title")
            tender_reqs_gen = st.text_area("Tender requirements:", height=150, key="gen_reqs")
            tender_data = {"tender_title": tender_title_gen, "key_requirements": [tender_reqs_gen], "domain": "IT"}

        experts_for_offer = []
        if 'ranking' in st.session_state:
            st.success("✅ Expert ranking loaded from Tab 2")
            for e in st.session_state['ranking'].get("ranking", [])[:3]:
                experts_for_offer.append({
                    "name": e.get("expert_name", "Expert"),
                    "role": e.get("suggested_role", "Consultant"),
                    "score": e.get("score", 0)
                })
        else:
            st.info("ℹ️ Run Expert CV Matching first, or enter manually below")
            manual_experts = st.text_area(
                "Expert names and roles (one per line: Name | Role):",
                placeholder="Ahmed Ben Salah | Project Manager\nSonia Trabelsi | Lead Developer",
                height=100
            )
            if manual_experts.strip():
                for line in manual_experts.strip().split("\n"):
                    parts = line.split("|")
                    if len(parts) >= 2:
                        experts_for_offer.append({"name": parts[0].strip(), "role": parts[1].strip(), "score": "N/A"})

        if st.button("📄 Generate Technical Offer", type="primary"):
            if not experts_for_offer:
                st.error("❌ Please provide at least one expert")
            else:
                with st.spinner("✍️ Generating technical offer..."):
                    offer = generate_technical_offer(tender_data, experts_for_offer, company_name)

                if "error" in offer:
                    st.error(f"❌ {offer['error']}")
                else:
                    st.success("✅ Technical offer generated!")

                    st.markdown(f"## {offer.get('document_title', 'Technical Offer')}")
                    st.markdown(f"**Company:** {offer.get('company_name', company_name)}")
                    st.markdown("---")

                    st.markdown("### 📌 Executive Summary")
                    st.write(offer.get("executive_summary", ""))

                    st.markdown("### 🎯 Understanding of Requirements")
                    st.write(offer.get("understanding_of_requirements", ""))

                    approach = offer.get("proposed_approach", {})
                    st.markdown("### 🛠️ Proposed Approach")
                    st.write(approach.get("methodology", ""))

                    for phase in approach.get("phases", []):
                        with st.expander(f"📅 {phase.get('phase')} — {phase.get('duration')}"):
                            for d in phase.get("deliverables", []):
                                st.markdown(f"- {d}")

                    st.markdown("### 👥 Team Composition")
                    for member in offer.get("team_composition", []):
                        st.markdown(f"- **{member.get('role')}**: {member.get('profile')} ({member.get('allocation')})")

                    st.markdown("### ⭐ Why Choose Us")
                    for w in offer.get("why_us", []):
                        st.markdown(f"- ✅ {w}")

                    st.markdown("### 📜 Compliance Statement")
                    st.success(offer.get("compliance_statement", ""))

                    st.download_button(
                        "📥 Download Technical Offer (JSON)",
                        json.dumps(offer, indent=2, ensure_ascii=False),
                        f"technical_offer_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                        "application/json"
                    )

    else:
        st.markdown("### 👤 Generate Standardized Expert CV")
        st.markdown("Reformat an expert CV into the standard format required for tender submissions.")

        col1, col2 = st.columns(2)
        with col1:
            expert_cv_gen = st.file_uploader("Expert CV (PDF)", type=["pdf"], key="gen_cv")
        with col2:
            tender_title_cv = st.text_input("Tender title:", placeholder="For which tender?")
            role_in_bid = st.text_input("Proposed role in bid:", placeholder="e.g. Technical Lead, Project Manager")

        if st.button("📋 Generate Standardized CV", type="primary"):
            if not expert_cv_gen:
                st.error("❌ Please upload the expert's CV")
            elif not role_in_bid.strip():
                st.error("❌ Please specify the proposed role")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(expert_cv_gen.getbuffer())
                    tmp_path = tmp.name
                cv_text = extract_text_from_pdf(tmp_path)
                os.unlink(tmp_path)

                with st.spinner("📝 Reformatting expert CV for tender submission..."):
                    result = generate_standardized_cv(cv_text, tender_title_cv, role_in_bid)

                if "error" in result:
                    st.error(f"❌ {result['error']}")
                else:
                    st.success("✅ Standardized CV generated!")
                    cv_data = result.get("standardized_cv", {})

                    st.markdown(f"## {cv_data.get('full_name', 'Expert')} — {cv_data.get('proposed_role', role_in_bid)}")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Experience", cv_data.get("years_of_experience", "N/A"))
                    col2.metric("Availability", cv_data.get("availability", "N/A"))
                    col3.metric("Languages", len(cv_data.get("languages", [])))

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**🎓 Education**")
                        for edu in cv_data.get("education", []):
                            st.markdown(f"- {edu.get('degree')} — {edu.get('institution')} ({edu.get('year')})")

                        st.markdown("**🏅 Certifications**")
                        for cert in cv_data.get("certifications", []):
                            st.markdown(f"- {cert}")

                        st.markdown("**🛠️ Key Skills**")
                        skills = cv_data.get("key_skills", [])
                        if skills:
                            st.success(" · ".join(skills))

                    with col2:
                        st.markdown("**🌍 Languages**")
                        for lang in cv_data.get("languages", []):
                            st.markdown(f"- {lang.get('language')}: {lang.get('level')}")

                        st.markdown("**💼 Relevant Experience**")
                        for exp in cv_data.get("relevant_experience", [])[:3]:
                            with st.expander(f"📌 {exp.get('project', 'Project')} — {exp.get('client', 'N/A')}"):
                                st.write(f"**Role:** {exp.get('role')} | **Duration:** {exp.get('duration')}")
                                st.write(exp.get("description", ""))
                                if exp.get("technologies"):
                                    st.caption("Tech: " + ", ".join(exp["technologies"]))

                    st.download_button(
                        "📥 Download Standardized CV (JSON)",
                        json.dumps(cv_data, indent=2, ensure_ascii=False),
                        f"standardized_cv_{cv_data.get('full_name','expert').replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.json",
                        "application/json"
                    )




st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("📋 **SmartTender AI** — Inetum Challenge")
 
with col2:
    
    st.caption("🔍 AI Tender Detection · CV Matching · Doc Generation")
