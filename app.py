"""
app.py  –  Smart Email Reply Generator
Streamlit  |  TF-IDF Retrieval + Intent-Based Template Fallback
"""

import os, re, pickle, time, html as htmllib
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
import nltk

for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Smart Email Reply Generator",
                   page_icon="✉️", layout="wide",
                   initial_sidebar_state="expanded")

MODEL_PATH          = os.path.join("model", "email_model.pkl")
RETRIEVAL_THRESHOLD = 0.40   # only use dataset replies if score is very strong
TOP_K               = 5

_stops = set(stopwords.words("english"))
_lem   = WordNetLemmatizer()

# ─────────────────────────────────────────────────────────────────────
# Intent templates  –  each intent has THREE tones: [Formal, Brief, Casual]
# KEY RULE: replies are written from the perspective of the RECIPIENT
# answering the email. Match what the SENDER is asking for.
# ─────────────────────────────────────────────────────────────────────
INTENTS = {
    # ── Sender is asking YOU to send/share a file, report, or document ──
    "Report Request": {
        "kw": ["send me","please send","can you send","could you send",
               "share the report","share the document","share the file",
               "need the report","need the document","updated report",
               "latest report","send the report","send the update",
               "send the file","request the","requesting","by today",
               "by tomorrow","by end of day","as soon as possible",
               "please provide","please share","kindly send","kindly share",
               "when will you send","when can you send"],
        "replies": {
            "Formal":  "Thank you for your request. I am working on this and will share the requested materials with you shortly. Please let me know if you need anything specific highlighted.",
            "Brief":   "Will send the requested items to you shortly. Apologies for any wait.",
            "Casual":  "On it! I'll get this over to you ASAP. 👍",
        },
    },
    # ── Sender has submitted / shared a report or document with YOU ──
    "Report Received": {
        "kw": ["please find attached","attached herewith","i have attached",
               "i have shared","attached is","please find enclosed",
               "i am sharing","i am attaching","i have submitted",
               "submitting the report","submission","i have sent",
               "please review the attached","review the document",
               "have a look at","please go through","find below",
               "draft report","final report","herewith attached"],
        "replies": {
            "Formal":  "Thank you for sharing this with me. I have reviewed the contents and it looks good overall. I will share any detailed feedback or comments shortly.",
            "Brief":   "Received and reviewed — looks solid. Will share notes soon.",
            "Casual":  "Got it, thanks! Had a quick look — looks great overall. I'll send over any thoughts shortly.",
        },
    },
    # ── Sender is asking to schedule a call or meeting ──
    "Meeting Request": {
        "kw": ["meet","meeting","schedule","call","discuss","conference",
               "appointment","available","calendar","slot","book","booking",
               "zoom","teams","arrange","catch up","connect","sync",
               "set up a call","set up a meeting","free for a call"],
        "replies": {
            "Formal":  "Thank you for reaching out. I would be pleased to schedule a meeting. I will review my calendar and confirm the requested time with you shortly.",
            "Brief":   "Happy to meet. I will check my schedule and get back to you to confirm.",
            "Casual":  "Sure, happy to catch up! Let me check my calendar and I'll confirm with you soon. 😊",
        },
    },
    # ── Sender wants information, a status, or an explanation ──
    "Information Request": {
        "kw": ["information","info","details","status update","what is the status",
               "tell me","explain","clarify","question","query",
               "wanted to know","would like to know","let me know",
               "what is","how does","how to","where can i",
               "could you explain","can you clarify","kindly let me know"],
        "replies": {
            "Formal":  "Thank you for your inquiry. I will look into this carefully and revert with a comprehensive response at the earliest opportunity.",
            "Brief":   "Noted — I will get you the details shortly.",
            "Casual":  "On it! Will get back to you with everything you need ASAP.",
        },
    },
    # ── Sender is reporting a problem or issue ──
    "Complaint / Issue": {
        "kw": ["problem","issue","complaint","error","wrong","broken",
               "not working","unable","cannot","failed","failure","trouble",
               "help","support","fix","portal","login","access","unable to book",
               "could not","couldn't","doesn't work","does not work",
               "facing an issue","having trouble","getting an error"],
        "replies": {
            "Formal":  "I sincerely apologise for the inconvenience caused. I have escalated this matter to the relevant team and you will receive a resolution within 24 hours. I appreciate your patience.",
            "Brief":   "Sorry for the trouble — I am escalating this now. You'll hear back within 24 hours.",
            "Casual":  "Ugh, so sorry about that! I'm on it right now and will make sure this gets sorted out ASAP.",
        },
    },
    # ── Sender is following up on something previously sent ──
    "Follow-Up": {
        "kw": ["follow up","followup","following up","checking in","wanted to check",
               "any update","any news","heard back","still waiting","no response",
               "gentle reminder","just a reminder","nudge","circling back",
               "have you had a chance","just checking"],
        "replies": {
            "Formal":  "Thank you for your follow-up. I apologise for the delay in responding. I am currently reviewing the matter and will revert with a comprehensive update by end of this week.",
            "Brief":   "Thanks for the nudge — I'll have an update for you by tomorrow.",
            "Casual":  "Sorry for the wait! I'm on it and will get back to you before end of day today, promise.",
        },
    },
    # ── Sender is expressing thanks or appreciation ──
    "Thank You": {
        "kw": ["thank you","thanks","grateful","appreciate","gratitude",
               "wonderful","great work","excellent","amazing","fantastic",
               "well done","impressive","brilliant","kudos"],
        "replies": {
            "Formal":  "Thank you for your kind words. It has been a genuine pleasure collaborating with you and I look forward to our continued partnership.",
            "Brief":   "Thank you — really glad it was helpful!",
            "Casual":  "Aw, thanks so much! That really means a lot 😊 Looking forward to working together again!",
        },
    },
    # ── Sender needs something approved or confirmed ──
    "Approval Request": {
        "kw": ["approve","approval","permission","authorize","confirm",
               "sign off","your thoughts","your opinion","need your approval",
               "require your","green light","go ahead","clearance",
               "please approve","need your confirmation","awaiting approval"],
        "replies": {
            "Formal":  "Thank you for submitting this for review. I have carefully considered the details and I am pleased to approve the request. Please proceed as planned.",
            "Brief":   "Reviewed and approved — go ahead.",
            "Casual":  "Looks great! You've got the green light — go for it! 👍",
        },
    },
    # ── Sender is introducing themselves for the first time ──
    "Introduction": {
        "kw": ["introduce","introduction","my name is","i am writing to",
               "reaching out","getting in touch","pleased to meet",
               "nice to meet","first time reaching","new here","connect with you"],
        "replies": {
            "Formal":  "It is a pleasure to connect. Thank you for taking the time to write. I would be glad to explore potential areas of collaboration and will be in touch to discuss further.",
            "Brief":   "Great to connect! Let's find a time to chat soon.",
            "Casual":  "Hey, lovely to meet you! Thanks for reaching out — let's definitely find a time to connect.",
        },
    },
    # ── Fallback for anything else ──
    "General": {
        "kw": [],
        "replies": {
            "Formal":  "Thank you for your email. I have received your message and will review the contents carefully. I will respond with a detailed reply at the earliest opportunity.",
            "Brief":   "Thanks for your message — I will get back to you shortly.",
            "Casual":  "Got your message! I'll get back to you as soon as I can.",
        },
    },
}

TONE_ORDER = ["Formal", "Brief", "Casual"]

# Phrases that strongly signal the sender is REQUESTING something from you
REQUEST_SIGNALS = [
    "please send","can you send","could you send","send me","share with me",
    "please share","kindly send","kindly share","please provide","could you provide",
    "can you provide","please do","could you do","can you do","please help",
    "i need","i want","we need","we want","i would like","by today",
    "by tomorrow","as soon as possible","asap","urgently","at the earliest",
    "please let me know","let me know","please update me","update me",
    "requesting","request you to","kindly","please","by end of day",
]

# Phrases that strongly signal the sender is PROVIDING/SUBMITTING something
SUBMIT_SIGNALS = [
    "please find attached","attached herewith","i have attached","attached is",
    "i have sent","i have shared","i am sharing","i am sending","i am attaching",
    "have submitted","submission","please review the attached","find below",
    "herewith","enclosed please","please find enclosed",
]


def detect_intent(text: str) -> str:
    """Detect intent with request-vs-submission awareness."""
    low = text.lower()

    # Check if sender is requesting vs submitting
    is_request  = any(s in low for s in REQUEST_SIGNALS)
    is_submit   = any(s in low for s in SUBMIT_SIGNALS)

    # If clearly requesting a report/file → Report Request
    report_kw = ["report","document","file","update","draft","data","spreadsheet"]
    has_report_kw = any(k in low for k in report_kw)
    if has_report_kw and is_request and not is_submit:
        return "Report Request"
    # If clearly submitting/sharing a report → Report Received
    if has_report_kw and is_submit and not is_request:
        return "Report Received"

    # Score all intents by keyword matches
    best, best_n = "General", 0
    for name, data in INTENTS.items():
        if name == "General":
            continue
        n = sum(1 for k in data["kw"] if k in low)
        if n > best_n:
            best, best_n = name, n
    return best


def template_replies(email_text: str, subject: str,
                     tone_filter: str, top_k: int) -> list:
    intent  = detect_intent(email_text + " " + subject)
    tmpl    = INTENTS[intent]["replies"]

    tones = TONE_ORDER if tone_filter == "All" else [tone_filter]
    out   = []
    for tone in tones:
        if len(out) >= top_k:
            break
        if tone in tmpl:
            out.append({
                "rank":   len(out) + 1,
                "reply":  tmpl[tone],
                "score":  0.0,
                "tone":   tone,
                "source": "template",
                "intent": intent,
            })
    # If still nothing (edge case), return all tones
    if not out:
        for tone in TONE_ORDER:
            if len(out) >= top_k:
                break
            if tone in tmpl:
                out.append({"rank": len(out)+1, "reply": tmpl[tone],
                            "score": 0.0, "tone": tone,
                            "source": "template", "intent": intent})
    return out


# ─────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;background:#0a0e1a;color:#f1f5f9;}
.stApp{background:linear-gradient(135deg,#0a0e1a 0%,#0d1226 50%,#0a0e1a 100%);}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:1rem!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1629,#111827);
  border-right:1px solid rgba(255,255,255,.07);}
.hero{background:linear-gradient(135deg,rgba(59,130,246,.14),rgba(139,92,246,.10),rgba(6,182,212,.08));
  border:1px solid rgba(59,130,246,.22);border-radius:22px;
  padding:2.2rem 2.6rem;margin-bottom:1.6rem;}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:2.4rem;font-weight:700;
  background:linear-gradient(135deg,#60a5fa,#a78bfa,#34d399);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;margin:0 0 .45rem;line-height:1.15;}
.hero-sub{color:#94a3b8;font-size:.97rem;line-height:1.65;margin:0;}
.hero-tag{display:inline-flex;align-items:center;gap:5px;
  background:rgba(59,130,246,.14);border:1px solid rgba(59,130,246,.3);
  border-radius:100px;padding:3px 12px;font-size:.72rem;font-weight:600;
  color:#93c5fd;letter-spacing:.05em;margin-bottom:.85rem;}
.slabel{font-size:.71rem;font-weight:700;letter-spacing:.14em;
  text-transform:uppercase;color:#475569;margin-bottom:.6rem;}
.hdiv{height:1px;background:linear-gradient(90deg,transparent,rgba(255,255,255,.08),transparent);margin:1.2rem 0;}
.stTextArea textarea,.stTextInput input{
  background:rgba(255,255,255,.04)!important;
  border:1px solid rgba(255,255,255,.11)!important;
  border-radius:12px!important;color:#f1f5f9!important;
  font-family:'Inter',sans-serif!important;font-size:.94rem!important;
  transition:border-color .2s,box-shadow .2s!important;}
.stTextArea textarea:focus,.stTextInput input:focus{
  border-color:rgba(59,130,246,.5)!important;
  box-shadow:0 0 0 3px rgba(59,130,246,.11)!important;}
.stButton>button{width:100%!important;
  background:linear-gradient(135deg,#3b82f6,#6366f1)!important;
  color:#fff!important;font-family:'Inter',sans-serif!important;
  font-weight:600!important;font-size:.97rem!important;
  padding:.70rem 2rem!important;border:none!important;
  border-radius:13px!important;
  box-shadow:0 4px 18px rgba(99,102,241,.32)!important;
  transition:all .22s ease!important;}
.stButton>button:hover{transform:translateY(-2px)!important;
  box-shadow:0 8px 28px rgba(99,102,241,.48)!important;}
.card-box{border-radius:14px;padding:1.1rem 1.4rem .8rem;
  border:1px solid rgba(255,255,255,.09);margin-bottom:.25rem;
  animation:fsIn .42s ease forwards;opacity:0;}
.card-box:nth-child(1){animation-delay:.04s}
.card-box:nth-child(2){animation-delay:.13s}
.card-box:nth-child(3){animation-delay:.22s}
@keyframes fsIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.card-hdr{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:7px;}
.card-rank{font-family:'Space Grotesk',sans-serif;font-size:.72rem;font-weight:700;
  color:#475569;letter-spacing:.08em;text-transform:uppercase;}
.bdgs{display:flex;gap:5px;align-items:center;flex-wrap:wrap;}
.b{display:inline-flex;align-items:center;gap:4px;border-radius:100px;
  padding:2px 10px;font-size:.68rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase;}
.tf{background:rgba(59,130,246,.14);border:1px solid rgba(59,130,246,.28);color:#93c5fd;}
.tb{background:rgba(16,185,129,.14);border:1px solid rgba(16,185,129,.26);color:#6ee7b7;}
.tc{background:rgba(245,158,11,.14);border:1px solid rgba(245,158,11,.26);color:#fcd34d;}
.bd{background:rgba(59,130,246,.10);border:1px solid rgba(59,130,246,.22);color:#7dd3fc;}
.bt{background:rgba(16,185,129,.10);border:1px solid rgba(16,185,129,.20);color:#6ee7b7;}
.bi{background:rgba(139,92,246,.10);border:1px solid rgba(139,92,246,.20);color:#c4b5fd;}
.bq{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.10);}
.reply-body{color:#e2e8f0;font-size:.96rem;line-height:1.82;
  padding:.85rem 1rem;border-radius:10px;
  background:rgba(255,255,255,.025);
  border:1px solid rgba(255,255,255,.05);
  margin:.3rem 0 .2rem;word-break:break-word;}
.stat{display:flex;justify-content:space-between;align-items:center;
  background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07);
  border-radius:11px;padding:.78rem 1rem;margin-bottom:.55rem;}
.stat-l{font-size:.76rem;color:#94a3b8;font-weight:500;}
.stat-v{font-size:.94rem;font-weight:700;font-family:'Space Grotesk',sans-serif;color:#60a5fa;}
.stSelectbox>div>div{background:rgba(255,255,255,.04)!important;
  border:1px solid rgba(255,255,255,.11)!important;
  border-radius:11px!important;color:#f1f5f9!important;}
.notice{border-radius:11px;padding:.70rem 1rem;margin-bottom:.9rem;font-size:.80rem;line-height:1.55;}
.empty{text-align:center;padding:3.5rem 2rem;
  background:rgba(255,255,255,.018);
  border:1px dashed rgba(255,255,255,.08);border-radius:18px;}
.how-c{background:rgba(255,255,255,.028);border:1px solid rgba(255,255,255,.07);
  border-radius:13px;padding:1.15rem;text-align:center;}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#3b82f6,#8b5cf6)!important;}
.stExpander{border:none!important;background:transparent!important;}
details[data-testid="stExpander"]>summary{
  font-size:.76rem!important;color:#475569!important;font-weight:600!important;
  padding:.35rem .5rem!important;}
::-webkit-scrollbar{width:5px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,.13);border-radius:100px;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def clean_text(t):
    if not isinstance(t, str): return ""
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return " ".join(_lem.lemmatize(w) for w in t.split()
                    if w not in _stops and len(w) > 2)


def clean_reply_for_display(text: str) -> str:
    """Strip email threading artifacts, headers, and quoted content."""
    if not isinstance(text, str):
        return ""
    # Remove everything from 'On <date>...wrote:' onwards (quoted thread)
    text = re.sub(r'On\s+\w+.*?wrote\s*:', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Remove '-----Original Message-----' and below
    text = re.sub(r'-{3,}.*', '', text, flags=re.DOTALL)
    # Remove lines starting with '>' (quoted email lines)
    lines = [l for l in text.split('\n') if not l.strip().startswith('>')]
    text = '\n'.join(lines)
    # Remove email addresses
    text = re.sub(r'<[^>]+@[^>]+>', '', text)
    # Remove common raw email header lines
    text = re.sub(r'^(From|To|Cc|Bcc|Subject|Date|Sent|Reply-To):.*$', '',
                  text, flags=re.MULTILINE | re.IGNORECASE)
    # Remove lines that look like metadata (e.g. 'H <HDR22...')
    text = re.sub(r'^H\s*<.*$', '', text, flags=re.MULTILINE)
    # Remove lines that are only punctuation/whitespace
    lines = [l for l in text.split('\n')
             if len(re.sub(r'[^a-zA-Z]', '', l)) > 2]
    text = '\n'.join(lines).strip()
    # Collapse excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text


def bar_color(s):
    if s >= .55: return "#10b981"
    if s >= .35: return "#3b82f6"
    if s >= .20: return "#8b5cf6"
    return "#f59e0b"


def tone_cls(tone):
    return {"Formal":"tf","Brief":"tb","Casual":"tc"}.get(tone,"tf")


def tone_icon(tone):
    return {"Formal":"🏛️","Brief":"⚡","Casual":"💬"}.get(tone,"✉️")


def badge(text, cls, extra=""):
    return f'<span class="b {cls}" {extra}>{text}</span>'


# ─────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH): return None
    with open(MODEL_PATH,"rb") as f: return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────────────────────────────

def retrieve(email_text, subject, payload, tone_filter, top_k):
    vec, mat, df = payload["vectorizer"], payload["tfidf_matrix"], payload["df"]
    q = clean_text(subject + " " + email_text)
    if not q.strip(): return [], 0.0
    qv  = vec.transform([q])
    scs = cosine_similarity(qv, mat).flatten()
    if tone_filter != "All":
        scs = scs * (df["tone"] == tone_filter).values
    idx  = scs.argsort()[::-1][:top_k * 3]
    best = float(scs[idx[0]]) if len(idx) else 0.0
    out, seen = [], set()
    for i in idx:
        if len(out) >= top_k: break
        sc = float(scs[i])
        if sc < RETRIEVAL_THRESHOLD: break
        r = df["EmailReply"].iloc[i]
        if not isinstance(r, str): continue
        # Clean the reply before showing it
        r_clean = clean_reply_for_display(r)
        # Discard if cleaned reply is too short or essentially empty
        if len(r_clean.split()) < 6: continue
        k = r_clean[:60]
        if k in seen: continue
        seen.add(k)
        out.append({"rank":len(out)+1,"reply":r_clean,"score":sc,
                    "tone":df["tone"].iloc[i],"source":"dataset","intent":None})
    return out, best


def generate(email_text, subject, payload, tone_filter, top_k):
    ds, best = retrieve(email_text, subject, payload, tone_filter, top_k)
    if len(ds) >= max(1, top_k // 2):
        return ds, "dataset", best
    return template_replies(email_text, subject, tone_filter, top_k), "template", 0.0


# ─────────────────────────────────────────────────────────────────────
# Reply card  –  uses ONLY native Streamlit for similarity bar
#               (no nested HTML that can break)
# ─────────────────────────────────────────────────────────────────────

def render_card(result, idx):
    rank   = result["rank"]
    reply  = result["reply"]
    tone   = result["tone"]
    score  = result["score"]
    source = result.get("source","template")
    intent = result.get("intent","")
    is_ds  = source == "dataset"

    border = "#3b82f6" if is_ds else "#10b981"
    bg     = "#111c2e" if is_ds else "#0f1e18"

    # ── Badge HTML ───────────────────────────────────────────────────
    bdgs = badge(f"{tone_icon(tone)} {htmllib.escape(tone)}", tone_cls(tone))
    if is_ds:
        pct = min(int(score * 100), 100)
        bc  = bar_color(score)
        if   score >= .5:  ql, qc = "High Match", "#10b981"
        elif score >= .35: ql, qc = "Good Match",  "#3b82f6"
        else:              ql, qc = "Match",        "#8b5cf6"
        bdgs += " " + badge("📂 Dataset", "bd")
        bdgs += f' <span class="b bq" style="color:{qc};">{ql}</span>'
    else:
        bdgs += " " + badge("✨ Generated", "bt")
        if intent:
            bdgs += " " + badge(f"🎯 {htmllib.escape(intent)}", "bi")

    # ── Card header (simple, shallow HTML — no nested content) ───────
    st.markdown(f"""
<div class="card-box" style="background:{bg};border-left:3px solid {border};">
  <div class="card-hdr">
    <span class="card-rank">Suggestion #{rank}</span>
    <div class="bdgs">{bdgs}</div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Similarity bar via native Streamlit (dataset only) ───────────
    if is_ds:
        pct = min(int(score * 100), 100)
        bc  = bar_color(score)
        c1, c2, c3 = st.columns([2, 9, 1])
        with c1:
            st.markdown(
                '<span style="font-size:.68rem;font-weight:700;'
                'color:#475569;text-transform:uppercase;'
                'letter-spacing:.06em;">Similarity</span>',
                unsafe_allow_html=True)
        with c2:
            st.progress(pct / 100)
        with c3:
            st.markdown(
                f'<span style="font-size:.76rem;font-weight:700;'
                f'color:{bc};">{pct}%</span>',
                unsafe_allow_html=True)

    # ── Reply body (escaped, safe) ────────────────────────────────────
    safe = htmllib.escape(reply).replace("\n", "<br>")
    st.markdown(
        f'<div class="reply-body">{safe}</div>',
        unsafe_allow_html=True)

    # ── Copy (expander with built-in copy icon on code block) ─────────
    with st.expander(f"📋 Copy Reply #{rank}"):
        st.code(reply, language=None)

    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────

def sidebar(payload):
    with st.sidebar:
        st.markdown("""
<div style="text-align:center;padding:1rem 0 .4rem">
  <div style="font-size:2.2rem">✉️</div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.06rem;font-weight:700;
       background:linear-gradient(135deg,#60a5fa,#a78bfa);
       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
       margin-top:.3rem">Email Reply AI</div>
  <div style="font-size:.70rem;color:#475569;margin-top:.18rem">
    TF-IDF · Intent Detection · Tone-Matched
  </div>
</div>""", unsafe_allow_html=True)

        st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)
        st.markdown("### 📊 Model Stats")
        if payload:
            s = payload.get("stats", {})
            for lbl, val in [
                ("📧 Email Pairs",    f"{s.get('total_pairs',0):,}"),
                ("👤 Unique Senders", f"{s.get('unique_senders',0)}"),
                ("📝 Avg Email",      f"{s.get('avg_email_len',0)} words"),
                ("💬 Avg Reply",      f"{s.get('avg_reply_len',0)} words"),
            ]:
                st.markdown(f"""
<div class="stat"><span class="stat-l">{lbl}</span>
<span class="stat-v">{val}</span></div>""", unsafe_allow_html=True)

            st.markdown("### 🎨 Tone Distribution")
            td    = s.get("tone_dist", {})
            total = sum(td.values()) or 1
            clrs  = {"Formal":"#3b82f6","Brief":"#10b981","Casual":"#f59e0b"}
            for t, cnt in sorted(td.items(), key=lambda x: -x[1]):
                pct = cnt / total * 100
                c   = clrs.get(t,"#8b5cf6")
                st.markdown(f"""
<div style="margin-bottom:.55rem">
  <div style="display:flex;justify-content:space-between;font-size:.75rem;margin-bottom:3px">
    <span style="color:{c};font-weight:600">{tone_icon(t)} {t}</span>
    <span style="color:#94a3b8">{cnt} ({pct:.0f}%)</span>
  </div>
  <div style="background:rgba(255,255,255,.06);border-radius:100px;height:4px;overflow:hidden">
    <div style="width:{pct}%;height:100%;background:{c};border-radius:100px"></div>
  </div>
</div>""", unsafe_allow_html=True)
        else:
            st.warning("Run `python train_model.py` first.")

        st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)
        st.markdown("### ⚙️ Settings")
        top_k = st.slider("Max Suggestions", 1, 3, 3,
                          help="Tone filter 'All' returns Formal + Brief + Casual")
        tf = st.selectbox("Filter by Tone",
                          ["All","Formal","Brief","Casual"],
                          help="Each tone gives a distinctly different reply style")

        st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)
        st.markdown("### 🧠 How It Works")
        st.markdown("""
<div style="font-size:.76rem;color:#475569;line-height:1.72">
 <b style="color:#94a3b8">Step 1</b> TF-IDF similarity on 939 email pairs<br>
 <b style="color:#94a3b8">Step 2</b> Score ≥20% → use dataset reply<br>
 <b style="color:#94a3b8">Step 3</b> Else → detect intent → generate<br>
 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Formal / Brief / Casual reply<br><br>
 <b style="color:#94a3b8">Stack:</b> Python · Streamlit · scikit-learn · NLTK
</div>""", unsafe_allow_html=True)

    return top_k, tf


# ─────────────────────────────────────────────────────────────────────
# Examples
# ─────────────────────────────────────────────────────────────────────

EXAMPLES = [
    {"label":"📅 Schedule a Meeting",
     "subject":"Meeting Request",
     "body":"Hi, I wanted to check if you are available for a quick call this week to discuss the project progress. Please let me know your convenient time slots."},
    {"label":"📋 Report Feedback",
     "subject":"Submitting Report",
     "body":"Hello, I have attached the monthly report for your review. Please go through it and share your feedback when you get a chance."},
    {"label":"🆘 Report a Problem",
     "subject":"Portal Issue",
     "body":"I am unable to log in to the portal. I have tried multiple times but keep getting an error. Could you please help me resolve this as soon as possible?"},
    {"label":"🤝 Follow Up",
     "subject":"Following Up",
     "body":"I just wanted to follow up on my previous email regarding the proposal I shared last week. Have you had a chance to review it?"},
    {"label":"✅ Request Approval",
     "subject":"Approval Needed",
     "body":"Please review the plan I have attached and let me know if you can provide your approval. I need your confirmation before we move to the next stage."},
]


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    payload     = load_model()
    top_k, tf   = sidebar(payload)

    # Hero
    st.markdown("""
<div class="hero">
  <div class="hero-tag">✨ TF-IDF Retrieval + Tone-Matched Templates</div>
  <h1 class="hero-title">Smart Email Reply Generator</h1>
  <p class="hero-sub">
    Paste any email — our NLP engine retrieves the best-matching reply from 939 real email pairs.
    When no close match exists, it detects your email's <b>intent</b> and generates three
    distinctly different replies: <b>Formal</b>, <b>Brief</b>, and <b>Casual</b>.
  </p>
</div>""", unsafe_allow_html=True)

    if payload is None:
        st.error("🚫 Model not found. Run `python train_model.py` first.")
        return

    defs = {"body":"","subject":"","results":[],"searched":False,"src":"","best":0.0}
    for k, v in defs.items():
        if k not in st.session_state:
            st.session_state[k] = v

    col_l, col_r = st.columns([1, 1], gap="large")

    # ── LEFT ─────────────────────────────────────────────────────────
    with col_l:
        st.markdown('<div class="slabel">📨 Compose Your Email</div>',
                    unsafe_allow_html=True)

        subj = st.text_input("Subject Line (optional)",
                             value=st.session_state.subject,
                             placeholder="e.g. Report Submission / Meeting Request",
                             key="si")
        body = st.text_area("Email Body",
                            value=st.session_state.body,
                            placeholder=(
                                "Paste the email you received and need to reply to…\n\n"
                                "Example:\nHello, I have attached the monthly report. "
                                "Please review and share your feedback."
                            ),
                            height=230, key="bi")

        wc = len(body.split()) if body.strip() else 0
        st.markdown(f'<div style="font-size:.70rem;color:#334155;'
                    f'text-align:right;margin-top:-.4rem;margin-bottom:.85rem">'
                    f'{wc} word{"s" if wc!=1 else ""}</div>',
                    unsafe_allow_html=True)

        gen = st.button("🚀 Generate Smart Replies", key="gb")

        c1, _ = st.columns([1, 3])
        with c1:
            if st.button("🗑️ Clear", key="cb"):
                for k in defs: st.session_state[k] = defs[k]
                st.rerun()

        st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)
        st.markdown('<div class="slabel">💡 Quick Examples</div>',
                    unsafe_allow_html=True)
        st.markdown('<div style="font-size:.75rem;color:#334155;'
                    'margin-bottom:.7rem">Click to load instantly</div>',
                    unsafe_allow_html=True)
        for ex in EXAMPLES:
            if st.button(ex["label"], key=f"e_{ex['label']}",
                         use_container_width=True):
                st.session_state.body    = ex["body"]
                st.session_state.subject = ex["subject"]
                st.session_state.results = []
                st.session_state.searched = False
                st.rerun()

    # ── RIGHT ─────────────────────────────────────────────────────────
    with col_r:
        st.markdown('<div class="slabel">🤖 AI-Generated Replies</div>',
                    unsafe_allow_html=True)

        if gen:
            q = body.strip()
            if not q:
                st.warning("⚠️ Please enter an email body first.")
            else:
                with st.spinner("🔍 Analysing and generating replies…"):
                    p = st.progress(0)
                    for v in range(0, 82, 28):
                        time.sleep(0.06); p.progress(v)
                    results, src, best = generate(q, subj or "", payload, tf, top_k)
                    p.progress(100); time.sleep(0.05); p.empty()
                st.session_state.results  = results
                st.session_state.searched = True
                st.session_state.src      = src
                st.session_state.best     = best

        if st.session_state.searched:
            results = st.session_state.results
            src     = st.session_state.src
            best    = st.session_state.best

            if not results:
                st.markdown("""
<div class="empty">
  <div style="font-size:2.6rem;margin-bottom:.8rem">🔍</div>
  <div style="font-size:.98rem;font-weight:600;color:#94a3b8;margin-bottom:.4rem">
    No suggestions found</div>
  <div style="font-size:.80rem;color:#475569">Try a different tone filter or add more context.</div>
</div>""", unsafe_allow_html=True)
            else:
                if src == "dataset":
                    st.markdown(
                        f'<div class="notice" style="background:rgba(59,130,246,.07);'
                        f'border:1px solid rgba(59,130,246,.2);color:#7dd3fc">'
                        f'📂 <b>Dataset replies</b> · best match: '
                        f'<b>{int(best*100)}%</b> · {len(results)} suggestion(s)</div>',
                        unsafe_allow_html=True)
                else:
                    int_name = results[0].get("intent","General")
                    st.markdown(
                        f'<div class="notice" style="background:rgba(139,92,246,.07);'
                        f'border:1px solid rgba(139,92,246,.2);color:#c4b5fd">'
                        f'🧠 <b>Intent:</b> {htmllib.escape(int_name)} · '
                        f'Formal / Brief / Casual replies generated below.</div>',
                        unsafe_allow_html=True)
                for i, r in enumerate(results):
                    render_card(r, i)
        else:
            st.markdown("""
<div class="empty">
  <div style="font-size:3rem;opacity:.4;margin-bottom:.9rem">✉️</div>
  <div style="font-size:.98rem;font-weight:600;color:#475569;margin-bottom:.4rem">
    Suggestions appear here</div>
  <div style="font-size:.79rem;color:#334155;line-height:1.65">
    Write any email on the left,<br>then click <b>Generate Smart Replies</b>.
  </div>
</div>""", unsafe_allow_html=True)

    # ── How It Works ───────────────────────────────────────────────────
    st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)
    st.markdown('<div class="slabel" style="margin-bottom:.9rem">⚙️ How It Works</div>',
                unsafe_allow_html=True)
    steps = [
        ("🧹","Preprocess","Text cleaned, lemmatized, stopwords removed"),
        ("🔢","TF-IDF Match","Cosine similarity scored against 939 email pairs"),
        ("🧠","Intent Check","If score <20%, intent detected (meeting, complaint…)"),
        ("💡","Tone Replies","Formal / Brief / Casual reply generated for each intent"),
    ]
    for col, (ic, ti, de) in zip(st.columns(4), steps):
        with col:
            st.markdown(f"""
<div class="how-c">
  <div style="font-size:1.65rem;margin-bottom:.6rem">{ic}</div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:.87rem;
       font-weight:700;color:#f1f5f9;margin-bottom:.4rem">{ti}</div>
  <div style="font-size:.74rem;color:#475569;line-height:1.55">{de}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("""
<div style="text-align:center;margin-top:2rem;padding-bottom:.7rem;
     font-size:.71rem;color:#334155">
  Smart Email Reply Generator · Python · NLTK · scikit-learn · Streamlit ·
  Trained on Hillary Clinton Email Dataset (939 pairs)
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
