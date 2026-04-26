import warnings, os, time, re, sqlite3
os.environ["TRANSFORMERS_VERBOSITY"]      = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          StoppingCriteria, StoppingCriteriaList,
                          BitsAndBytesConfig, TextIteratorStreamer)
from peft import PeftModel
from threading import Thread
from datetime import datetime, timedelta

from report_analyzer import (analyze_report, build_llm_prompt,
                              extract_clinical_sections,
                              build_prescription_prompt, build_followup_prompt)
from database import (create_table, insert_data, insert_chat, load_chat,
                      create_session, rename_session, delete_session,
                      list_sessions, clear_session_messages)

create_table()

st.set_page_config(page_title="MedChat", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body,[data-testid="stAppViewContainer"]{background:#0a0f1e!important;color:#e2e8f0!important;font-family:'Inter',sans-serif!important}
[data-testid="stAppViewContainer"]>.main{background:#0a0f1e!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1b2a,#0a1628)!important;border-right:1px solid rgba(99,179,237,.15)!important}
[data-testid="stSidebar"] *{font-family:'Inter',sans-serif!important}

/* header */
.hdr{background:linear-gradient(135deg,#0d2137,#0a1a2e,#081320);border:1px solid rgba(56,189,248,.2);border-radius:20px;padding:28px 36px;margin-bottom:24px;box-shadow:0 8px 40px rgba(0,120,200,.15)}
.hdr-title{font-size:2rem;font-weight:700;background:linear-gradient(90deg,#38bdf8,#818cf8,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.hdr-sub{font-size:.93rem;color:#94a3b8;margin-top:6px}
.badge{display:inline-flex;align-items:center;gap:6px;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.25);color:#38bdf8;font-size:.74rem;font-weight:600;padding:4px 12px;border-radius:100px;margin-top:12px;font-family:'JetBrains Mono',monospace}

/* sidebar session items */
.grp{font-size:.68rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.8px;padding:10px 2px 3px;display:block}
.sess-btn>button{background:transparent!important;border:1px solid transparent!important;color:#cbd5e1!important;text-align:left!important;font-size:.82rem!important;border-radius:10px!important;padding:8px 12px!important;width:100%!important;transition:all .15s!important;font-weight:400!important}
.sess-btn>button:hover{background:rgba(56,189,248,.08)!important;border-color:rgba(56,189,248,.2)!important}
.sess-btn-active>button{background:rgba(56,189,248,.13)!important;border-color:rgba(56,189,248,.35)!important;color:#e2e8f0!important;font-weight:500!important}
.del-btn>button{background:transparent!important;border:1px solid rgba(239,68,68,.25)!important;color:#ef4444!important;font-size:.7rem!important;padding:4px 7px!important;border-radius:7px!important;min-height:0!important;line-height:1!important;font-weight:500!important}
.del-btn>button:hover{background:rgba(239,68,68,.12)!important}

/* messages */
.msg-row{display:flex;align-items:flex-start;gap:14px;animation:fsi .3s ease-out;margin-bottom:16px}
@keyframes fsi{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.msg-row.user{flex-direction:row-reverse}
.av{width:36px;height:36px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0;box-shadow:0 2px 10px rgba(0,0,0,.3)}
.av.u{background:linear-gradient(135deg,#6366f1,#8b5cf6)}
.av.b{background:linear-gradient(135deg,#0ea5e9,#38bdf8)}
.bubble{max-width:75%;padding:13px 17px;border-radius:18px;font-size:.94rem;line-height:1.65;word-break:break-word}
.ub{background:linear-gradient(135deg,#3730a3,#4f46e5);color:#e0e7ff;border-bottom-right-radius:4px;box-shadow:0 4px 18px rgba(79,70,229,.25)}
.bb{background:linear-gradient(135deg,#0c1f33,#0f2744);color:#e2e8f0;border:1px solid rgba(56,189,248,.15);border-bottom-left-radius:4px}
.ts{font-size:.68rem;color:#64748b;margin-top:3px;padding:0 3px}
.msg-row.user .ts{text-align:right}
.disc{background:rgba(251,191,36,.06);border:1px solid rgba(251,191,36,.22);border-radius:12px;padding:12px 16px;font-size:.8rem;color:#fbbf24;margin-bottom:18px;display:flex;align-items:flex-start;gap:10px;line-height:1.5}

/* inputs / buttons */
[data-testid="stChatInput"]{background:#0d1b2a!important;border:1px solid rgba(56,189,248,.25)!important;border-radius:14px!important}
[data-testid="stChatInput"] textarea{background:transparent!important;color:#e2e8f0!important}
.stButton>button{background:linear-gradient(135deg,#0ea5e9,#6366f1)!important;color:white!important;border:none!important;border-radius:10px!important;font-weight:600!important;transition:all .2s!important}
.stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(14,165,233,.35)!important}
.newchat>button{background:linear-gradient(135deg,#0ea5e9,#38bdf8)!important;font-size:.88rem!important}

.sb-card{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:14px;margin-bottom:14px}
.sb-lbl{font-size:.7rem;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:.8px;margin-bottom:10px}
.sr{display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid rgba(255,255,255,.04);font-size:.82rem}
.sr:last-child{border-bottom:none}
.sl{color:#94a3b8}.sv{color:#38bdf8;font-weight:500;font-family:'JetBrains Mono',monospace}

#MainMenu,footer,header{visibility:hidden}
div[data-testid="stDecoration"]{display:none}
</style>""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_MODEL = "microsoft/phi-2"
PEFT_MODEL = "Praveen6090/phi2-medquad"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_QS  = ["What are the symptoms of diabetes?","How is hypertension treated?",
               "What causes asthma attacks?","Difference between Type 1 and Type 2 diabetes?",
               "Early signs of a heart attack?"]

def _group(ts):
    try: dt=datetime.fromisoformat(ts)
    except: return "Older"
    d=(datetime.now()-dt).days
    if d<1: return "Today"
    if d<2: return "Yesterday"
    if d<7: return "Previous 7 days"
    return "Older"

def _auto_title(msg):
    w=msg.strip().split(); t=" ".join(w[:6])
    return (t[:38]+"…") if len(t)>38 else t

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    if DEVICE=="cuda":
        bnb = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_use_double_quant=True,
                                  bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL,quantization_config=bnb,
                                                     device_map="auto",trust_remote_code=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL,dtype=torch.float32,trust_remote_code=True)
    m = PeftModel.from_pretrained(base,PEFT_MODEL)
    m.eval()
    if DEVICE=="cpu": m=m.to(DEVICE)
    return tok,m

class StopOnTokens(StoppingCriteria):
    def __init__(self,ids): self.ids=ids
    def __call__(self,input_ids,scores,**kw):
        for s in self.ids:
            if input_ids[0][-len(s):].tolist()==s: return True
        return False

def clean_answer(ans,prompt,stops):
    ap=re.compile(r'^(Output|Instructions?|Note|Response|Answer)\s*:\s*',re.I)
    for _ in range(3): ans=ap.sub('',ans).strip()
    lines=ans.splitlines()
    if lines:
        fl=lines[0].strip(); sn=prompt.lower()[:50]
        if fl.lower()==prompt.lower() or fl.lower().startswith(sn) or sn in fl.lower():
            lines=lines[1:]
    ip=re.compile(r'^(ask|tell|inform|explain to|advise|instruct|note that|please note)',re.I)
    if lines and ip.match(lines[0].strip()): lines=lines[1:]
    ans="\n".join(lines).strip()
    for ss in stops:
        if ss in ans: ans=ans.split(ss)[0].strip()
    ans=re.sub(r'\n{3,}','\n\n',ans).strip()
    return ans or "I'm sorry, I couldn't generate a response. Please rephrase your question."

def stream_response(user_input,history,tok,mdl,max_tok,temp,top_p):
    ctx=""
    prev=history[-21:-1] if len(history)>1 else []
    if prev:
        lines=[("User" if m["role"]=="user" else "Assistant")+": "+m["content"] for m in prev]
        ctx="\nConversation:\n"+"\n".join(lines)+"\n"
    prompt=(
        "You are a helpful and responsible medical assistant.\n"
        "Rules: Answer only health/medical questions. If non-medical reply 'I can only assist with medical questions.'\n"
        "Give concise structured answers with bullet points. Max 1-2 lines per point. Don't repeat rules.\n"
        "Encourage consulting a healthcare professional when appropriate.\n"
        +ctx+f"\nUser: {user_input}\n\nAssistant:"
    )
    inputs=tok(prompt,return_tensors="pt",truncation=True,max_length=1024)
    inputs={k:v.to(DEVICE) for k,v in inputs.items()}
    stops=["\nUser:","\n\nUser","User:","\nQuestion:","Question:","\nInstruct:","Instruct:","\nYou are"]
    sids=[]
    for s in stops:
        ids=tok.encode(s,add_special_tokens=False)
        if ids: sids.append(ids)
    sc=StoppingCriteriaList([StopOnTokens(sids)])
    streamer=TextIteratorStreamer(tok,skip_prompt=True,skip_special_tokens=True)
    kw=dict(**inputs,streamer=streamer,max_new_tokens=max_tok,temperature=temp,top_p=top_p,
            do_sample=temp>0.01,pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,
            repetition_penalty=1.15,stopping_criteria=sc)
    Thread(target=mdl.generate,kwargs=kw).start()
    partial=""
    for t in streamer:
        partial+=t; yield partial,stops

# ── Session state init ────────────────────────────────────────────────────────
for k,v in [("active_sid",None),("messages",[]),("model_loaded",False),
             ("chip_query",None),("report_chat",[]),("report_query",None)]:
    if k not in st.session_state: st.session_state[k]=v

def switch_session(sid):
    st.session_state.active_sid=sid
    st.session_state.messages=load_chat(sid)

def new_chat():
    sid=create_session("New Chat")
    st.session_state.active_sid=sid
    st.session_state.messages=[]

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style='text-align:center;padding:8px 0 14px'>
        <div style='font-size:2.5rem'>🩺</div>
        <div style='font-size:1.05rem;font-weight:700;color:#38bdf8;margin-top:6px'>MedChat</div>
        <div style='font-size:.72rem;color:#64748b'>phi-2 · MedQuAD Fine-tune</div>
    </div>""", unsafe_allow_html=True)

    # ── New Chat ──────────────────────────────────────────────────────────────
    st.markdown('<div class="newchat">', unsafe_allow_html=True)
    if st.button("✏️  New Chat", use_container_width=True, key="new_chat_btn"):
        new_chat(); st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── Session list ──────────────────────────────────────────────────────────
    sessions = list_sessions()
    if sessions:
        groups={}
        for s in sessions:
            g=_group(s["created_at"]); groups.setdefault(g,[]).append(s)
        for grp in ["Today","Yesterday","Previous 7 days","Older"]:
            if grp not in groups: continue
            st.markdown(f"<span class='grp'>{grp}</span>", unsafe_allow_html=True)
            for s in groups[grp]:
                is_active = s["id"]==st.session_state.active_sid
                ac = "sess-btn-active" if is_active else "sess-btn"
                c1,c2=st.columns([5,1])
                with c1:
                    st.markdown(f'<div class="{ac}">', unsafe_allow_html=True)
                    if st.button(s["title"], key=f"s_{s['id']}", use_container_width=True):
                        switch_session(s["id"]); st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
                with c2:
                    st.markdown('<div class="del-btn">', unsafe_allow_html=True)
                    if st.button("🗑", key=f"d_{s['id']}", help="Delete"):
                        delete_session(s["id"])
                        if st.session_state.active_sid==s["id"]:
                            st.session_state.active_sid=None; st.session_state.messages=[]
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size:.78rem;color:#475569;padding:6px 2px;text-align:center'>No chats yet — start one!</div>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(f"""<div class="sb-card">
        <div class="sb-lbl">🔬 Model Info</div>
        <div class="sr"><span class="sl">Base model</span><span class="sv">phi-2</span></div>
        <div class="sr"><span class="sl">Adapter</span><span class="sv">LoRA/PEFT</span></div>
        <div class="sr"><span class="sl">Dataset</span><span class="sv">MedQuAD</span></div>
        <div class="sr"><span class="sl">Device</span><span class="sv">{DEVICE.upper()}</span></div>
    </div>""", unsafe_allow_html=True)

    if st.button("📋 Copy Last Answer", use_container_width=True):
        bots=[m for m in st.session_state.messages if m["role"]=="assistant"]
        if bots: st.code(bots[-1]["content"],language=None)
        else: st.info("No answer yet.")

# ── Load model ────────────────────────────────────────────────────────────────
if not st.session_state.model_loaded:
    with st.spinner("🔄 Loading phi-2 + MedQuAD adapter… (first run takes ~1 min)"):
        try:
            tok,mdl=load_model()
            st.session_state.tokenizer=tok; st.session_state.model=mdl
            st.session_state.model_loaded=True
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}"); st.stop()
else:
    tok=st.session_state.tokenizer; mdl=st.session_state.model

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""<div class="hdr">
    <div class="hdr-title">🩺 MedChat — Medical AI Assistant</div>
    <div class="hdr-sub">Ask any medical question or upload a blood report for AI analysis.
    Powered by <strong>Microsoft phi-2</strong> fine-tuned on <strong>MedQuAD</strong>.</div>
    <div class="badge">⚡ Praveen6090/phi2-medquad</div>
</div>""", unsafe_allow_html=True)

st.markdown("""<div class="disc">
    <span style="font-size:1.1rem;flex-shrink:0">⚠️</span>
    <span><strong>Medical Disclaimer:</strong> For educational purposes only.
    Not a substitute for professional medical advice. Always consult a qualified healthcare provider.</span>
</div>""", unsafe_allow_html=True)

tab_chat, tab_report = st.tabs(["💬 Chat", "📄 Report Analysis"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    if not st.session_state.messages:
        st.markdown("<div style='font-size:.84rem;color:#64748b;margin-bottom:8px;font-weight:500'>💡 Try asking:</div>", unsafe_allow_html=True)
        cols=st.columns(len(SAMPLE_QS))
        for i,q in enumerate(SAMPLE_QS):
            with cols[i]:
                if st.button(q,key=f"chip_{i}",use_container_width=True):
                    st.session_state.chip_query=q; st.rerun()

    # Render history
    for msg in st.session_state.messages:
        if msg["role"]=="user":
            st.markdown(f"""<div class="msg-row user">
                <div><div class="bubble ub">{msg["content"]}</div>
                <div class="ts">{msg.get("time","")}</div></div>
                <div class="av u">👤</div></div>""", unsafe_allow_html=True)
        else:
            ch=msg["content"].replace("\n","<br>")
            st.markdown(f"""<div class="msg-row">
                <div class="av b">🩺</div>
                <div><div class="bubble bb">{ch}</div>
                <div class="ts">{msg.get("time","")}</div></div></div>""", unsafe_allow_html=True)

    user_input=st.session_state.chip_query
    if user_input: st.session_state.chip_query=None

    prompt_in=st.chat_input("Ask a medical question…")
    if prompt_in: user_input=prompt_in

    if user_input:
        ts=time.strftime("%H:%M")
        # Auto-create session if needed
        if st.session_state.active_sid is None:
            sid=create_session(_auto_title(user_input))
            st.session_state.active_sid=sid
        sid=st.session_state.active_sid
        # Auto-title on first message
        if not load_chat(sid): rename_session(sid,_auto_title(user_input))

        insert_chat(sid,"User",user_input)
        st.session_state.messages.append({"role":"user","content":user_input,"time":ts})

        sp=st.empty()
        try:
            full=""; ui=user_input.lower()
            dmax=100 if "what are" in ui else 130 if "cause" in ui else 150 if "explain" in ui else 120
            for pt,stops in stream_response(user_input,st.session_state.messages,tok,mdl,dmax,0.5,0.9):
                full=pt
                sp.markdown(f"""<div class="msg-row">
                    <div class="av b">🩺</div>
                    <div><div class="bubble bb">{full.replace(chr(10),"<br>")}▌</div></div></div>""",
                    unsafe_allow_html=True)
            answer=clean_answer(full,user_input,stops)
        except Exception as e:
            answer=f"⚠️ Error: {e}"
        sp.empty()
        insert_chat(sid,"AI",answer)
        st.session_state.messages.append({"role":"assistant","content":answer,"time":time.strftime("%H:%M")})
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — REPORT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    st.markdown("""<div style="background:rgba(56,189,248,.05);border:1px solid rgba(56,189,248,.2);
        border-radius:14px;padding:18px 22px;margin-bottom:20px">
        <div style="font-size:1.05rem;font-weight:600;color:#38bdf8;margin-bottom:5px">📄 Upload Medical Report</div>
        <div style="font-size:.85rem;color:#94a3b8;line-height:1.6">
            Upload a blood test PDF or image → extract → range-check → ⚡ fast AI summary
        </div></div>""", unsafe_allow_html=True)

    uf=st.file_uploader("Choose a report file",type=["pdf","png","jpg","jpeg","tiff","bmp"],key="report_uploader")

    if uf:
        fb=uf.read()
        with st.spinner("🔍 Analysing report…"):
            result=analyze_report(fb,uf.name)
        rt=result.get("report_type","lab_report")

        # ── PRESCRIPTION ──────────────────────────────────────────────────────
        if rt=="prescription":
            st.markdown("### 📄 Clinical Prescription Detected")
            raw=result["raw_text"]
            cd=extract_clinical_sections(raw)
            cp=int(cd.get("confidence",0)*100)
            cc="#22c55e" if cp>=80 else "#f59e0b" if cp>=50 else "#ef4444"
            cl="High" if cp>=80 else "Medium" if cp>=50 else "Low"
            st.markdown(f"""<div style="margin-bottom:10px">
                <span style="background:rgba(34,197,94,.15);color:{cc};border:1px solid {cc}40;
                padding:4px 10px;border-radius:20px;font-size:.85rem;font-weight:600">
                🟢 Confidence: {cp}% ({cl})</span></div>
                <ul style="list-style:none;padding:0;line-height:1.9">
                <li>✔ <strong>Diagnosis:</strong> <span style="color:#22c55e">{cd['diagnosis']}</span></li>
                <li>✔ <strong>Symptoms:</strong>  <span style="color:#f59e0b">{cd['symptoms']}</span></li>
                <li>✔ <strong>Treatment:</strong>  <span style="color:#38bdf8">{cd['treatment']}</span></li>
                </ul>""", unsafe_allow_html=True)
            with st.expander(f"📝 Raw text ({len(raw)} chars)"): st.text(raw[:5000])

            sr="Consult a doctor if symptoms persist."
            if "bleeding" in cd["symptoms"].lower(): sr="High-fiber diet. See a doctor if bleeding >3 days or heavy."

            st.markdown("### 🤖 AI Explanation")
            if cd["diagnosis"]=="Anal fissure":
                st.markdown("<div style='font-size:.8rem;color:#22c55e;margin-bottom:6px'>⚡ Instant rule-based (zero latency)</div>",unsafe_allow_html=True)
                expl=(f"Anal fissure is a small tear in the anal lining.\n"
                      f"Caused by constipation or hard stools.\n"
                      f"Symptom: bleeding during bowel movement.\n\n📌 Recommendation:\n- Continue treatment\n- {sr}")
            else:
                eph=st.empty(); fr=""; ss=[]
                try:
                    pr=build_prescription_prompt(cd)
                    for pt,_ss in stream_response(pr,[],tok,mdl,60,0.01,0.9):
                        fr,ss=pt,_ss
                        eph.markdown(f"<div class='bubble bb' style='max-width:100%;padding:14px 18px'>{fr.replace(chr(10),'<br>')}▌</div>",unsafe_allow_html=True)
                    expl=clean_answer(fr,pr,ss)+f"\n\n📌 Recommendation:\n- {sr}"
                except Exception as e: expl=f"⚠️ {e}"
                eph.empty()
                insert_data("prescription",cd.get("diagnosis","N/A"),cd.get("symptoms","N/A"),cd.get("treatment","N/A"),"",expl)

            st.markdown(f"<div style='background:linear-gradient(135deg,#0c1f33,#0f2744);border:1px solid rgba(56,189,248,.2);border-radius:14px;padding:18px 22px;line-height:1.8;font-size:.92rem;color:#e2e8f0'>{expl.replace(chr(10),'<br>')}</div>",unsafe_allow_html=True)
            st.markdown("<div style='font-size:.73rem;color:#64748b;margin-top:5px'>⚕️ For informational purposes only. Always consult a qualified healthcare professional.</div>",unsafe_allow_html=True)

            st.markdown("<br><hr>",unsafe_allow_html=True)
            st.markdown("### 💬 Follow-up Questions")
            for msg in st.session_state.report_chat:
                r=msg["role"]; bc="ub" if r=="user" else "bb"; av="👤" if r=="user" else "🩺"; avc="u" if r=="user" else "b"
                st.markdown(f"""<div class="msg-row {'user' if r=='user' else ''}" style="margin-bottom:10px">
                    <div class="av {avc}">{av}</div>
                    <div><div class="bubble {bc}">{msg['content'].replace(chr(10),'<br>')}</div></div></div>""",unsafe_allow_html=True)

            c1,c2,c3,c4=st.columns(4)
            if c1.button("Is this serious?"):  st.session_state.report_query="Is this condition serious?"
            if c2.button("Foods to avoid?"):   st.session_state.report_query="What foods should I eat or avoid?"
            if c3.button("Recovery time?"):    st.session_state.report_query="How long does recovery take?"
            if c4.button("Clear follow-up"):   st.session_state.report_chat=[]; st.rerun()

            uq=st.chat_input("Ask about this report…",key="rci")
            if st.session_state.get("report_query"): uq=st.session_state.report_query; st.session_state.report_query=None
            if uq: st.session_state.report_chat.append({"role":"user","content":uq}); st.rerun()

            if st.session_state.report_chat and st.session_state.report_chat[-1]["role"]=="user":
                lq=st.session_state.report_chat[-1]["content"]; ql=lq.lower(); fa=None
                if "food" in ql or "diet" in ql or "eat" in ql:
                    fa="🍽️ **Recommended:** High fiber (fruits, veg, whole grains), plenty of water.\n❌ **Avoid:** Spicy food, processed junk."
                elif "serious" in ql or "dangerous" in ql:
                    if cd["diagnosis"]=="Anal fissure": fa="Not dangerous but painful. See a doctor if bleeding is heavy."
                elif "recover" in ql or "how long" in ql:
                    if cd["diagnosis"]=="Anal fissure": fa="Most heal in **2–4 weeks** with sitz baths and high-fiber diet."
                if fa: st.session_state.report_chat.append({"role":"assistant","content":fa}); st.rerun()
                else:
                    pr2=build_followup_prompt(cd,lq); sph2=st.empty(); fr2=""; ss2=[]
                    try:
                        with st.spinner("🧠 Thinking…"):
                            for pt,_ss in stream_response(pr2,[],tok,mdl,80,0.3,0.9):
                                fr2,ss2=pt,_ss
                                sph2.markdown(f"<div class='msg-row'><div class='av b'>🩺</div><div><div class='bubble bb'>{fr2.replace(chr(10),'<br>')}▌</div></div></div>",unsafe_allow_html=True)
                        ans2=clean_answer(fr2,pr2,ss2)
                    except Exception as e: ans2=f"⚠️ {e}"
                    sph2.empty(); st.session_state.report_chat.append({"role":"assistant","content":ans2}); st.rerun()
            st.stop()

        # ── LAB REPORT ────────────────────────────────────────────────────────
        findings=result["findings"]
        if not findings:
            st.warning("⚠️ No recognizable medical parameters detected.")
            with st.expander("📝 Raw text"): st.text(result["raw_text"][:5000])
        else:
            has_ocr=result.get("has_ocr_warnings",False); lcc=result.get("low_conf_count",0)
            if has_ocr:
                st.markdown(f"""<div style="background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.35);border-left:4px solid #f59e0b;border-radius:12px;padding:14px 20px;margin-bottom:16px">
                <div style="font-size:.97rem;font-weight:700;color:#fbbf24;margin-bottom:4px">⚠️ OCR Notice — Verify Values</div>
                <div style="font-size:.83rem;color:#fde68a">{lcc} parameter(s) flagged Low Confidence. Cross-check with your printed report.</div></div>""",unsafe_allow_html=True)

            src=result.get("source","text"); strat=result.get("strategy","")
            SI={"native-table":("✅","green","Native table — highest accuracy"),
                "coord-word":("🟡","orange","Coordinate-based — good accuracy"),
                "text-regex":("🟠","orange","Regex text — moderate accuracy"),
                "text-fallback":("⚠️","red","Text fallback — verify results")}
            ic,co,ms=SI.get(strat or src,("ℹ️","#64748b",src))
            st.markdown(f'<div style="padding:8px 14px;border-radius:8px;background:rgba(255,255,255,.04);border-left:3px solid {co};font-size:.84rem;margin-bottom:12px">{ic} <strong>Extraction:</strong> {ms}</div>',unsafe_allow_html=True)

            st.markdown("### 🔬 Detected Parameters")
            SS={"Normal":("✅","#22c55e","rgba(34,197,94,.1)"),"High":("🔴","#ef4444","rgba(239,68,68,.12)"),
                "Critical":("🚨","#dc2626","rgba(220,38,38,.18)"),"Possible Critical":("⚠️","#f97316","rgba(249,115,22,.1)"),
                "Low":("🟡","#f59e0b","rgba(245,158,11,.12)"),"Elevated":("🟠","#f97316","rgba(249,115,22,.1)"),
                "Unknown":("❔","#94a3b8","rgba(148,163,184,.08)"),"Uncertain":("⚠️","#94a3b8","rgba(148,163,184,.08)")}
            CS={"high":("✅ High","#22c55e","rgba(34,197,94,.1)"),"medium":("🟡 Med","#f59e0b","rgba(245,158,11,.1)"),
                "low":("⚠️ Low","#ef4444","rgba(239,68,68,.12)")}

            ch=st.columns([3,1.5,1.2,2,1.5,1.5])
            for c,h in zip(ch,["Parameter","Value","Unit","Range","Status","Confidence"]):
                c.markdown(f"<div style='font-size:.72rem;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:.6px'>{h}</div>",unsafe_allow_html=True)
            st.markdown("<hr style='margin:4px 0 8px;border-color:rgba(255,255,255,.08)'>",unsafe_allow_html=True)

            for f in findings:
                ic2,co2,bg2=SS.get(f["status"],SS["Unknown"])
                cl2,cc2,cb2=CS.get(f.get("confidence","medium"),CS["medium"])
                cols=st.columns([3,1.5,1.2,2,1.5,1.5])
                cols[0].markdown(f"<span style='color:#e2e8f0;font-size:.9rem'>{f['display_name']}</span>",unsafe_allow_html=True)
                cols[1].markdown(f"<span style='color:#38bdf8;font-weight:600;font-family:monospace'>{f['value']}</span>",unsafe_allow_html=True)
                cols[2].markdown(f"<span style='color:#94a3b8;font-size:.81rem'>{f['unit']}</span>",unsafe_allow_html=True)
                cols[3].markdown(f"<span style='color:#cbd5e1;font-size:.84rem'>{f['label']}</span>",unsafe_allow_html=True)
                cols[4].markdown(f"<span style='background:{bg2};color:{co2};border:1px solid {co2}40;padding:3px 9px;border-radius:100px;font-size:.77rem;font-weight:600'>{ic2} {f['status']}</span>",unsafe_allow_html=True)
                cols[5].markdown(f"<span style='background:{cb2};color:{cc2};border:1px solid {cc2}40;padding:3px 7px;border-radius:100px;font-size:.74rem;font-weight:600'>{cl2}</span>",unsafe_allow_html=True)

            # Summary box
            cc2=[f for f in findings if f["status"]=="Critical"]
            pc=[f for f in findings if f["status"]=="Possible Critical"]
            ab=[f for f in findings if f["status"] in ["High","Low","Elevated"]]
            nn=sum(1 for f in findings if f["status"]=="Normal")
            nu=sum(1 for f in findings if f["status"]=="Uncertain")

            if len(cc2)>=2:   rc,rb,rl,rn="#dc2626","rgba(220,38,38,.15)","🚨 Multiple Critical — Seek Immediate Care",f"{len(cc2)} life-threatening values."
            elif len(cc2)==1: rc,rb,rl,rn="#f97316","rgba(249,115,22,.12)","⚠️ Urgent Attention Recommended",f"Critically abnormal: {cc2[0]['display_name']}. See doctor soon."
            elif pc:          rc,rb,rl,rn="#f97316","rgba(249,115,22,.12)","⚠️ Possible Critical — Verify","Check flagged values against original report."
            elif ab:          rc,rb,rl,rn="#f59e0b","rgba(245,158,11,.12)","⚠️ Needs Attention",f"{len(ab)} abnormal result(s). See doctor within 1–2 weeks."
            elif nu:          rc,rb,rl,rn="#f59e0b","rgba(245,158,11,.12)","⚠️ Verify Values","Low OCR confidence on some values. Verify with printed report."
            else:             rc,rb,rl,rn="#22c55e","rgba(34,197,94,.12)","✅ All Parameters Normal","No abnormal values detected."

            st.markdown(f"""<div style="background:{rb};border:1px solid {rc}40;border-left:4px solid {rc};border-radius:12px;padding:16px 20px;margin:12px 0">
            <div style="font-size:1.03rem;font-weight:700;color:{rc};margin-bottom:4px">{rl}</div>
            <div style="font-size:.86rem;color:#cbd5e1;line-height:1.7">{rn}<br>
            <span style="color:#94a3b8">Detected: </span>
            <strong style="color:#ef4444">{len(cc2)} critical</strong> ·
            <strong style="color:#f97316">{len(pc)} possible critical</strong> ·
            <strong style="color:#f59e0b">{len(ab)} abnormal</strong> ·
            <strong style="color:#22c55e">{nn} normal</strong> ·
            <strong style="color:#94a3b8">{nu} uncertain</strong></div></div>""",unsafe_allow_html=True)

            # ⚡ Fast AI explanation
            st.markdown("### 🤖 AI Medical Explanation")
            st.markdown("<div style='font-size:.8rem;color:#64748b;margin-bottom:6px'>⚡ Fast mode — compact prompt, ≤60 tokens</div>",unsafe_allow_html=True)
            eph2=st.empty()
            try:
                pr3=build_llm_prompt(result["summary_text"]); fr3=""; ss3=[]
                for pt,_ss in stream_response(pr3,[],tok,mdl,60,0.01,0.9):
                    fr3,ss3=pt,_ss
                    eph2.markdown(f"<div class='bubble bb' style='max-width:100%;padding:14px 18px'>{fr3.replace(chr(10),'<br>')}▌</div>",unsafe_allow_html=True)
                expl3=clean_answer(fr3,pr3,ss3)
            except Exception as e: expl3=f"⚠️ {e}"
            eph2.empty()
            insert_data("lab_report","N/A","N/A","N/A","",expl3)
            st.markdown(f"<div style='background:linear-gradient(135deg,#0c1f33,#0f2744);border:1px solid rgba(56,189,248,.2);border-radius:14px;padding:18px 22px;line-height:1.8;font-size:.92rem;color:#e2e8f0'>{expl3.replace(chr(10),'<br>')}</div>",unsafe_allow_html=True)
            st.markdown("<div style='font-size:.73rem;color:#64748b;margin-top:5px'>⚕️ For informational purposes only. Consult a qualified healthcare professional.</div>",unsafe_allow_html=True)
            with st.expander("📝 Raw extracted text"): st.text(result["raw_text"][:3000])
