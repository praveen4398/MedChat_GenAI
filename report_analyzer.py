"""
report_analyzer.py  —  OCR → Extract → Match → Range-check pipeline.
"""
import re, json, io
from pathlib import Path

_JSON_PATH = Path(__file__).parent / "medical_parameters.json"
with open(_JSON_PATH, encoding="utf-8") as _f:
    PARAM_DB: dict = json.load(_f)

ALIAS_MAP: dict = {}
for _key, _val in PARAM_DB.items():
    for _alias in _val.get("aliases", []):
        ALIAS_MAP[_alias.lower()] = _key


def detect_report_type(text: str) -> str:
    tl = text.lower()
    clinical = ["treatment","ointment","symptoms","diagnosis","clinic","rx","fissure",
                "bleeding","prescription","sitz bath","bd","od","tds"]
    lab      = ["hemoglobin","mg/dl","blood","serum","platelet","mcv","wbc",
                "reference range","cholesterol","test","result","units","biological reference"]
    cs = sum(1 for w in clinical if w in tl)
    ls = sum(1 for w in lab     if w in tl)
    return "prescription" if cs > 0 and cs > ls else "lab_report"


# ── OCR ──────────────────────────────────────────────────────────────────────

def extract_text_from_image(image_bytes):
    try:
        import pytesseract
        from PIL import Image, ImageEnhance, ImageFilter
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        W, H = img.size
        if W < 1200:
            s = max(2, 1200 // W)
            img = img.resize((W*s, H*s), Image.LANCZOS)
        gray = img.convert("L")
        gray = ImageEnhance.Contrast(gray).enhance(2.5)
        gray = ImageEnhance.Sharpness(gray).enhance(2.0)
        gray = gray.filter(ImageFilter.MedianFilter(size=3))
        best = ""
        for psm in [6,4,3,11]:
            try:
                r = pytesseract.image_to_string(gray, config=f"--psm {psm} --oem 3")
                if len(r.strip()) > len(best.strip()): best = r
            except Exception: continue
        return best if best.strip() else "[OCR produced no text]"
    except ImportError: return "[pytesseract not installed]"
    except Exception as e: return f"[OCR error: {e}]"


def extract_text_from_pdf(pdf_bytes):
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        return "\n".join(p.get_text() for p in doc)
    except ImportError: pass
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    except ImportError: return "[pdfplumber not installed]"
    except Exception as e: return f"[PDF error: {e}]"


def extract_text(file_bytes, filename):
    ext = Path(filename).suffix.lower()
    if ext == ".pdf": return extract_text_from_pdf(file_bytes)
    if ext in {".png",".jpg",".jpeg",".tiff",".bmp",".webp"}: return extract_text_from_image(file_bytes)
    try: return file_bytes.decode("utf-8", errors="ignore")
    except: return ""


# ── Number parsing ────────────────────────────────────────────────────────────

def _parse_number(s):
    if not s: return None
    text = s.strip()
    tok_re   = re.compile(r"(\d{1,6}(?:\.\d{1,4})?)")
    range_re = re.compile(r"\d[\d.]*\s*[-–]\s*\d[\d.]*")
    rspans   = [m.span() for m in range_re.finditer(text)]
    serial_m = re.match(r"^(\d{1,3})\.\s+", text)
    serial_end = serial_m.end() if serial_m else 0
    for m in tok_re.finditer(text):
        st, en = m.start(), m.end()
        raw = m.group(1)
        if len(raw.replace(".","")) >= 6: continue
        if any(rs<=st and en<=re_ for rs,re_ in rspans): continue
        if serial_end and st < serial_end: continue
        preceding = text[:st].rstrip()
        if preceding and preceding[-1] in "<>=": continue
        try: return float(raw)
        except: continue
    return None


# ── Plausibility bounds ───────────────────────────────────────────────────────

PLAUSIBILITY = {
    "glucose_fasting":(40,600),"glucose_random":(40,600),"glucose_postprandial":(40,600),
    "hba1c":(3,16),"insulin_fasting":(1,300),
    "hemoglobin_male":(3,22),"hemoglobin_female":(3,22),
    "rbc_male":(1.5,9),"rbc_female":(1.5,9),
    "hematocrit_male":(10,70),"hematocrit_female":(10,65),
    "mcv":(50,130),"mchc":(22,42),"wbc":(0.5,80),"platelet_count":(10,2000),
    "neutrophils_percent":(1,99),"lymphocytes_percent":(1,99),
    "bp_systolic":(50,300),"bp_diastolic":(30,200),
    "cholesterol_total":(60,600),"cholesterol_ldl":(10,500),
    "cholesterol_hdl_male":(10,150),"cholesterol_hdl_female":(10,150),"triglycerides":(30,3000),
    "alt":(2,5000),"ast":(2,5000),"alkaline_phosphatase":(10,2000),
    "total_bilirubin":(0.1,50),"albumin":(1,8),"total_protein":(2,15),
    "creatinine_male":(0.2,20),"creatinine_female":(0.2,15),
    "blood_urea_nitrogen":(2,200),"egfr":(3,200),
    "uric_acid_male":(1,20),"uric_acid_female":(1,18),
    "tsh":(0.01,50),"free_t4":(0.1,8),
    "sodium":(110,180),"potassium":(1.5,9),"chloride":(70,130),
    "bicarbonate":(8,55),"calcium_serum":(4,18),"magnesium":(0.5,8),"phosphorus":(0.5,12),
    "iron_serum":(15,300),"ferritin_male":(2,5000),"ferritin_female":(2,3000),
    "vitamin_d":(1,200),"vitamin_b12":(50,5000),"folate_serum":(0.5,60),
    "c_reactive_protein":(0,500),"esr_male":(0,150),"esr_female":(0,150),
    "prothrombin_time":(5,120),"inr":(0.5,15),"aptt":(10,200),
}

_BP_RE  = re.compile(r"(\d{2,3})\s*/\s*(\d{2,3})")
_NUM_RE = re.compile(r"(?<!\d)(\d{1,6}(?:\.\d{1,4})?)(?!\d)")

def _first_number_in(text):
    for m in _NUM_RE.finditer(text):
        raw = m.group(1)
        if len(raw.replace(".","")) >= 6: continue
        try: return float(raw)
        except: continue
    return None

def _alias_pattern(alias):
    esc = re.escape(alias)
    if len(alias) <= 3:
        return re.compile(r"(?<![a-z])" + esc + r"(?![a-z])", re.IGNORECASE)
    return re.compile(esc, re.IGNORECASE)


# ── PDF table extraction ──────────────────────────────────────────────────────

def _parse_merged_rows(rows, matched_keys, sorted_aliases):
    items = []
    for row in rows:
        text = " ".join(str(c or "").strip() for c in row) if isinstance(row,list) else str(row).strip()
        tl = text.lower()
        ma = mk = None; ae = 0
        for alias in sorted_aliases:
            idx = tl.find(alias)
            if idx != -1: ma,mk,ae = alias,ALIAS_MAP[alias],idx+len(alias); break
        if not ma or mk in matched_keys: continue
        v = _parse_number(text[ae:])
        if v is None: continue
        lo,hi = PLAUSIBILITY.get(mk,(0,9_999_999))
        if not (lo<=v<=hi): continue
        matched_keys.add(mk)
        items.append({"raw_name":ma,"value":v,"unit":"","ocr_source":"merged-cell"})
    return items

def _parse_text_lines(text, matched_keys, sorted_aliases):
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line: continue
        ll = line.lower(); ma=mk=None; ae=0
        for alias in sorted_aliases:
            idx = ll.find(alias)
            if idx != -1: ma,mk,ae = alias,ALIAS_MAP[alias],idx+len(alias); break
        if not ma or mk in matched_keys: continue
        v = _parse_number(line[ae:])
        if v is None: continue
        lo,hi = PLAUSIBILITY.get(mk,(0,9_999_999))
        if not (lo<=v<=hi): continue
        matched_keys.add(mk)
        items.append({"raw_name":ma,"value":v,"unit":"","ocr_source":"text-line"})
    return items

def _rows_from_words(page):
    words = page.extract_words(x_tolerance=5,y_tolerance=5)
    if not words: return []
    bucket={}
    for w in words:
        y = round(w["top"]/6)*6
        bucket.setdefault(y,[]).append(w)
    rows=[]
    for y in sorted(bucket):
        rw = sorted(bucket[y],key=lambda w:w["x0"])
        cols=[]; cur=[rw[0]["text"]]; px=rw[0]["x1"]
        for w in rw[1:]:
            if w["x0"]-px>20: cols.append(" ".join(cur)); cur=[w["text"]]
            else: cur.append(w["text"])
            px=w["x1"]
        cols.append(" ".join(cur))
        if len(cols)>=2: rows.append(cols)
    return rows

def extract_from_pdf_tables(pdf_bytes):
    try: import pdfplumber
    except ImportError: return []
    items=[]; matched_keys=set()
    sorted_aliases = sorted(ALIAS_MAP.keys(),key=len,reverse=True)
    strategy="none"
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                merged=[]
                for table in (page.extract_tables() or []):
                    merged.extend(table)
                if merged:
                    new = _parse_merged_rows(merged,matched_keys,sorted_aliases)
                    if new: items.extend(new); strategy="merged-cell"
                pt = page.extract_text() or ""
                if pt:
                    new = _parse_text_lines(pt,matched_keys,sorted_aliases)
                    if new: items.extend(new); strategy = strategy or "text-line"
                if not merged and not pt.strip():
                    cr = _rows_from_words(page)
                    new = _parse_merged_rows([[" ".join(r)] for r in cr],matched_keys,sorted_aliases)
                    if new: items.extend(new); strategy = strategy or "coord-word"
    except: pass
    if items: items[0]["_strategy"]=strategy
    return items


def extract_values(text):
    findings=[]; matched_keys=set(); lines=text.splitlines()
    for alias in sorted(ALIAS_MAP.keys(),key=len,reverse=True):
        key=ALIAS_MAP[alias]
        if key in matched_keys: continue
        pat=_alias_pattern(alias)
        lo,hi=PLAUSIBILITY.get(key,(0,9_999_999))
        value=None
        for i,line in enumerate(lines):
            m=pat.search(line)
            if not m: continue
            value=_first_number_in(line[m.end():])
            if value is None and i+1<len(lines): value=_first_number_in(lines[i+1])
            if value is None: continue
            if not (lo<=value<=hi): value=None; continue
            break
        if value is not None:
            matched_keys.add(key)
            findings.append({"raw_name":alias,"value":value,"unit":"","ocr_source":"text-line"})
    for line in lines:
        if any(kw in line.lower() for kw in ["blood pressure"," bp ","b.p."]):
            bm=_BP_RE.search(line)
            if bm:
                sv,dv=int(bm.group(1)),int(bm.group(2))
                if "bp_systolic" not in matched_keys and 50<=sv<=300:
                    matched_keys.add("bp_systolic")
                    findings.append({"raw_name":"systolic bp","value":sv,"unit":"mmHg"})
                if "bp_diastolic" not in matched_keys and 30<=dv<=200:
                    matched_keys.add("bp_diastolic")
                    findings.append({"raw_name":"diastolic bp","value":dv,"unit":"mmHg"})
    return findings


# ── Match + Range check ───────────────────────────────────────────────────────

def match_parameter(raw_name):
    rl = raw_name.lower().strip()
    if rl in ALIAS_MAP:
        key = ALIAS_MAP[rl]
        return key, PARAM_DB[key]
    return None, None

def _status_color(s):
    sl=s.lower()
    if "critical" in sl: return "red"
    if "high" in sl or "elevated" in sl: return "orange"
    if "low" in sl or "deficient" in sl: return "orange"
    if "normal" in sl or "optimal" in sl or "sufficient" in sl: return "green"
    return "grey"

def _status_category(s):
    sl=s.lower()
    if "critically" in sl and ("low" in sl or "deficient" in sl or "failure" in sl): return "Critical"
    if "critically" in sl and ("high" in sl or "elevated" in sl): return "Critical"
    if "critical" in sl: return "Critical"
    if "high" in sl or "elevated" in sl or "diabetes" in sl: return "High"
    if "low" in sl or "deficient" in sl: return "Low"
    if "normal" in sl or "optimal" in sl or "sufficient" in sl or "desirable" in sl: return "Normal"
    return "Elevated"

def check_range(value, param):
    ranges = param.get("ranges") or param.get("systolic",{}).get("ranges",[])
    for r in ranges:
        if r["min"]<=value<=r["max"]:
            ss = r.get("status","Unknown")
            return {"status":_status_category(ss),"label":r.get("label",ss),
                    "critical":r.get("critical",False),"color":r.get("color",_status_color(ss))}
    return {"status":"Unknown","label":"Out of range","critical":False,"color":"grey"}

_STRATEGY_SCORE={"merged-cell":3,"text-line":2,"coord-word":1,"unknown":1}

def _ocr_confidence(key, value, ocr_source):
    ss=_STRATEGY_SCORE.get(ocr_source,1)
    lo,hi=PLAUSIBILITY.get(key,(0,9_999_999))
    span=hi-lo
    mp = min(value-lo,hi-value)/span if span>0 else 1.0
    if ss>=3 and mp>=0.05: return "high","Structured table cell"
    if ss>=2 and mp>=0.05: return "medium","Text line — verify if unusual"
    if ss>=2 and mp<0.05:  return "low","Near physiological boundary — verify"
    return "low","Coordinate estimate — verify"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def analyze_report(file_bytes, filename):
    ext = Path(filename).suffix.lower()
    if ext==".pdf": raw_text=extract_text_from_pdf(file_bytes)
    else:           raw_text=extract_text(file_bytes,filename)

    report_type=detect_report_type(raw_text)
    if report_type=="prescription":
        return {"report_type":"prescription","raw_text":raw_text,"findings":[],
                "source":"text","strategy":"prescription-parsing","summary_text":"",
                "has_ocr_warnings":False,"low_conf_count":0}

    if ext==".pdf":
        ti=extract_from_pdf_tables(file_bytes)
        if ti: extracted,source=ti,"table"
        else:  extracted,source=extract_values(raw_text),"text-fallback"
    else:
        extracted,source=extract_values(raw_text),"text"

    findings=[]; matched_keys=set()
    for item in extracted:
        key,param=match_parameter(item["raw_name"])
        if not param or key in matched_keys: continue
        matched_keys.add(key)
        result=check_range(item["value"],param)
        ocr_src=item.get("ocr_source","unknown")
        conf,cnote=_ocr_confidence(key,item["value"],ocr_src)
        if conf=="low":
            result.update({"status":"Uncertain","label":"⚠️ Verify from report","critical":False,"color":"grey"})
        elif conf=="medium" and result.get("critical"):
            result.update({"status":"Possible Critical","label":"⚠️ Possible Critical (Verify)","critical":False,"color":"orange"})
        findings.append({
            "param_key":key,
            "display_name":param.get("display_name") or param.get("name",key),
            "raw_name":item["raw_name"],"value":item["value"],
            "unit":param.get("unit",item["unit"]),
            "status":result["status"],"label":result["label"],
            "critical":result["critical"],"color":result["color"],
            "confidence":conf,"confidence_note":cnote,
        })

    low_conf_count=sum(1 for f in findings if f.get("confidence")=="low")
    has_ocr_warnings=low_conf_count>0 or source in ("text-fallback","text")
    pri={"Critical":0,"Possible Critical":1,"High":2,"Low":3,"Elevated":4,"Normal":5,"Uncertain":6,"Unknown":7}
    findings.sort(key=lambda x:pri.get(x["status"],7))

    summary=["Patient Report Analysis:"]
    for f in findings:
        flag="CRITICAL" if f["critical"] or f["status"]=="Critical" else "HIGH" if f["status"]=="High" else "LOW" if f["status"]=="Low" else "Normal"
        summary.append(f"  - {f['display_name']}: {f['value']} {f['unit']} -> {f['label']} [{flag}]")

    return {"report_type":"lab_report","raw_text":raw_text,"findings":findings,
            "summary_text":"\n".join(summary),"source":source,
            "strategy":extracted[0].get("_strategy","") if extracted else "",
            "has_ocr_warnings":has_ocr_warnings,"low_conf_count":low_conf_count}


# ── LLM prompt builders (optimised for speed) ─────────────────────────────────

def build_llm_prompt(summary_text):
    # Only feed abnormal lines → tiny context → fast generation
    lines=[l for l in summary_text.splitlines() if any(t in l for t in ["HIGH","LOW","CRITICAL"])]
    compact="\n".join(lines[:6]) if lines else summary_text[:300]
    return (
        "List abnormal lab values as 3 bullets (max 50 words total).\n"
        "Format: • [Test]: [finding] — [one-line advice]\n\n"
        f"{compact}\n\nBullets:"
    )

def build_prescription_prompt(cd):
    return (
        f"Condition:{cd['diagnosis']} Symptoms:{cd['symptoms']} Treatment:{cd['treatment']}\n"
        "3 bullets (max 40 words): what it is, why it happens, patient advice.\n•"
    )

def build_followup_prompt(cd, query):
    return (
        f"Patient:{cd['diagnosis']}|{cd['symptoms']}|{cd['treatment']}\n"
        f"Question:{query}\n"
        "Answer in 3 concise bullets (max 60 words):\n•"
    )


# ── Clinical helpers ───────────────────────────────────────────────────────────

def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-z0-9\s]',' ',text)
    text=re.sub(r'\s+',' ',text)
    return text.strip()

def extract_clinical_sections(text):
    text=clean_text(text)
    diag,symp,treat,conf="Unknown","Unknown","Unknown",0.0
    if "fissure" in text: diag="Anal fissure"; conf+=0.4
    if "bleeding" in text or "pr" in text: symp="Bleeding per rectum"; conf+=0.3
    tl=[]
    if "sitz"     in text: tl.append("Sitz bath")
    if "tranexa"  in text: tl.append("Tranexa (bleeding control)")
    if "anovate"  in text: tl.append("Anovate ointment")
    if "softovac" in text: tl.append("Softovac powder")
    if tl: treat=", ".join(tl); conf+=0.3
    return {"diagnosis":diag,"symptoms":symp,"treatment":treat,"confidence":min(1.0,conf)}