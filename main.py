import uuid
import csv
from io import StringIO
import datetime

import math
import json

import re
import os
import pandas as pd
from io import BytesIO
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backboard import BackboardClient

# -------------------------
# APP SETUP
# -------------------------
app = FastAPI(title="XYVOZE Document Intelligence Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# IN-MEMORY STORAGE (PROTOTYPE)
# -------------------------
def get_document_text(doc):
    if "raw_text" in doc:
        return doc["raw_text"]
    if "rows" in doc:
        return json.dumps(doc["rows"])
    return ""

DOCUMENT_STORE = {}
FEEDBACK_FILE = "data/feedback.json"

os.makedirs("data", exist_ok=True)

# -------------------------
# STARTUP: INIT BACKBOARD
# -------------------------
@app.on_event("startup")
async def startup():
    api_key = os.getenv("BACKBOARD_API_KEY")
    if not api_key:
        raise RuntimeError("BACKBOARD_API_KEY not set")

    app.state.bb_client = BackboardClient(api_key=api_key)

    # ✅ NO knowledge_namespace here
    app.state.assistant = await app.state.bb_client.create_assistant(
        name="Financial RAG Assistant",
        system_prompt=(
            "You are a financial risk analysis AI. "
            "Use retrieved financial rules to assess risk accurately."
        )
    )


# -------------------------
# 1. UPLOAD
# -------------------------
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    content = await file.read()
    doc_id = str(uuid.uuid4())
    filename = file.filename.lower()

    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        # Load the whole sheet to find where the table starts
        df_raw = pd.read_excel(BytesIO(content), header=None)

        # --- DYNAMIC HEADER DETECTION ---
        header_row_index = 0
        for i, row in df_raw.iterrows():
            # Convert row values to a single string to search for keywords
            row_str = " ".join(str(v).lower() for v in row.values if v is not None)
            if "date" in row_str and ("balance" in row_str or "amount" in row_str or "credit" in row_str):
                header_row_index = i
                break

        # Re-read the file starting from the detected header
        df = pd.read_excel(BytesIO(content), skiprows=header_row_index)

        # Clean column names (strip spaces, handle NaNs)
        df.columns = [str(c).strip() if pd.notna(c) else f"col_{i}" for i, c in enumerate(df.columns)]

        # Drop rows that are completely empty
        df = df.dropna(how='all')

        # Convert NaNs to None so the JSON/Dict conversion is clean
        rows = df.replace({pd.NA: None, float('nan'): None}).to_dict(orient="records")

        DOCUMENT_STORE[doc_id] = {
            "rows": rows,
            "source_type": "EXCEL",
            "document_type": "BANK_STATEMENT"  # Force this if we found headers
        }

        return {"doc_id": doc_id, "message": f"Excel parsed. Found {len(rows)} potential rows."}

# -------------------------
# 2. QUALITY SCORING
# -------------------------
import re


@app.post("/quality/{doc_id}")
def quality_score(doc_id: str):
    if doc_id not in DOCUMENT_STORE:
        return {"error": "INVALID_DOCUMENT_ID"}

    doc = DOCUMENT_STORE[doc_id]

    # Check if we have rows (Excel) or raw text (PDF/CSV)
    rows = doc.get("rows", [])
    text = get_document_text(doc).strip()

    # 1. IMMEDIATE "NO CONTENT" DETECTION
    if not text and not rows:
        DOCUMENT_STORE[doc_id]["quality_score"] = 0.0
        return {
            "quality_score": 0.0,
            "status": "UNPROCESSABLE",
            "issues": ["NO_CONTENT_FOUND"],
            "remediation": "The file appears empty or is an image-based PDF without OCR. Please upload a flattened PDF or a text-searchable version."
        }

    # 2. FEATURE EXTRACTION
    total_chars = len(text)
    # Count digits to ensure it's a financial document, not just a random text file
    digits = len(re.findall(r'\d', text))
    digit_density = digits / total_chars if total_chars > 0 else 0

    # Count typical financial symbols (Currency, Decimals, Slashes)
    financial_markers = len(re.findall(r'[.$%/-]', text))
    marker_density = financial_markers / total_chars if total_chars > 0 else 0

    # 3. SCORING LOGIC
    # Density Score: Financial docs are usually > 15% numbers
    density_score = min(digit_density / 0.20, 1.0)

    # Structure Score: Based on row count or line breaks
    line_count = text.count('\n') if text else len(rows)
    structure_score = min(line_count / 5, 1.0)  # Need at least 5 lines for a valid statement

    # Noise Score: Detects gibberish like ""
    noise_chars = len(re.findall(r'[^\w\s\d.,/-]', text))
    noise_penalty = max(0, 1 - (noise_chars / (total_chars * 0.1))) if total_chars > 0 else 1

    # Final Weighted Quality
    # If it's Excel (rows exist), we trust structure more. If PDF, we trust density.
    if rows:
        quality = round((0.7 * structure_score) + (0.3 * density_score), 2)
    else:
        quality = round((0.4 * density_score) + (0.4 * structure_score) + (0.2 * noise_penalty), 2)

    # 4. ISSUE MAPPING
    issues = []
    if digit_density < 0.1:
        issues.append("LOW_NUMERIC_DENSITY")
    if line_count < 3:
        issues.append("INSUFFICIENT_TRANSACTION_HISTORY")
    if noise_penalty < 0.5:
        issues.append("OCR_INTERPRETATION_ERROR")

    DOCUMENT_STORE[doc_id]["quality_score"] = quality

    return {
        "quality_score": quality,
        "status": "PASS" if quality > 0.5 else "FAIL",
        "issues": issues,
        "telemetry": {
            "digit_density": f"{round(digit_density * 100)}%",
            "line_count": line_count,
            "is_searchable": True if text else False
        }
    }

# -------------------------
# 3. CLASSIFICATION
# -------------------------
@app.post("/classify/{doc_id}")
def classify_document(doc_id: str):
    if doc_id not in DOCUMENT_STORE:
        return {"error": "INVALID_DOCUMENT_ID"}

    text = get_document_text(DOCUMENT_STORE[doc_id]).lower()

    bank_keywords = ["balance", "debit", "credit", "transaction", "amount"]
    keyword_hits = sum(1 for k in bank_keywords if k in text)

    if keyword_hits >= 2:
        doc_type = "BANK_STATEMENT"
    else:
        doc_type = "UNKNOWN"

    DOCUMENT_STORE[doc_id]["document_type"] = doc_type

    if DOCUMENT_STORE[doc_id].get("quality_score", 1) < 0.4:
        return {"error": "LOW_QUALITY_DOCUMENT"}

    return {
        "document_type": doc_type,
        "confidence": round(min(0.6 + 0.1 * keyword_hits, 0.95), 2)
    }



def parse_upi_semantic(description):
    """
    Decomposes UPI strings into structured financial entities.
    Example: UPI/P2M/700421760915/DEEPAK SHARMA /UPI/YES BANK
    """
    desc = str(description).upper()
    if "UPI/" not in desc:
        return {
            "method": "OTHER",
            "is_merchant": False,
            "payee": description
        }

    parts = [p.strip() for p in desc.split('/')]

    return {
        "method": "UPI",
        "is_merchant": True if (len(parts) > 1 and parts[1] == "P2M") else False,
        "utr": parts[2] if len(parts) > 2 else None,
        "payee": parts[3] if len(parts) > 3 else "UNKNOWN",
        "target_bank": parts[5] if len(parts) > 5 else "UNKNOWN"
    }


def parse_bank_rows(rows, bank_name="UNKNOWN_BANK", account_number="XXXX"):
    """
    Ingests raw Excel/CSV rows and converts them into a validated
    Semantic Knowledge Object.
    """
    transactions = []
    last_balance = None

    for row in rows:
        try:
            # 1. Row Normalization
            row_clean = {str(k).lower().strip(): v for k, v in row.items()}

            # 2. Key Mapping (Expanded for HDFC/SBI/ICICI formats)
            date_val = (row_clean.get("date") or row_clean.get("tran date") or
                        row_clean.get("transaction date") or row_clean.get("value date") or
                        row_clean.get("val date") or row_clean.get("chq/ref no"))  # Some banks shift headers

            # 3. Numeric Cleaning Helper
            def clean_num(x):
                if x in (None, "", " ", "nan", "NaN"): return 0.0
                if isinstance(x, (int, float)): return float(x)
                # Regex removes everything except digits and decimal point
                cleaned = re.sub(r'[^\d.]', '', str(x))
                return float(cleaned) if cleaned else 0.0

            debit = clean_num(row_clean.get("debit") or row_clean.get("withdrawal") or 0)
            credit = clean_num(row_clean.get("credit") or row_clean.get("deposit") or 0)
            raw_balance = row_clean.get("balance") or row_clean.get("closing balance") or row_clean.get(
                "running balance")

            # --- THE "FOOTER" FILTER ---
            # If date_val is missing or just a small number (like '1' from a footer), skip it.
            # But capture the balance if it's an 'Opening Balance' row.
            if date_val is None or str(date_val).lower() == "nan" or len(str(date_val)) < 5:
                if raw_balance and last_balance is None:
                    last_balance = clean_num(raw_balance)
                continue

            # 4. Standardize Date
            if isinstance(date_val, (datetime.date, datetime.datetime)):
                date_str = date_val.strftime("%Y-%m-%d")
            else:
                date_str = str(date_val)

            # 5. Sequential Balance Reconstruction
            # This logic ensures that if the OCR/Excel skips a balance, we compute it.
            if raw_balance not in (None, "", " ", "nan", "NaN"):
                balance = clean_num(raw_balance)
            elif last_balance is not None:
                balance = last_balance + credit - debit
            else:
                continue  # Cannot validate without a starting anchor

            last_balance = balance

            # 6. Semantic UPI Enrichment
            desc_raw = row_clean.get("description") or row_clean.get("particulars") or ""
            # Link to your parse_upi_semantic helper
            upi_info = parse_upi_semantic(desc_raw)

            # --- CLEANED OBJECT OUTPUT ---
            # Strictly financial data + high-value semantic metadata
            transactions.append({
                "date": date_str,
                "debit": debit,
                "credit": credit,
                "balance": round(balance, 2),
                "metadata": upi_info
            })

        except Exception:
            continue

    return transactions

# -------------------------
# 4. EXTRACTION (MOCK)
# -------------------------
@app.post("/extract/{doc_id}")
def extract_document(doc_id: str):
    if doc_id not in DOCUMENT_STORE:
        return {"error": "INVALID_DOCUMENT_ID"}

    doc = DOCUMENT_STORE[doc_id]
    if doc.get("document_type") != "BANK_STATEMENT":
        return {"error": "UNSUPPORTED_DOCUMENT_TYPE"}

    # Retrieve metadata if available, else use defaults
    bank_name = doc.get("bank_name", "UNKNOWN_BANK")
    account_no = doc.get("account_number", "XXXX1234")

    source_type = doc["source_type"]
    transactions = []

    if source_type == "CSV":
        reader = csv.DictReader(StringIO(doc["raw_text"]))
        transactions = parse_bank_rows(list(reader), bank_name, account_no)
    elif source_type == "EXCEL":
        transactions = parse_bank_rows(doc["rows"], bank_name, account_no)
    else:
        return {"error": "UNSUPPORTED_SOURCE"}

    if not transactions:
        return {"error": "INSUFFICIENT_TRANSACTIONS"}

    knowledge_object = {
        "summary": {
            "bank_name": bank_name,
            "account_number": account_no,
            "total_transactions": len(transactions)
        },
        "transactions": transactions
    }

    DOCUMENT_STORE[doc_id]["knowledge_object"] = knowledge_object
    return {"knowledge_object": knowledge_object}


# -------------------------
# 5. VALIDATION
# -------------------------

# --- HELPER UTILITY ---
def calculate_integrity_score(total: int, error_count: int) -> float:
    if total == 0:
        return 0.0
    # Penalty-based score: errors reduce the score linearly
    return round(max(0.0, 1.0 - (error_count / total)), 2)


# --- 5. VALIDATION ENDPOINT ---
async def rag_financial_reasoning(knowledge_object: dict, context: dict):
    """
    Analyzes mathematical and chronological errors using the Backboard AI.
    It provides a narrative explanation for why the document might have failed.
    """
    # 1. Format the data for the AI
    summary = knowledge_object.get("summary", {})
    math_errors = context.get("mathematical_errors", [])
    plausibility = context.get("plausibility_warnings", [])

    # 2. Construct a high-context prompt
    prompt = f"""
    ### Financial Document Audit Report
    **Bank:** {summary.get('bank_name', 'Unknown')}
    **Account Number:** {summary.get('account_number', 'Unknown')}

    **Validation Findings:**
    - Mathematical Mismatches: {len(math_errors)}
    - Plausibility Warnings (Income Spikes): {len(plausibility)}

    **Error Log Data:**
    {json.dumps(math_errors[:5], indent=2)} # Sending first 5 errors to save tokens

    **Plausibility Data:**
    {json.dumps(plausibility, indent=2)}

    **Task:**
    Review these discrepancies. Explain if these look like:
    1. OCR Parsing Failures (e.g., misreading '8' as '0').
    2. Missing Transactions (e.g., a jump in balance without a recorded entry).
    3. Potential Fraud or Document Manipulation.
    4. Legitimate Bank behavior (e.g., unlisted service charges).

    Provide a concise, professional summary for a risk officer.
    """

    try:
        # Use the Assistant created during startup
        # Note: We use .chat() or .ask() depending on your Backboard version
        response = await app.state.assistant.chat(prompt)

        # If Backboard returns a structured object, return it directly.
        # If it's a string, we return a dictionary for the API response.
        if hasattr(response, 'text'):
            return {"analysis": response.text}
        return {"analysis": str(response)}

    except Exception as e:
        return {
            "error": "AI_REASONING_FAILED",
            "details": str(e),
            "fallback": "Please manually review the balance mismatch log."
        }

@app.post("/validate/{doc_id}")
async def validate_document(doc_id: str):
    """
    Performs multi-pass validation:
    1. Balance Continuity (Math)
    2. Date Sequencing (Chronology)
    3. Income Plausibility (Anomaly Detection)
    4. AI-driven RAG Analysis (Semantic Reasoning)
    """
    # 1. Fetch and Pre-flight checks
    if doc_id not in DOCUMENT_STORE:
        raise HTTPException(status_code=404, detail="INVALID_DOCUMENT_ID")

    doc_data = DOCUMENT_STORE[doc_id]
    knowledge_object = doc_data.get("knowledge_object")

    if not knowledge_object:
        return {"error": "DOCUMENT_NOT_EXTRACTED", "message": "Run /extract first."}

    transactions = knowledge_object.get("transactions", [])

    # Sort transactions by date to ensure continuity checks are valid
    # This prevents errors caused by out-of-order rows in Excel
    try:
        transactions.sort(key=lambda x: x.get("date", ""))
    except Exception as e:
        return {"error": "SORT_ERROR", "message": "Could not sort transactions by date."}

    if len(transactions) < 2:
        return {
            "status": "INCONCLUSIVE",
            "message": "Insufficient data (minimum 2 transactions) for sequential validation."
        }

    errors = []
    income_segments = []

    # 2. Sequential Validation Loop
    for i in range(len(transactions)):
        curr = transactions[i]

        # A. Balance Continuity Check (Starts from the second transaction)
        if i > 0:
            prev = transactions[i - 1]
            # Standard financial formula: Balance_n = Balance_{n-1} + Credit - Debit
            expected_balance = prev["balance"] + curr.get("credit", 0) - curr.get("debit", 0)

            # Use 0.01 tolerance for currency/floating point precision
            if not math.isclose(expected_balance, curr["balance"], abs_tol=0.01):
                errors.append({
                    "index": i,
                    "date": curr["date"],
                    "type": "BALANCE_MISMATCH",
                    "expected": round(expected_balance, 2),
                    "found": round(curr["balance"], 2),
                    "discrepancy": round(curr["balance"] - expected_balance, 2)
                })

        # B. Date Sequencing Check
        if i > 0 and curr["date"] < transactions[i - 1]["date"]:
            errors.append({
                "index": i,
                "type": "CHRONOLOGY_ERROR",
                "message": f"Transaction on {curr['date']} appears out of sequence."
            })

        # C. Income Collection for Plausibility
        if curr.get("credit", 0) > 0:
            income_segments.append(curr["credit"])

    # 3. Income Plausibility Logic
    plausibility_flags = []
    if income_segments:
        avg_income = sum(income_segments) / len(income_segments)
        for amt in income_segments:
            # Flag any single credit that is 5x higher than the average credit
            if amt > (avg_income * 5) and amt > 5000:  # Added threshold to ignore tiny amounts
                plausibility_flags.append({
                    "type": "INCOME_SPIKE",
                    "amount": amt,
                    "threshold_limit": round(avg_income * 5, 2)
                })

    # 4. RAG Reasoning Trigger
    # We leverage the Backboard assistant to interpret the "Why" behind the errors
    try:
        context = {
            "mathematical_errors": errors,
            "plausibility_warnings": plausibility_flags,
            "summary": knowledge_object.get("summary")
        }

        if errors or plausibility_flags:
            rag_raw = await rag_financial_reasoning(knowledge_object, context)
            # Handle potential string response from Backboard
            rag_result = json.loads(rag_raw) if isinstance(rag_raw, str) and rag_raw.startswith('{') else {
                "analysis": rag_raw}
        else:
            rag_result = {"analysis": "All integrity checks passed. No anomalies detected."}
    except Exception as e:
        rag_result = {"error": "REASONING_ENGINE_TIMEOUT", "details": str(e)}

    # 5. Final Response Construction
    status = "FAILED" if errors else "PASSED"
    score = calculate_integrity_score(len(transactions), len(errors))

    # Store results back in memory
    DOCUMENT_STORE[doc_id]["validation_results"] = {
        "status": status,
        "integrity_score": score,
        "ai_analysis": rag_result
    }

    return {
        "doc_id": doc_id,
        "status": status,
        "integrity_score": score,
        "metrics": {
            "total_transactions": len(transactions),
            "error_count": len(errors),
            "warning_count": len(plausibility_flags)
        },
        "errors": errors,
        "plausibility_warnings": plausibility_flags,
        "ai_analysis": rag_result
    }
# -------------------------
# 6. FEEDBACK
# -------------------------
@app.post("/feedback/{doc_id}")
def capture_feedback(doc_id: str, feedback: dict):
    try:
        with open(FEEDBACK_FILE, "r") as f:
            data = json.load(f)
    except:
        data = []

    data.append({"doc_id": doc_id, "feedback": feedback})

    with open(FEEDBACK_FILE, "w") as f:
        json.dump(data, f, indent=2)

    return {"message": "Feedback captured"}
