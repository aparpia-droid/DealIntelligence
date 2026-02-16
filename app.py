# app.py
import streamlit as st
import numpy as np
import re

from groq import Groq


# =========================================================
# Page config
# =========================================================
st.set_page_config(page_title="Deal Intelligence AI", layout="wide")


# =========================================================
# Text hygiene
# =========================================================
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace("\u2212", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+\n", "\n", text)
    return text.strip()


# =========================================================
# Groq Llama 3.3 70B
# =========================================================
@st.cache_resource
def _groq_client():
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


def ask_groq(prompt: str) -> str:
    try:
        client = _groq_client()
    except Exception:
        return "Assistant unavailable. Check GROQ_API_KEY in .streamlit/secrets.toml."
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.15,
            max_tokens=1024,
        )
        text = ""
        if resp and resp.choices and resp.choices[0].message:
            text = resp.choices[0].message.content or ""
        return clean_text(text)
    except Exception as e:
        return f"Assistant error: {clean_text(str(e))}"


# =========================================================
# Deterministic engine (UNCHANGED)
# =========================================================
def infer_failure_probability(base_prob: float, tannery_rating: str) -> float:
    adj = {"A": -0.03, "B": 0.0, "C": 0.05}
    p = float(base_prob) + adj.get(tannery_rating, 0.0)
    return float(np.clip(p, 0.0, 1.0))


def compute_metrics(
    order_value: float,
    commission_rate: float,
    discount_rate: float,
    payment_delay_days: float,
    prob_failure: float,
    cost_of_capital: float,
    loss_threshold: float,
    sims: int = 4000,
):
    if order_value <= 0:
        return {
            "gross_commission": 0.0,
            "capital_cost": 0.0,
            "expected_loss": 0.0,
            "risk_adjusted": 0.0,
            "prob_large_loss": 0.0,
            "worst_case": 0.0,
            "deal_score": 0,
            "outcomes": np.array([0.0]),
        }

    gross_commission = order_value * commission_rate * (1.0 - discount_rate)
    capital_cost = order_value * cost_of_capital * (payment_delay_days / 365.0)
    expected_loss = prob_failure * gross_commission
    risk_adjusted = gross_commission - capital_cost - expected_loss

    rnd = np.random.rand(sims)
    outcomes = np.where(rnd < prob_failure, -gross_commission, risk_adjusted)

    prob_large_loss = float(np.mean(outcomes < -loss_threshold))
    worst_case = float(np.min(outcomes))

    denom = max(order_value * 0.05, 1.0)
    earnings_score = float(np.clip((risk_adjusted / denom) * 50.0, 0.0, 50.0))
    risk_penalty = float(prob_failure * 30.0)
    tail_denom = max(order_value * 0.1, 1.0)
    tail_penalty = float(min((abs(worst_case) / tail_denom) * 20.0, 20.0))

    deal_score = int(max(0, round(earnings_score - risk_penalty - tail_penalty)))

    return {
        "gross_commission": float(gross_commission),
        "capital_cost": float(capital_cost),
        "expected_loss": float(expected_loss),
        "risk_adjusted": float(risk_adjusted),
        "prob_large_loss": float(prob_large_loss),
        "worst_case": float(worst_case),
        "deal_score": deal_score,
        "outcomes": outcomes,
    }


def delta_ra_for(baseline_inputs: dict, lever_key: str, lever_value):
    mutated = dict(baseline_inputs)
    if lever_key == "commission_rate":
        mutated["commission_rate"] = float(lever_value)
    elif lever_key == "discount_rate":
        mutated["discount_rate"] = float(lever_value)
    elif lever_key == "payment_delay_days":
        mutated["payment_delay_days"] = float(lever_value)
    elif lever_key == "prob_failure":
        mutated["prob_failure"] = float(lever_value)
    elif lever_key == "cost_of_capital":
        mutated["cost_of_capital"] = float(lever_value)
    else:
        return 0.0
    b = compute_metrics(**baseline_inputs)
    m = compute_metrics(**mutated)
    return float(m["risk_adjusted"] - b["risk_adjusted"])


def build_levers_and_stress(baseline_inputs: dict):
    b = compute_metrics(**baseline_inputs)
    ov = baseline_inputs["order_value"]
    if ov <= 0:
        return [], {"base": b, "stress": []}

    levers = []

    for delta_days in [15, 30]:
        new_delay = max(0.0, baseline_inputs["payment_delay_days"] - delta_days)
        delta = delta_ra_for(baseline_inputs, "payment_delay_days", new_delay)
        levers.append({
            "lever": f"Reduce Payment Delay (-{int(delta_days)}d)",
            "key": "payment_delay_days",
            "new_value": new_delay,
            "delta_ra": delta,
            "friction": 1.0,
            "feas": 6.0,
            "concession_unit": f"{int(delta_days)} days",
        })

    new_comm = baseline_inputs["commission_rate"] + 0.005
    delta = delta_ra_for(baseline_inputs, "commission_rate", new_comm)
    levers.append({
        "lever": "Increase Commission (+0.50pt)",
        "key": "commission_rate",
        "new_value": new_comm,
        "delta_ra": delta,
        "friction": 1.5,
        "feas": 4.5,
        "concession_unit": "0.50pt",
    })

    new_disc = max(0.0, baseline_inputs["discount_rate"] - 0.01)
    delta = delta_ra_for(baseline_inputs, "discount_rate", new_disc)
    levers.append({
        "lever": "Reduce Discount Given (-1.00pt)",
        "key": "discount_rate",
        "new_value": new_disc,
        "delta_ra": delta,
        "friction": 2.0,
        "feas": 3.5,
        "concession_unit": "1.00pt",
    })

    for r in levers:
        r["leverage_per_friction"] = 0.0 if r["friction"] <= 0 else r["delta_ra"] / r["friction"]
        r["eligible"] = (r["feas"] >= 4.0) and (r["delta_ra"] > 0.0)
        r["feasible_score"] = r["leverage_per_friction"] * 1000.0 * (r["feas"] / 10.0)

    levers = sorted(levers, key=lambda x: x["feasible_score"], reverse=True)

    stress = []
    stress_pf = min(1.0, baseline_inputs["prob_failure"] + 0.10)
    stress_delta = delta_ra_for(baseline_inputs, "prob_failure", stress_pf)
    stress.append({"scenario": "Failure +10pt", "delta_ra": stress_delta})

    stress_delay = baseline_inputs["payment_delay_days"] + 30
    stress_delta2 = delta_ra_for(baseline_inputs, "payment_delay_days", stress_delay)
    stress.append({"scenario": "Delay +30d", "delta_ra": stress_delta2})

    combined_inputs = dict(baseline_inputs)
    combined_inputs["prob_failure"] = min(1.0, baseline_inputs["prob_failure"] + 0.10)
    combined_inputs["payment_delay_days"] = baseline_inputs["payment_delay_days"] + 30
    combined_base = compute_metrics(**baseline_inputs)
    combined_stressed = compute_metrics(**combined_inputs)
    combined_delta = float(combined_stressed["risk_adjusted"] - combined_base["risk_adjusted"])
    stress.append({"scenario": "Failure +10pt AND Delay +30d combined", "delta_ra": combined_delta})

    return levers, {"base": b, "stress": stress}


# =========================================================
# Analysis layer (narration support)
# =========================================================
def compute_analysis_pack(baseline_inputs: dict, metrics: dict, levers: list) -> dict:
    cr = baseline_inputs["commission_rate"]
    dr = baseline_inputs["discount_rate"]
    coc = baseline_inputs["cost_of_capital"]
    pf = baseline_inputs["prob_failure"]
    days = baseline_inputs["payment_delay_days"]
    ov = baseline_inputs["order_value"]

    gc = metrics["gross_commission"]
    cc = metrics["capital_cost"]
    el = metrics["expected_loss"]

    if ov <= 0:
        return {"thresholds": {}, "comparisons": [], "dominant_cost": ""}

    delay_cc_breakeven = None
    if coc > 0:
        delay_cc_breakeven = 365.0 * cr * (1.0 - dr) / coc

    delay_ra_breakeven = None
    if ov > 0 and coc > 0:
        delay_ra_breakeven = 365.0 * gc * (1.0 - pf) / (ov * coc)

    pf_ra_breakeven = None
    if gc > 0:
        pf_be = 1.0 - (cc / gc)
        pf_ra_breakeven = max(min(pf_be, 0.95), 0.0)

    discount_ra_breakeven = None
    if cr > 0 and pf < 1.0:
        denom = cr * (1.0 - pf)
        if denom > 0:
            dr_be = 1.0 - (coc * (days / 365.0) / denom)
            if 0.0 <= dr_be <= 1.0:
                discount_ra_breakeven = dr_be

    commission_ra_breakeven = None
    denom2 = (1.0 - dr) * (1.0 - pf)
    if denom2 > 0:
        commission_ra_breakeven = coc * (days / 365.0) / denom2

    thresholds = {
        "delay_cc_breakeven_days": f"{delay_cc_breakeven:.1f}" if delay_cc_breakeven is not None else None,
        "delay_ra_breakeven_days": f"{delay_ra_breakeven:.1f}" if delay_ra_breakeven is not None else None,
        "pf_ra_breakeven_pct": f"{pf_ra_breakeven * 100:.1f}" if pf_ra_breakeven is not None else None,
        "discount_ra_breakeven_pct": f"{discount_ra_breakeven * 100:.1f}" if discount_ra_breakeven is not None else None,
        "commission_ra_breakeven_pct": f"{commission_ra_breakeven * 100:.2f}" if commission_ra_breakeven is not None else None,
    }

    per_unit = {}

    d15 = next((l for l in levers if "Reduce Payment Delay (-15d)" in l["lever"]), None)
    d30 = next((l for l in levers if "Reduce Payment Delay (-30d)" in l["lever"]), None)
    if d15 and d15.get("delta_ra", 0.0) > 0:
        per_unit["Delay per 15d"] = float(d15["delta_ra"])
    elif d30 and d30.get("delta_ra", 0.0) > 0:
        per_unit["Delay per 15d"] = float(d30["delta_ra"]) / 2.0

    c05 = next((l for l in levers if "Increase Commission (+0.50pt)" in l["lever"]), None)
    if c05 and c05.get("delta_ra", 0.0) > 0:
        per_unit["Commission per 1.00pt"] = float(c05["delta_ra"]) * 2.0

    r1 = next((l for l in levers if "Reduce Discount Given (-1.00pt)" in l["lever"]), None)
    if r1 and r1.get("delta_ra", 0.0) > 0:
        per_unit["Discount reduction per 1.00pt"] = float(r1["delta_ra"])

    normalized_items = [(k, v) for k, v in per_unit.items() if v > 0]
    normalized_items.sort(key=lambda x: x[1], reverse=True)

    comparisons = []
    for i in range(len(normalized_items)):
        for j in range(i + 1, len(normalized_items)):
            a_name, a_val = normalized_items[i]
            b_name, b_val = normalized_items[j]
            if b_val > 0:
                ratio = a_val / b_val
                comparisons.append(
                    f"{a_name} = +{a_val:.2f} USD vs {b_name} = +{b_val:.2f} USD. "
                    f"{a_name} is {ratio:.0f}x more powerful per unit."
                )

    dominant_cost = ""
    if gc <= 0:
        dominant_cost = "Gross commission is zero. The deal has no revenue engine."
    elif (cc + el) >= gc:
        dominant_cost = "Capital drag plus failure risk exceed gross commission. This deal is structurally underwater."
    else:
        if el <= 0 and cc > 0:
            dominant_cost = "Capital drag dominates. This deal is capital inefficient."
        elif cc <= 0 and el > 0:
            dominant_cost = "Failure risk dominates. This deal is risk inefficient."
        elif cc > 0 and el > 0:
            if cc >= 2.0 * el:
                dominant_cost = "Capital drag dominates. This deal is capital inefficient."
            elif el >= 2.0 * cc:
                dominant_cost = "Failure risk dominates. This deal is risk inefficient."
            else:
                dominant_cost = "Capital drag and failure risk are both material. This deal is balanced but sensitive."
        else:
            dominant_cost = "No dominant cost driver is visible in the inputs."

    return {
        "thresholds": thresholds,
        "comparisons": comparisons,
        "dominant_cost": dominant_cost,
        "normalized_units": per_unit,
    }


# =========================================================
# Output policing (NEW)
# =========================================================
def enforce_format(reply: str) -> str:
    reply = clean_text(reply)

    banned = [
        "it is important to note",
        "in conclusion",
        "mutually beneficial",
        "structural efficiency",
        "commercially viable",
        "mutually beneficial agreement",
    ]
    low = reply.lower()
    for b in banned:
        if b in low:
            reply = re.sub(re.escape(b), "", reply, flags=re.IGNORECASE)

    required_headers = ["Answer:", "Evidence:", "Negotiation line:", "Action:", "Follow-up:"]
    if not all(h in reply for h in required_headers):
        return ""  # trigger retry

    # Keep it from turning into long essays
    if len(reply) > 2200:
        reply = reply[:2200].rstrip() + "..."

    return clean_text(reply)


# =========================================================
# Title
# =========================================================
st.title("Deal Intelligence AI")
st.caption("Private Deal Intelligence System")


# =========================================================
# Sidebar inputs
# =========================================================
st.sidebar.header("Deal Parameters")

brand = st.sidebar.selectbox("Brand", ["Hermes", "Prada", "Gucci", "Dior"])
tannery_rating = st.sidebar.selectbox("Tannery Reliability", ["A", "B", "C"])

order_value = st.sidebar.number_input("Order Value (USD)", min_value=0.0, value=0.0, step=1000.0)

commission_rate_pct = st.sidebar.number_input("Commission Rate (%)", min_value=0.0, max_value=50.0, value=5.0, step=0.1)
discount_rate_pct = st.sidebar.number_input("Discount / Rebate (%)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
payment_delay = st.sidebar.number_input("Payment Delay (Days)", min_value=0, max_value=365, value=60, step=5)
prob_failure_pct = st.sidebar.number_input("Probability of Failure (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
cost_of_capital_pct = st.sidebar.number_input("Cost of Capital (%)", min_value=0.0, max_value=50.0, value=12.0, step=0.25)

loss_threshold = st.sidebar.number_input("Large Loss Alert (USD)", min_value=0.0, value=15000.0, step=1000.0)

commission_rate = float(commission_rate_pct) / 100.0
discount_rate = float(discount_rate_pct) / 100.0
prob_failure_base = float(prob_failure_pct) / 100.0
cost_of_capital = float(cost_of_capital_pct) / 100.0

prob_failure = infer_failure_probability(prob_failure_base, tannery_rating)

baseline_inputs = dict(
    order_value=float(order_value),
    commission_rate=float(commission_rate),
    discount_rate=float(discount_rate),
    payment_delay_days=float(payment_delay),
    prob_failure=float(prob_failure),
    cost_of_capital=float(cost_of_capital),
    loss_threshold=float(loss_threshold),
)


# =========================================================
# Compute everything
# =========================================================
metrics = compute_metrics(**baseline_inputs)
levers, stresspack = build_levers_and_stress(baseline_inputs)
analysis = compute_analysis_pack(baseline_inputs, metrics, levers)

gross_commission = metrics["gross_commission"]
expected_loss = metrics["expected_loss"]
capital_cost = metrics["capital_cost"]
risk_adjusted = metrics["risk_adjusted"]
prob_large_loss = metrics["prob_large_loss"]
worst_case = metrics["worst_case"]
deal_score = metrics["deal_score"]


# =========================================================
# Dashboard
# =========================================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Gross Commission", f"${gross_commission:,.0f}")
col2.metric("Expected Loss Exposure", f"${expected_loss:,.0f}")
col3.metric("Capital Cost of Delay", f"${capital_cost:,.0f}")
col4.metric("Risk-Adjusted Earnings", f"${risk_adjusted:,.0f}")

st.divider()

col5, col6, col7 = st.columns(3)
col5.metric("Probability of Large Loss", f"{prob_large_loss * 100:.1f}%")
col6.metric("Worst Case Outcome", f"${worst_case:,.0f}")
col7.metric("Deal Strength Score (0–100)", deal_score)

if order_value <= 0:
    st.warning("Enter an order value to evaluate the deal.")
elif deal_score < 30:
    st.error("Walk Away Risk — structurally weak.")
elif prob_large_loss > 0.4:
    st.warning("Significant tail risk — proceed carefully.")
else:
    st.success("Structurally sound under current assumptions.")


# =========================================================
# Leverage table
# =========================================================
st.divider()
st.subheader("Leverage Ranking")

if not levers:
    st.info("No leverage ranking until an order value is entered.")
else:
    rows = []
    for r in levers:
        rows.append({
            "Lever": r["lever"],
            "Δ Risk-Adj ($)": f'{r["delta_ra"]:.2f}',
            "Per Unit": r["concession_unit"],
            "Friction": r["friction"],
            "Feasibility": r["feas"],
            "Eligible": "Yes" if r["eligible"] else "No",
        })
    st.dataframe(rows, use_container_width=True)


# =========================================================
# Stress tests
# =========================================================
st.subheader("Stress Tests")
if order_value <= 0:
    st.caption("Enter an order value to run stress tests.")
else:
    stress_rows = []
    for s in stresspack.get("stress", []):
        stress_rows.append({
            "Scenario": s["scenario"],
            "Δ Risk-Adj ($)": f'{s["delta_ra"]:.2f}',
        })
    st.dataframe(stress_rows, use_container_width=True)


# =========================================================
# Question classifier
# =========================================================
def classify_requirements(q: str) -> dict:
    ql = (q or "").lower()
    needs_quant = any(k in ql for k in [
        "quant", "how much", "delta", "change", "exact", "calculate",
        "worth", "value", "cost", "impact", "number", "margin", "earn", "profit", "loss",
        "destroying", "hurts more", "hurting more", "which hurts", "vs", "versus",
    ])
    needs_conditions = any(k in ql for k in [
        "under what", "conditions", "when does", "if", "scenario",
        "what if", "suppose", "break", "threshold", "limit", "worst", "stress", "fail",
        "walk away", "walk-away", "minimum", "break even", "breakeven",
    ])
    needs_reco = any(k in ql for k in [
        "recommend", "best move", "next", "priority",
        "should i", "advise", "suggest", "worth it", "go ahead", "walk away",
        "accept", "reject", "take the deal",
        "rank", "ranking", "which lever", "push first",
    ])
    needs_framing = any(k in ql for k in [
        "frame", "wording", "say", "message", "email",
        "tell them", "respond", "reply", "negotiate", "pitch", "argue", "justify", "explain to",
        "how do i say", "what do i say",
    ])
    return {
        "needs_quant": needs_quant,
        "needs_conditions": needs_conditions,
        "needs_recommendation": needs_reco,
        "needs_framing": needs_framing,
    }


# =========================================================
# Negotiation Assistant
# =========================================================
st.divider()
st.header("Negotiation Assistant")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_q = st.chat_input("Ask about this deal...")

if user_q:
    if order_value <= 0:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.write(user_q)
        reply = "Enter an order value in the sidebar before asking questions."
        with st.chat_message("assistant"):
            st.write(reply)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.write(user_q)

        history = st.session_state.chat_history[:-1]
        pairs = []
        i = 0
        while i < len(history) - 1:
            if history[i]["role"] == "user" and history[i + 1]["role"] == "assistant":
                pairs.append((history[i]["content"], history[i + 1]["content"]))
                i += 2
            else:
                i += 1
        recent_pairs = pairs[-3:]

        reqs = classify_requirements(user_q)

        deal_snapshot = f"""
Deal Snapshot (use only these values as shown):
Brand: {brand}
Tannery Rating: {tannery_rating}
Order Value (USD): {order_value:.2f}
Commission Rate (%): {commission_rate_pct:.2f}
Discount Given (%): {discount_rate_pct:.2f}
Payment Delay (Days): {payment_delay}
Base Failure Probability (%): {prob_failure_pct:.2f}
Adjusted Failure Probability (%): {prob_failure * 100:.2f}
Cost of Capital (%): {cost_of_capital_pct:.2f}
Large Loss Alert (USD): {loss_threshold:.2f}

Computed Outputs (do not re-calc; cite exactly as shown):
Gross Commission (USD): {gross_commission:.2f}
Capital Cost of Delay (USD): {capital_cost:.2f}
Expected Loss Exposure (USD): {expected_loss:.2f}
Risk-Adjusted Earnings (USD): {risk_adjusted:.2f}
Probability of Large Loss (%): {prob_large_loss * 100:.2f}
Worst Case Outcome (USD): {worst_case:.2f}
Deal Strength Score (0-100): {deal_score}
""".strip()

        leverage_lines = []
        for r in levers[:6]:
            leverage_lines.append(
                f'{r["lever"]} (per {r["concession_unit"]}): delta={r["delta_ra"]:.2f} USD | '
                f'friction={r["friction"]:.2f} | feas={r["feas"]:.1f} | '
                f'eligible={"Yes" if r["eligible"] else "No"}'
            )
        leverage_block = "\n".join(leverage_lines) if leverage_lines else "No leverage data."

        stress_lines = []
        for s in stresspack.get("stress", []):
            stress_lines.append(f'{s["scenario"]}: delta risk-adj = {s["delta_ra"]:.2f} USD')
        stress_block = "\n".join(stress_lines) if stress_lines else "No stress data."

        t = analysis["thresholds"]
        threshold_lines = []
        if t.get("delay_ra_breakeven_days"):
            threshold_lines.append(
                f"Payment delay RA break-even: {t['delay_ra_breakeven_days']} days "
                f"(risk-adjusted earnings hit zero at this delay, accounting for failure risk)"
            )
        if t.get("delay_cc_breakeven_days"):
            threshold_lines.append(
                f"Payment delay capital-only break-even: {t['delay_cc_breakeven_days']} days "
                f"(capital cost alone equals gross commission, ignoring failure risk)"
            )
        if t.get("pf_ra_breakeven_pct"):
            threshold_lines.append(
                f"Failure probability RA break-even: {t['pf_ra_breakeven_pct']}% "
                f"(risk-adjusted earnings hit zero at this failure rate)"
            )
        if t.get("discount_ra_breakeven_pct"):
            threshold_lines.append(
                f"Discount RA break-even: {t['discount_ra_breakeven_pct']}% "
                f"(risk-adjusted earnings hit zero at this discount level)"
            )
        if t.get("commission_ra_breakeven_pct"):
            threshold_lines.append(
                f"Commission RA break-even: {t['commission_ra_breakeven_pct']}% "
                f"(risk-adjusted earnings hit zero at this commission rate)"
            )
        thresholds_block = "\n".join(threshold_lines) if threshold_lines else "No thresholds computed."

        comparisons_block = "\n".join(analysis["comparisons"]) if analysis["comparisons"] else "No comparisons available."
        dominant_block = analysis["dominant_cost"]

        recent_conv = ""
        if recent_pairs:
            lines = []
            for u, a in recent_pairs:
                lines.append(f"User: {clean_text(u)}")
                lines.append(f"Assistant: {clean_text(a)}")
            recent_conv = "\n".join(lines)

        # FIX: avoid backslashes inside f-string expression blocks
        recent_conv_block = ""
        if recent_conv:
            recent_conv_block = "Recent conversation:\n" + recent_conv

        # NEW: question routing rules (prevents the exact failures you saw)
        routing_rules = """
Question routing rules (mandatory):
- If user asks "what's destroying more value" or "delay vs failure risk" or "which hurts more":
  Use ONLY: Capital Cost of Delay (USD) vs Expected Loss Exposure (USD). Do NOT use break-even headroom.
  Answer must explicitly name which is larger and cite both numbers.
- If user asks "minimum commission rate" or "what commission do I need":
  Use ONLY: Commission RA break-even (%) from Break-even thresholds section.
  Answer must state the exact minimum commission percentage and compare it to the current commission.
- If user asks "is discount killing this deal":
  Use ONLY: Discount RA break-even (%) AND Capital Cost vs Expected Loss AND Gross Commission.
- If user asks "what lever to push first" or "rank levers":
  Use lever comparisons block (normalized units). If none available, use leverage lines deltas.
""".strip()

        # UPDATED: stricter contract (locks format, stops "Reason:" drift)
        answer_contract = """
Answer contract (mandatory):
- Output format MUST be exactly 5 blocks in this order:

Answer:
(one decisive sentence)

Evidence:
(2–5 sentences, cite only numbers shown above, no new calculations)

Negotiation line:
(one sentence under 20 words, human, no corporate jargon)

Action:
(one decisive sentence)

Follow-up:
(None OR exactly one question)

- Never add extra section headers like "Reason".
- For "destroying more value" questions: Evidence must include BOTH Capital Cost of Delay and Expected Loss Exposure.
- For "minimum commission rate": Evidence must cite Commission RA break-even and current commission.
- No bullets. No markdown. Plain text only.
""".strip()

        reliability_rules = """
Rules:
- You are a senior luxury leather trade operator advising another senior operator. Not a consultant. Not an analyst. Not a textbook.
- Use ONLY the data provided below. Do NOT invent values or do your own calculations. Every number you cite must appear in the data sections.
- Cite values exactly as shown. Do not round differently.
- When the user asks which lever matters more, cite the precomputed comparison that includes the ratio. Do not calculate it yourself.
- Tone: calm, direct, commercially sharp. Banned phrases: "it is important to note", "in conclusion", "mutually beneficial agreement", "structural efficiency", "commercially viable."
- Negotiation line must sound human. Good: "We can hold on price but the terms need to come in."
- If information is missing, ask exactly ONE clarification question.
""".strip()

        intent_flags = f"""
Intent flags:
needs_quant={reqs["needs_quant"]}
needs_conditions={reqs["needs_conditions"]}
needs_recommendation={reqs["needs_recommendation"]}
needs_framing={reqs["needs_framing"]}
""".strip()

        prompt = f"""
You are advising as a seasoned leather trade operator.

{reliability_rules}

{deal_snapshot}

Leverage lines (precomputed - cite these, do not recalculate):
{leverage_block}

Precomputed lever comparisons (normalized units - cite directly when comparing levers):
{comparisons_block}

Dominant cost assessment: {dominant_block}

Stress tests (precomputed - cite directly, do not add individual deltas):
{stress_block}

Break-even thresholds (precomputed - cite when asked about conditions/walk-away):
{thresholds_block}

{routing_rules}

{recent_conv_block}

User question:
{user_q}

{intent_flags}

{answer_contract}
""".strip()

        with st.chat_message("assistant"):
            thinking = st.empty()
            thinking.write("Analysing…")

            raw = ask_groq(prompt)
            checked = enforce_format(raw)

            if checked == "":
                retry = prompt + "\n\nYou violated the required 5-block output format. Re-output ONLY in the exact 5-block format. No extra headers."
                raw2 = ask_groq(retry)
                checked2 = enforce_format(raw2)
                reply = raw2 if checked2 == "" else checked2
            else:
                reply = checked

            thinking.empty()
            st.write(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})


# =========================================================
# Run instructions
# =========================================================
# 1) pip install groq streamlit numpy
# 2) Create .streamlit/secrets.toml with: GROQ_API_KEY = "your_key_here"
# 3) streamlit run app.py