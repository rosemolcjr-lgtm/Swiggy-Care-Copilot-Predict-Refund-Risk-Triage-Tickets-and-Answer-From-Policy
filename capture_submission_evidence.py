"""Capture the Swiggy Care Copilot Part E and Part F evidence.

Run from the repository root while the local FastAPI server is running and
SWIGGY_EMBEDDING_BACKEND=minilm is set in this PowerShell session.

Writes:
  docs/agent_report.md
  docs/api_log.md
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.agent import run_agent
from src.embeddings import Embedder
from src.memory import Memory
from src.predict import predict_one, predict_batch

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
DATA = ROOT / "data" / "processed"
BASE_URL = "http://127.0.0.1:8000"

SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100, None),
    ("Order ORD000047 arrived late", 58, 50, None),
    ("ORD000009 reached after a long wait", 30, 50, None),
    ("ORD000001 was a bit late", 29, 0, None),
    ("ORD000002 was fine, just checking the status", 8, 0, None),
    ("ORD999999 never reached me", None, None, "not_found"),
    ("Where is ORD00026?", None, None, "malformed"),
    ("How long does a card refund take?", None, None, "P02"),
]


def compact(value, limit=420):
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def called_tools(result):
    return [entry.get("action", "") for entry in result.get("trace", [])]


def report_part_e() -> str:
    encoder = Embedder()
    if encoder.backend != "minilm":
        raise RuntimeError(
            "MiniLM is not active in this terminal. Run: "
            "$env:SWIGGY_EMBEDDING_BACKEND = \"minilm\" and retry."
        )

    session = Memory()
    if session.embedder.backend != "minilm":
        raise RuntimeError("Memory did not initialise the MiniLM backend.")

    rows = []
    turn12_recall = []
    turn11_recall = []
    for turn_no, message in enumerate(SCRIPTED_TURNS, start=1):
        result = run_agent(message, session)
        tools = called_tools(result)
        buffer_view, buffer_tokens, dropped = session.history_for_prompt()
        is_memory_question = any(
            term in message.lower()
            for term in ("remind", "which order", "my name", "what did i ask", "earlier")
        )
        recalled = session.recall(message, k=2) if is_memory_question else []
        recall_text = "; ".join(
            f"turn {item['turn']} (score {item['score']:.4f}): {compact(item['text'], 95)}"
            for item in recalled
        ) or "none"
        if turn_no == 11:
            turn11_recall = recalled
        if turn_no == 12:
            turn12_recall = recalled
        rows.append({
            "turn": turn_no,
            "user": message,
            "answer": compact(result.get("answer", ""), 360),
            "tools": ", ".join(tools) if tools else "none",
            "buffer_tokens": buffer_tokens,
            "dropped": dropped,
            "recalled": recall_text,
            "trace": result.get("trace", []),
        })

    # Validation requirements: empty, malformed, and unknown order IDs.
    empty_result = run_agent("   ", Memory())
    malformed_result = run_agent("Where is ORD00026?", Memory())
    unknown_result = run_agent("ORD999999 never reached me", Memory())

    # Eight scenarios, each in an independent fresh session.
    scenario_rows = []
    for index, (message, expected_delay, expected_comp, special) in enumerate(SCENARIOS, start=1):
        result = run_agent(message, Memory())
        tools = called_tools(result)
        compensation = None
        order_error = None
        top_policy = None
        for entry in result.get("trace", []):
            action = entry.get("action")
            observation = entry.get("observation", {})
            if action == "check_delay_compensation" and "error" not in observation:
                compensation = observation
            elif action == "get_order_details" and "error" in observation:
                order_error = observation.get("error")
            elif action == "search_policy":
                hits = observation.get("results", [])
                if hits:
                    top_policy = hits[0].get("id")

        if special == "not_found":
            passed = tools == ["get_order_details"] and order_error == "Order not found"
            delay_value = "—"
            comp_value = "—"
            expected_label = "only lookup; not found"
        elif special == "malformed":
            passed = len(tools) == 0 and "could not verify" in result.get("answer", "").lower()
            delay_value = "—"
            comp_value = "—"
            expected_label = "no tool; malformed ID refused"
        elif special == "P02":
            passed = "search_policy" in tools and top_policy == "P02" and "[P02]" in result.get("answer", "")
            delay_value = "—"
            comp_value = "—"
            expected_label = "search_policy; cite P02"
        else:
            delay_value = compensation.get("delay_min") if compensation else None
            comp_value = compensation.get("compensation_inr") if compensation else None
            passed = delay_value == expected_delay and comp_value == expected_comp
            expected_label = f"delay {expected_delay}; INR {expected_comp}"
        scenario_rows.append({
            "number": index,
            "message": message,
            "tools": ", ".join(tools) if tools else "none",
            "delay": delay_value if delay_value is not None else "—",
            "compensation": comp_value if comp_value is not None else "—",
            "expected": expected_label,
            "result": "PASS" if passed else "FAIL",
            "answer": compact(result.get("answer", ""), 220),
        })

    # Exact Turn-6 recall check at the end of the scripted session.
    turn6_recalled = next((item for item in turn12_recall if item.get("turn") == 6), None)
    keyfacts = session.key_facts
    turn11_keyfacts_ok = (
        keyfacts.get("name") == "Aarav"
        and keyfacts.get("city") == "Pune"
        and keyfacts.get("last_order_id") == "ORD000266"
    )

    lines = [
        "# Agent report",
        "",
        "## Runtime configuration",
        "",
        f"- Embedding backend: **{encoder.backend}**",
        "- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`",
        "- Embedding dimension: 384",
        "- Session: one fresh in-process `Memory` instance for exactly the 12 prescribed user messages.",
        "",
        "## Routing rules",
        "",
        "- Empty text and malformed order IDs are refused before any tool call.",
        "- A well-formed order ID triggers `get_order_details` first; a missing order stops after that lookup.",
        "- For a known order ID, the agent calls delay compensation and refund-risk prediction; applicable policy retrieval may also run.",
        "- A late-delivery/compensation follow-up without an ID uses the remembered order ID and calls order lookup plus compensation.",
        "- Policy and ticket issue questions use `search_policy` and cite the retrieved policy ID.",
        "- Memory questions use key facts for identity/order recall and vector recall for earlier-question recall.",
        "",
        "## Scripted 12-turn session",
        "",
        "| Turn | User message | Assistant answer | Tools called | Buffer tokens | Older turns dropped? | Recalled turns |",
        "|---:|---|---|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['turn']} | {row['user'].replace('|', '/')} | {row['answer'].replace('|', '/')} | "
            f"{row['tools']} | {row['buffer_tokens']} | {row['dropped']} | {row['recalled'].replace('|', '/')} |"
        )

    lines += [
        "",
        "## Turn-11 key-facts verification",
        "",
        f"- Name: `{keyfacts.get('name', 'NOT FOUND')}`",
        f"- City: `{keyfacts.get('city', 'NOT FOUND')}`",
        f"- Last order ID: `{keyfacts.get('last_order_id', 'NOT FOUND')}`",
        f"- All expected key facts correct: **{turn11_keyfacts_ok}**",
        "",
        "## Turn-12 vector-memory verification",
        "",
    ]
    if turn6_recalled:
        lines.append(
            f"- Correct Turn-6 question retrieved: **{turn6_recalled['text']}**"
        )
        lines.append(f"- Original turn: **{turn6_recalled['turn']}**")
        lines.append(f"- Cosine similarity: **{turn6_recalled['score']:.6f}**")
    else:
        lines.append("- **FAIL:** the Turn-6 mobile-number question was not among the top-2 recalled turns.")
    lines += [
        "",
        "## Validation behaviour",
        "",
        f"- Empty message: answer `{compact(empty_result.get('answer', ''))}`; tools called: `{called_tools(empty_result)}`.",
        f"- Malformed ID `ORD00026`: answer `{compact(malformed_result.get('answer', ''))}`; tools called: `{called_tools(malformed_result)}`.",
        f"- Unknown ID `ORD999999`: answer `{compact(unknown_result.get('answer', ''))}`; tools called: `{called_tools(unknown_result)}`.",
        "",
        "## Eight scenario checks",
        "",
        "| # | Message | Tools called | Delay | Compensation INR | Expected | Result |",
        "|---:|---|---|---:|---:|---|---|",
    ]
    for row in scenario_rows:
        lines.append(
            f"| {row['number']} | {row['message']} | {row['tools']} | {row['delay']} | "
            f"{row['compensation']} | {row['expected']} | {row['result']} |"
        )
    lines += [
        "",
        "## Scenario answer details",
        "",
    ]
    for row in scenario_rows:
        lines.append(f"- Scenario {row['number']}: {row['answer']}")
    lines += [
        "",
        "## Single-agent design",
        "",
        "A single orchestrator is suitable here because the workflow has a small deterministic tool set, a shared order context, one session memory and one response policy. Multiple agents would be justified if risk investigation, policy interpretation and technical troubleshooting needed separate permissions, specialised prompts or independent evaluations. A router could pass a validated order record to a risk agent, a ticket category to a routing agent, and retrieved policy passages to a response agent. The hand-off contract should preserve order IDs, policy source tags and audit traces.",
        "",
        "## Acceptance summary",
        "",
        f"- Exactly 12 scripted messages executed: **{len(rows) == 12}**",
        f"- Turn-11 key facts correct: **{turn11_keyfacts_ok}**",
        f"- Turn-12 recalled Turn 6: **{turn6_recalled is not None}**",
        f"- Validation behaviours: empty/no tools = **{len(empty_result.get('trace', [])) == 0}**; malformed/no tools = **{len(malformed_result.get('trace', [])) == 0}**; unknown/one lookup = **{called_tools(unknown_result) == ['get_order_details']}**",
        f"- Eight scenarios passed: **{sum(row['result'] == 'PASS' for row in scenario_rows)}/8**",
        "",
        "Note: This report is generated by executing the repository's `run_agent` code against the prescribed scripted messages and scenarios in this local environment. It is not transcribed or inferred from screenshots.",
        "",
    ]
    return "\n".join(lines)


def http_post(path: str, payload: dict) -> tuple[int, object, float]:
    data = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            body = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        status = exc.code
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        response_obj = json.loads(body) if body else None
    except json.JSONDecodeError:
        response_obj = body
    return status, response_obj, elapsed_ms


def json_block(value) -> str:
    return "```json\n" + json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n```"


def risk_payload_from_row(row: pd.Series) -> dict:
    return {
        "customer_id": str(row["customer_id"]),
        "order_id": str(row["order_id"]),
        "order_date": pd.to_datetime(row["order_date"]).strftime("%Y-%m-%d"),
        "order_hour": int(row["order_hour"]),
        "city": str(row["city"]),
        "city_tier": str(row["city_tier"]),
        "cuisine_category": str(row["cuisine_category"]),
        "membership_level": str(row["membership_level"]),
        "payment_mode": str(row["payment_mode"]),
        "weather": str(row["weather"]),
        "items_count": int(row["items_count"]),
        "order_value_inr": float(row["order_value_inr"]),
        "delivery_distance_km": float(row["delivery_distance_km"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "restaurant_rating": float(row["restaurant_rating"]),
        "customer_age": float(row["customer_age"]),
        "customer_tenure_days": int(row["customer_tenure_days"]),
        "orders_last_90d": int(row["orders_last_90d"]),
        "avg_order_value_inr": float(row["avg_order_value_inr"]),
        "is_high_value_order": bool(row["is_high_value_order"]),
    }


def report_part_f() -> str:
    # Check that the real local server is reachable before recording evidence.
    with urllib.request.urlopen(BASE_URL + "/health", timeout=10) as response:
        health = json.loads(response.read().decode("utf-8"))
        if response.status != 200:
            raise RuntimeError(f"Health endpoint returned HTTP {response.status}")

    clean_path = DATA / "orders_clean.csv"
    if not clean_path.exists():
        raise FileNotFoundError(f"Missing {clean_path}; run the Part A pipeline first.")
    orders = pd.read_csv(clean_path)
    if len(orders) < 100:
        raise RuntimeError("Expected the cleaned 4,000-order dataset before the timing benchmark.")

    risk_rows = [risk_payload_from_row(orders.iloc[0]), risk_payload_from_row(orders.iloc[1])]
    calls = []

    def record(section, label, path, payload):
        status, response, elapsed = http_post(path, payload)
        calls.append({"section": section, "label": label, "path": path, "request": payload,
                      "status": status, "response": response, "elapsed_ms": elapsed})

    record("POST /predict-risk", "valid order 1", "/predict-risk", risk_rows[0])
    record("POST /predict-risk", "valid order 2", "/predict-risk", risk_rows[1])
    record("POST /predict-risk", "invalid missing required fields", "/predict-risk", {"customer_id": "C0001"})

    record("POST /triage", "valid late-delivery ticket", "/triage",
           {"text": "My order is very late and has not arrived."})
    record("POST /triage", "valid payment ticket", "/triage",
           {"text": "Money got debited but my order was not confirmed."})
    record("POST /triage", "invalid empty text", "/triage", {"text": ""})

    record("POST /ask", "valid UPI policy question", "/ask",
           {"message": "How long does a UPI refund take after approval?", "session_id": "api-evidence-policy"})
    record("POST /ask", "valid order follow-up", "/ask",
           {"message": "My order ORD000266 was late", "session_id": "api-evidence-order"})
    record("POST /ask", "invalid empty message", "/ask",
           {"message": "", "session_id": "api-evidence-invalid"})

    # Batch versus real-time timing and probability parity.
    sample = risk_payload_from_row(orders.iloc[0])
    repeats = 100
    start = time.perf_counter()
    single_probs = [predict_one(sample) for _ in range(repeats)]
    single_elapsed = time.perf_counter() - start
    single_average_ms = single_elapsed * 1000 / repeats

    batch_output = DATA / "predictions_batch.csv"
    start = time.perf_counter()
    batch_df = predict_batch(str(clean_path), str(batch_output))
    batch_elapsed = time.perf_counter() - start
    batch_per_order_ms = batch_elapsed * 1000 / len(batch_df)

    # Verify the first 20 batch predictions against one-at-a-time results.
    first20 = orders.head(20).to_dict("records")
    first20_single = np.asarray([predict_one(row) for row in first20], dtype=float)
    first20_batch = batch_df["refund_risk_probability"].head(20).to_numpy(dtype=float)
    parity_max_diff = float(np.max(np.abs(first20_single - first20_batch)))
    parity_ok = bool(np.allclose(first20_single, first20_batch, atol=1e-9, rtol=0))

    grouped = {}
    for call in calls:
        grouped.setdefault(call["section"], []).append(call)

    lines = [
        "# API log",
        "",
        "Server start command: `python -m uvicorn app:app --reload`. Requests below were sent to the running local server at `http://127.0.0.1:8000`; elapsed times were measured around each HTTP request with `time.perf_counter()` and include local HTTP overhead.",
        "",
        f"Health check: `{json.dumps(health)}`",
        "",
    ]
    for section in ("POST /predict-risk", "POST /triage", "POST /ask"):
        lines += [f"## {section}", ""]
        for index, call in enumerate(grouped.get(section, []), start=1):
            lines += [
                f"### {index}. {call['label']} (HTTP {call['status']}; {call['elapsed_ms']:.2f} ms)",
                "Request:",
                json_block(call["request"]),
                "Response:",
                json_block(call["response"]),
                "",
            ]

    lines += [
        "## Batch versus real-time prediction",
        "",
        "| Mode | Calls/orders | Total time | Per-order time |",
        "|---|---:|---:|---:|",
        f"| `predict_one` repeated on one order | {repeats} calls | {single_elapsed:.4f} s | {single_average_ms:.3f} ms/call |",
        f"| `predict_batch` over the cleaned dataset | {len(batch_df)} orders | {batch_elapsed:.4f} s | {batch_per_order_ms:.4f} ms/order |",
        "",
        f"20-row parity check: **{'PASS' if parity_ok else 'FAIL'}**; maximum absolute probability difference = `{parity_max_diff:.12g}` (required tolerance: `1e-9`).",
        "",
        "Use `predict_one` for a live care interaction when one order needs an immediate risk score. Use `predict_batch` for a nightly or scheduled proactive review where thousands of orders can be scored together efficiently. Batch processing avoids repeated model and feature-preparation overhead for each record.",
        "",
        "Note: These timings are from this local machine and are environment-specific; they are not cloud or production latency measurements.",
        "",
    ]
    return "\n".join(lines)


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    print("Generating Part E agent report with MiniLM...")
    agent_text = report_part_e()
    (DOCS / "agent_report.md").write_text(agent_text, encoding="utf-8")
    print(f"Wrote {DOCS / 'agent_report.md'}")

    print("Generating Part F API log from the running local server...")
    api_text = report_part_f()
    (DOCS / "api_log.md").write_text(api_text, encoding="utf-8")
    print(f"Wrote {DOCS / 'api_log.md'}")
    print("Evidence generation complete.")
    print("Review both Markdown files before committing or submitting.")


if __name__ == "__main__":
    main()
