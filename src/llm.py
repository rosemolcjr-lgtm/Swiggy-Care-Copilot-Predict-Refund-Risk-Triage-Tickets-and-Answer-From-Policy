

import ast
import re

REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history=None, insufficient=False):
    """Build a structured policy-grounded prompt."""

    context = []

    for chunk in chunks or []:
        tag = chunk.get("source", chunk.get("id", "UNKNOWN"))
        context.append(f"[{tag}] {chunk.get('text', '')}")

    if history:
        context.extend(
            [f"[MEMORY] {item}" for item in history]
        )

    if insufficient:
        context = [
            "[INSUFFICIENT] No applicable policy context was retrieved."
        ]

    return f"""Goal: Answer the customer question using the supplied care context.

Context:
{chr(10).join(context)}

Constraint: Answer only from Context, cite the source tag, and keep the answer under 80 words.

Question: {query}
"""


def _extract_dicts(prompt, tag):
    """Extract dictionary-like tool observations from a context section."""

    pattern = (
        rf"^\[{tag}\]\s*(.*?)(?=\n\[(?:P\d{{2}}|MEMORY|ORDER)\]|\nConstraint:)"
    )

    matches = re.findall(
        pattern, prompt, re.MULTILINE | re.DOTALL
    )

    results = []

    for value in matches:
        try:
            parsed = ast.literal_eval(value.strip())
            if isinstance(parsed, dict):
                results.append(parsed)
        except (ValueError, SyntaxError):
            continue

    return results


def mock_llm(prompt):
    """Generate a deterministic, context-grounded customer response."""

    if "[INSUFFICIENT]" in prompt:
        return REFUSAL

    question_match = re.search(
        r"Question:\s*(.*)",
        prompt,
        re.DOTALL
    )

    question = question_match.group(1).strip().lower() if question_match else ""

    # Handle order and compensation information.
    order_data = _extract_dicts(prompt, "ORDER")

    compensation = next(
        (x for x in order_data if "compensation_inr" in x),
        None
    )

    details = next(
        (x for x in order_data if "actual_delivery_min" in x),
        None
    )

    if compensation and details:
        delay = compensation.get("delay_min", 0)
        amount = compensation.get("compensation_inr", 0)
        order_id = compensation.get("order_id", "your order")

        answer = (
            f"Your order {order_id} was delivered "
            f"{delay} minutes after the promised ETA. "
        )

        if amount > 0:
            answer += (
                f"You are eligible for ₹{amount} compensation "
                "under the late-delivery policy."
            )
        else:
            answer += (
                "No compensation is due because the delay "
                "was below the 30-minute eligibility threshold."
            )

        return answer + " [P01]"

    # Handle policy-only questions.
    policy_match = re.search(
        r"^\[(P\d{2})\]\s*(.*?)(?=\n\[(?:P\d{2}|MEMORY|ORDER)\]|\nConstraint:)",
        prompt,
        re.MULTILINE | re.DOTALL
    )

    if policy_match:
        tag = policy_match.group(1)
        text = policy_match.group(2).replace("## ", "").strip()

        # Remove the policy heading.
        text = re.sub(r"^[^\n]+\n", "", text).strip()

        words = text.split()
        if len(words) > 75:
            text = " ".join(words[:75])

        return f"{text} [{tag}]"

    # Handle memory context.
    memory_match = re.search(
        r"^\[MEMORY\]\s*(.*?)(?=\n\[(?:P\d{2}|MEMORY|ORDER)\]|\nConstraint:)",
        prompt,
        re.MULTILINE | re.DOTALL
    )

    if memory_match:
        return f"I found relevant information in our conversation history: {memory_match.group(1).strip()} [MEMORY]"

    return REFUSAL
