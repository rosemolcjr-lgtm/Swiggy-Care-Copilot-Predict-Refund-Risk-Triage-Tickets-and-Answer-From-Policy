# Agent report

## Routing rules
- Empty text and malformed IDs are refused before tools.
- Any valid order ID triggers one order lookup; known orders also trigger P01 compensation and refund-risk prediction.
- A remembered order is used for a late-delivery/compensation follow-up without requiring the ID again.
- A ticket issue or explicit policy question invokes policy retrieval.
- Memory questions put key facts first for identity/order recall, and vector-recalled turns first for “what did I ask earlier?” questions.

## Scripted 12-turn session

| Turn | User | Assistant answer | Tools called | Buffer tokens | Older turns dropped? | Recalled turns |
|---:|---|---|---|---:|---|---|
| 1 | Hi, I am Aarav from Pune. | I can help with delivery, payment, item, refund or account issues. Please share an order ID if this concerns an order. | none | 29 | False | none |
| 2 | My order ORD000266 was very late. | {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER] | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 46 | False | 1 (0.000) |
| 3 | Will I get any compensation for it? | {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER] | get_order_details, check_delay_compensation, search_policy | 64 | False | 1 (0.000), 2 (0.000) |
| 4 | Also what is the refund timeline for UPI? | P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the orde | search_policy | 123 | False | 3 (0.234), 2 (0.156) |
| 5 | Can I use two promo codes next time? | P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 137 | True | 1 (0.000), 2 (0.000) |
| 6 | How do I change my registered mobile number? | P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity ve | search_policy | 144 | True | 2 (0.084), 4 (0.072) |
| 7 | Do Gold members get free delivery? | P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 139 | True | 1 (0.185), 6 (0.154) |
| 8 | The app freezes on the cart page. | P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 143 | True | 4 (0.200), 3 (0.156) |
| 9 | What is the cancellation fee after the restaurant accepts? | P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P | search_policy | 150 | True | 4 (0.415), 8 (0.237) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 146 | True | 4 (0.125), 2 (0.073) |
| 11 | Remind me which order I complained about and what is my name? | {'key_facts': {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}} [MEMORY] | none | 129 | True | 4 (0.248), 2 (0.232) |
| 12 | What did I ask earlier about changing my number? | {'recalled_turns': [{'turn': 6, 'text': 'How do I change my registered mobile number?', 'score': 0.214834472822509}, {'turn': 11, 'text': 'Remind me which order I complained about and what is my name?', 'score': 0.14907120201515253}]} [MEMORY] | none | 114 | True | 6 (0.215), 11 (0.149) |

## Validation checks
- Empty message: politely refused; tools called: 0.
- Malformed ID ORD00026: politely refused; tools called: 0.
- Unknown ID ORD999999: politely refused after exactly one tool call: get_order_details.

## Eight scenario checks

| # | Scenario | Tools called | Delay | Compensation INR | Result |
|---:|---|---|---:|---:|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 104 | 100 | PASS |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 58 | 50 | PASS |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | PASS |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 29 | 0 | PASS |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | PASS |
| 6 | ORD999999 never reached me | get_order_details | — | — | PASS |
| 7 | Where is ORD00026? | none | — | — | PASS |
| 8 | How long does a card refund take? | search_policy | — | — | PASS |

## Single-agent design
A single orchestrator is appropriate because this prototype has a small deterministic tool set, one shared session memory and one response policy. Separate agents would be useful if risk investigation, policy interpretation and technical troubleshooting required independent permissions or specialist evaluation. A router could pass a validated order record to a risk agent, a ticket category to a triage agent, and retrieved policy passages to a response agent. Shared identifiers, source citations and audit traces would be the hand-off contract.
