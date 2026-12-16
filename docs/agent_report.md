# Agent report

## Runtime configuration

- Embedding backend: **minilm**
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Session: one fresh in-process `Memory` instance for exactly the 12 prescribed user messages.

## Routing rules

- Empty text and malformed order IDs are refused before any tool call.
- A well-formed order ID triggers `get_order_details` first; a missing order stops after that lookup.
- For a known order ID, the agent calls delay compensation and refund-risk prediction; applicable policy retrieval may also run.
- A late-delivery/compensation follow-up without an ID uses the remembered order ID and calls order lookup plus compensation.
- Policy and ticket issue questions use `search_policy` and cite the retrieved policy ID.
- Memory questions use key facts for identity/order recall and vector recall for earlier-question recall.

## Scripted 12-turn session

| Turn | User message | Assistant answer | Tools called | Buffer tokens | Older turns dropped? | Recalled turns |
|---:|---|---|---|---:|---|---|
| 1 | Hi, I am Aarav from Pune. | I can help with delivery, payment, item, refund or account issues. Please share an order ID if this concerns an order. | none | 29 | False | none |
| 2 | My order ORD000266 was very late. | {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER] | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 46 | False | none |
| 3 | Will I get any compensation for it? | {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER] | get_order_details, check_delay_compensation, search_policy | 64 | False | none |
| 4 | Also what is the refund timeline for UPI? | P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 123 | False | none |
| 5 | Can I use two promo codes next time? | P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 137 | True | none |
| 6 | How do I change my registered mobile number? | P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 144 | True | none |
| 7 | Do Gold members get free delivery? | P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 139 | True | none |
| 8 | The app freezes on the cart page. | P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 143 | True | none |
| 9 | What is the cancellation fee after the restaurant accepts? | P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 150 | True | none |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 146 | True | none |
| 11 | Remind me which order I complained about and what is my name? | {'key_facts': {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}} [MEMORY] | none | 129 | True | turn 2 (score 0.4922): My order ORD000266 was very late.; turn 3 (score 0.1880): Will I get any compensation for it? |
| 12 | What did I ask earlier about changing my number? | {'recalled_turns': [{'turn': 6, 'text': 'How do I change my registered mobile number?', 'score': 0.555209304443715}, {'turn': 11, 'text': 'Remind me which order I complained about and what is my name?', 'score': 0.30589899060794806}]} [MEMORY] | none | 114 | True | turn 6 (score 0.5552): How do I change my registered mobile number?; turn 11 (score 0.3059): Remind me which order I complained about and what is my name? |

## Turn-11 key-facts verification

- Name: `Aarav`
- City: `Pune`
- Last order ID: `ORD000266`
- All expected key facts correct: **True**

## Turn-12 vector-memory verification

- Correct Turn-6 question retrieved: **How do I change my registered mobile number?**
- Original turn: **6**
- Cosine similarity: **0.555209**

## Validation behaviour

- Empty message: answer `Please enter a message so I can help.`; tools called: `[]`.
- Malformed ID `ORD00026`: answer `I could not verify that order ID. Please check it and try again.`; tools called: `[]`.
- Unknown ID `ORD999999`: answer `I couldn't find that order. Please verify the order ID and contact care if it is correct.`; tools called: `['get_order_details']`.

## Eight scenario checks

| # | Message | Tools called | Delay | Compensation INR | Expected | Result |
|---:|---|---|---:|---:|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 104 | 100 | delay 104; INR 100 | PASS |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 58 | 50 | delay 58; INR 50 | PASS |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | delay 30; INR 50 | PASS |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 29 | 0 | delay 29; INR 0 | PASS |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | delay 8; INR 0 | PASS |
| 6 | ORD999999 never reached me | get_order_details | — | — | only lookup; not found | PASS |
| 7 | Where is ORD00026? | none | — | — | no tool; malformed ID refused | PASS |
| 8 | How long does a card refund take? | search_policy | — | — | search_policy; cite P02 | PASS |

## Scenario answer details

- Scenario 1: {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} [ORDER]
- Scenario 2: {'order_id': 'ORD000047', 'delay_min': 58, 'compensation_inr': 50, 'policy_id': 'P01'} [ORDER]
- Scenario 3: {'order_id': 'ORD000009', 'delay_min': 30, 'compensation_inr': 50, 'policy_id': 'P01'} [ORDER]
- Scenario 4: {'order_id': 'ORD000001', 'delay_min': 29, 'compensation_inr': 0, 'policy_id': 'P01'} [ORDER]
- Scenario 5: {'order_id': 'ORD000002', 'delay_min': 8, 'compensation_inr': 0, 'policy_id': 'P01'} [ORDER]
- Scenario 6: I couldn't find that order. Please verify the order ID and contact care if it is correct.
- Scenario 7: I could not verify that order ID. Please check it and try again.
- Scenario 8: P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start whe...

## Single-agent design

A single orchestrator is suitable here because the workflow has a small deterministic tool set, a shared order context, one session memory and one response policy. Multiple agents would be justified if risk investigation, policy interpretation and technical troubleshooting needed separate permissions, specialised prompts or independent evaluations. A router could pass a validated order record to a risk agent, a ticket category to a routing agent, and retrieved policy passages to a response agent. The hand-off contract should preserve order IDs, policy source tags and audit traces.

## Acceptance summary

- Exactly 12 scripted messages executed: **True**
- Turn-11 key facts correct: **True**
- Turn-12 recalled Turn 6: **True**
- Validation behaviours: empty/no tools = **True**; malformed/no tools = **True**; unknown/one lookup = **True**
- Eight scenarios passed: **8/8**

Note: This report is generated by executing the repository's `run_agent` code against the prescribed scripted messages and scenarios in this local environment. It is not transcribed or inferred from screenshots.
