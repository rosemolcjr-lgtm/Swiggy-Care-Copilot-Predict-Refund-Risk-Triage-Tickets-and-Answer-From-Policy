
# Part D – Retrieval-Augmented Generation (RAG) Report

## 1. Policy Document Preparation

The Care Policy Handbook contains 12 policy sections, identified as P01 to P12.

Two chunking approaches were implemented:

- **Section-based chunking:** 12 chunks, with one chunk for each policy section.
- **Fixed-size chunking:** 15 chunks, using a chunk size of 200 characters.

Section-based chunking preserves the meaning and structure of each policy. Fixed-size chunking provides a comparison with a character-based approach.

The section-based approach was selected for the main policy retrieval store.

## 2. Embedding Model

- **Embedding backend:** MiniLM
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding dimension:** 384
- **Policy store:** `data/processed/policy_store.json`

The MiniLM backend was verified successfully. The model generated 384-dimensional embeddings for the policy sections and customer questions.

## 3. Retrieval Methods

Three retrieval approaches were evaluated:

1. **Section semantic retrieval:** Uses MiniLM embeddings of complete policy sections.
2. **Fixed-size semantic retrieval:** Uses MiniLM embeddings of 200-character policy chunks.
3. **Keyword retrieval:** Uses TF-IDF with English stop-word removal and unigram/bigram features.

Cosine similarity was used to rank semantic retrieval results. The keyword baseline used cosine similarity between TF-IDF vectors.

The main RAG implementation retrieves the top three policy sections.

A minimum similarity threshold of 0.20 is used. If the highest retrieval score is below this threshold, the system returns:

`No policy found for this question.`

## 4. Retrieval Evaluation

A test set of 15 questions was used:

- 12 in-scope questions covering policy sections P01 to P12.
- 3 out-of-scope questions unrelated to the Care Policy Handbook.

### 4.1 Individual section-based retrieval results

| Question | Expected | Retrieved | Score |
|---|---|---|---:|
| Late delivery compensation | P01 | P01 | 0.657769 |
| UPI refund timeline | P02 | P02 | 0.694983 |
| Missing item | P03 | P03 | 0.677346 |
| Cold or stale food | P04 | P04 | 0.537833 |
| Failed payment | P05 | P05 | 0.629831 |
| Cash on Delivery limit | P06 | P06 | 0.691877 |
| Order cancellation | P07 | P07 | 0.768099 |
| Promo code usage | P08 | P08 | 0.667240 |
| Mobile number change | P09 | P09 | 0.634108 |
| App crashing | P10 | P10 | 0.605812 |
| Gold membership benefits | P11 | P11 | 0.642220 |
| Ticket escalation | P12 | P12 | 0.747345 |

All 12 questions retrieved the expected policy section as the top result.

### 4.2 Comparison of retrieval methods

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section semantic | 12/12 (100%) | 12/12 (100%) |
| Fixed-size semantic | 12/12 (100%) | 12/12 (100%) |
| Keyword TF-IDF | 12/12 (100%) | 12/12 (100%) |

All three retrieval approaches achieved 100% Hit@1 and Hit@3 on the 12-question evaluation set.

### 4.3 Out-of-scope evaluation

The similarity threshold was set to 0.20.

| Question | Highest similarity | Result |
|---|---:|---|
| What is the capital of Australia? | 0.020693 | Rejected |
| Can you recommend a laptop for gaming? | 0.079367 | Rejected |
| How should I invest in mutual funds? | 0.027853 | Rejected |

All three out-of-scope questions were rejected.

### 4.4 Threshold evaluation

- In-scope questions tested: 12
- In-scope false refusals: 0
- Out-of-scope questions tested: 3
- Out-of-scope questions rejected: 3

The highest out-of-scope similarity score was 0.079367. The lowest top-1 in-scope score was 0.537833.

This provides a clear separation for the tested questions using the 0.20 threshold. It does not guarantee rejection of every possible out-of-scope question.

## 5. Cosine Similarity Validation

The custom cosine similarity implementation was compared against scikit-learn's `cosine_similarity`.

- Number of embedding pairs checked: 30
- Maximum absolute difference: 0.0000000894
- Allowed tolerance: 0.000001
- Validation result: Passed

The maximum difference was below the specified tolerance of 1e-6.

## 6. Answer Generation and Prompt Design

The system uses a deterministic extractive mock LLM rather than a production generative language model.

The prompt builder includes:

- **Goal:** Answer the customer's question using the supplied care context.
- **Context:** Retrieved policy sections and their source identifiers.
- **Constraint:** Answer only from the supplied context, cite the source, and stay under 80 words.
- **Format:** A concise answer with a source identifier.
- **Example:** Sample questions and answers, including an out-of-scope refusal.

Answers include source identifiers such as `[P01]` and `[P02]`.

If sufficient policy context is unavailable, the system returns:

`No policy found for this question.`

## 7. RAG Compared with Fine-Tuning

RAG retrieves relevant information from an external knowledge source at query time.

The Care Policy Handbook can be updated and the policy store rebuilt without retraining the ticket classifier.

Fine-tuning changes a model's learned parameters using additional training examples.

Fine-tuning can help a model learn a particular task, style or domain-specific pattern.

However, changing a policy through fine-tuning generally requires another training process.

RAG is suitable for frequently changing care policies because the knowledge source can be updated independently.

Supervised classification is more suitable for ticket routing because it learns category boundaries from labelled ticket examples.

## 8. Limitations

The evaluation uses a relatively small test set of 15 questions.

All three retrieval approaches achieved 100% on the selected 12 in-scope questions. This result should not be interpreted as guaranteed performance on unseen questions.

The similarity threshold was evaluated against only three out-of-scope examples.

The answer-generation component is a deterministic extractive mock LLM, not a production generative language model.

Additional testing with paraphrased questions, ambiguous queries, overlapping policies and a larger out-of-scope dataset would provide stronger evidence of generalisation.
## 9. Conclusion

The RAG implementation successfully retrieved the expected policy section for all 12 tested in-scope questions.

Section semantic retrieval, fixed-size semantic retrieval and keyword TF-IDF retrieval each achieved 100% Hit@1 and Hit@3 on the evaluation set.

All three out-of-scope questions were rejected using the 0.20 similarity threshold, with no false refusals among the 12 in-scope questions.

The cosine similarity implementation also passed validation against scikit-learn within the required tolerance.

The results demonstrate a working baseline for retrieving policy information from the Care Policy Handbook.
