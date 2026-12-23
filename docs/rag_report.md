 # Part D – Retrieval-Augmented Generation (RAG) Report

## 1. Policy Document Preparation

The Care Policy Handbook contains 12 policy sections, identified as P01 to P12.

Two chunking approaches were implemented:

- **Section-based chunking:** 12 chunks, with one chunk for each policy section.
- **Fixed-size chunking:** 15 chunks.

Section-based chunking was used for the policy retrieval store because it preserves the meaning and structure of each policy.

## 2. Embedding Model

- **Embedding backend:** MiniLM
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding dimension:** 384
- **Policy store:** `data/processed/policy_store.json`

The MiniLM backend was verified successfully. The model loading error was `None`, and the policy store was rebuilt with 12 policy sections.

## 3. Retrieval Method

The system converts policy sections and customer questions into 384-dimensional embeddings.

Cosine similarity is used to rank policy sections according to their relevance to the customer question. The top three retrieved sections are considered by the retrieval function.

The system uses a minimum similarity threshold of **0.20**. If the highest retrieval score is below this threshold, the system returns:

`No policy found for this question.`

The threshold was selected based on the observed evaluation scores. It separates the 12 tested policy questions from the three tested out-of-scope questions.

## 4. Retrieval Evaluation

A test set of 15 questions was used:

- 12 questions covering policy sections P01–P12.
- 3 out-of-scope questions unrelated to the Care Policy Handbook.

### Evaluation results

| Evaluation category | Result |
|---|---:|
| Correct policy retrieval | 12/12 |
| Policy retrieval accuracy (top-1) | 100% |
| Out-of-scope questions rejected | 3/3 |
| Total evaluation checks passed | 15/15 |

### Out-of-scope evaluation

| Question | Highest similarity score | Result |
|---|---:|---|
| What is the capital of Australia? | 0.0207 | Rejected |
| Which laptop should I buy? | 0.1561 | Rejected |
| Should I invest in mutual funds? | 0.0294 | Rejected |

The highest out-of-scope score was 0.1561, while the lowest top-1 score among the 12 policy questions was 0.4971.

This provided a clear separation for the tested questions when using a threshold of 0.20.

## 5. Answer Generation

The system uses a deterministic extractive mock LLM to generate answers from retrieved policy context.

Answers include the corresponding policy source identifier, such as `[P01]` or `[P02]`.

When the highest similarity score is below the configured threshold, the system refuses to provide a policy answer and responds with:

`No policy found for this question.`

This approach keeps the answers grounded in the retrieved policy text.

## 6. Key Findings

- Section-based chunking produced 12 policy chunks.
- MiniLM generated 384-dimensional embeddings.
- All 12 in-scope questions retrieved the expected policy section as the top result.
- All three tested out-of-scope questions were rejected.
- The configured minimum similarity threshold was 0.20.
- The policy store can be rebuilt when policy content changes, without retraining the supervised ticket-classification model.

## 7. Limitations

The evaluation uses a small test set of 15 questions. The selected similarity threshold is supported by these observed results but does not guarantee correct rejection of every possible out-of-scope question.

The answer-generation component uses a deterministic extractive mock LLM rather than a production generative language model. Further testing with paraphrased questions, ambiguous queries, and additional out-of-scope examples would improve evaluation coverage.

## 8. Conclusion

The RAG implementation successfully retrieved the expected policy section for all 12 tested policy questions and rejected all three tested out-of-scope questions.

The combination of section-based chunking, MiniLM embeddings, cosine similarity, and a minimum similarity threshold provides a working baseline for retrieving answers from the Care Policy Handbook.
RAG report

Section chunk count: 12. Fixed-size chunk count: 15.

Embedding backend: **minilm**. Model: `sentence-transformers/all-MiniLM-L6-v2`.

All embeddings have 384 columns. The section store is saved to `data/processed/policy_store.json`. Retrieval is suitable for frequently changing care rules because policy text can be updated without retraining a classifier. Ticket routing is better handled by supervised classification because it learns ticket-category boundaries from labelled examples.
