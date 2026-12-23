# Ticket text report

## Text cleaning and preprocessing

The ticket text was cleaned before classification. The cleaning process converts text to lowercase, removes URLs, order references, mentions, hashtags, punctuation and digits, and removes extra whitespace.

The preprocessing stage additionally removes English stopwords and applies Porter stemming.

### Five original and processed ticket examples

| Original ticket | Cleaned text | Preprocessed text |
|---|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks | order delay hour updat thank |

Porter stemming reduces words to their root-like forms. For example, "delivered" becomes "deliv", "delayed" becomes "delay", and "disappointed" becomes "disappoint". This reduces some word-form variation in the ticket vocabulary.

### Porter stemming versus lemmatization

I compared Porter stemming with WordNet lemmatization using six words related to customer support tickets.

| Original word | Porter stem | WordNet lemma |
|---|---|---|
| delivered | deliv | deliver |
| delayed | delay | delay |
| running | run | run |
| better | better | good |
| disappointed | disappoint | disappoint |
| items | item | item |

Porter stemming removes or modifies word endings using rules. It is generally faster, but sometimes produces incomplete words such as "deliv".

Lemmatization uses vocabulary and grammatical information to produce meaningful dictionary forms. For example, "delivered" becomes "deliver", while "better" becomes "good" when treated as an adjective.

For this project, I selected Porter stemming because it is simple, fast and suitable for reducing word variations in a relatively small ticket classification dataset. However, lemmatization produces more readable word forms.

## TF-IDF logistic regression

```json
{
  "app_or_account": {
    "precision": 0.9333333333333333,
    "recall": 0.9333333333333333,
    "f1-score": 0.9333333333333333,
    "support": 30.0
  },
  "food_quality": {
    "precision": 1.0,
    "recall": 0.9666666666666667,
    "f1-score": 0.9830508474576272,
    "support": 30.0
  },
  "late_delivery": {
    "precision": 0.9354838709677419,
    "recall": 0.9666666666666667,
    "f1-score": 0.9508196721311475,
    "support": 30.0
  },
  "payment_failure": {
    "precision": 0.9375,
    "recall": 1.0,
    "f1-score": 0.967741935483871,
    "support": 30.0
  },
  "refund_status": {
    "precision": 0.9642857142857143,
    "recall": 0.9,
    "f1-score": 0.9310344827586207,
    "support": 30.0
  },
  "wrong_or_missing_item": {
    "precision": 0.9666666666666667,
    "recall": 0.9666666666666667,
    "f1-score": 0.9666666666666667,
    "support": 30.0
  },
  "accuracy": 0.9555555555555556,
  "macro avg": {
    "precision": 0.9562115975422426,
    "recall": 0.9555555555555556,
    "f1-score": 0.9554411563052111,
    "support": 180.0
  },
  "weighted avg": {
    "precision": 0.9562115975422428,
    "recall": 0.9555555555555556,
    "f1-score": 0.955441156305211,
    "support": 180.0
  }
}
```

## Category distribution

The dataset contains 900 tickets across six categories. Each category contains 150 tickets, representing 16.67% of the dataset. This gives a balanced class distribution.

| Category | Number of tickets | Percentage |
|---|---:|---:|
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| **Total** | **900** | **100%** |

## Bag-of-Words and TF-IDF representation

Both vectorizers use the same Porter-stemming preprocessing function and unigram tokenization for this comparison.

| Metric | Bag of Words | TF-IDF |
|---|---:|---:|
| Vocabulary size | 170 | 170 |
| Matrix shape | (900, 170) | (900, 170) |
| Non-zero entries | 5,921 | 5,921 |
| Sparsity | 96.1255% | 96.1255% |

Sparsity is calculated as:

Sparsity (%) = (1 - non-zero entries / total matrix entries) × 100

The matrices are sparse because most tickets contain only a small portion of the complete vocabulary. Bag of Words records token counts, whereas TF-IDF assigns weights based on how informative a term is across the document collection.

### Manual TF-IDF calculation

For the manual calculation, I selected Document 0 from the preprocessed ticket dataset.

Preprocessed document:

`promis refund come account disappoint`

The document contains five terms, and each term appears once.

Total number of documents = 900.

The formulas used are:

TF = Term frequency in the selected document / Total terms in the selected document

IDF = ln(Total number of documents / Number of documents containing the term)

TF-IDF = TF × IDF

For the term `come`:

- Term count = 1
- Document length = 5
- TF = 1/5 = 0.2
- Document frequency (DF) = 25
- IDF = ln(900/25) = 3.583519
- TF-IDF = 0.2 × 3.583519 = 0.716704

The same calculation was performed for all five terms.

| Term | TF | DF | IDF | TF-IDF |
|---|---:|---:|---:|---:|
| come | 0.2 | 25 | 3.583519 | 0.716704 |
| promis | 0.2 | 54 | 2.813411 | 0.562682 |
| account | 0.2 | 66 | 2.612274 | 0.522548 |
| disappoint | 0.2 | 71 | 2.539715 | 0.507943 |
| refund | 0.2 | 129 | 1.942582 | 0.388516 |

#### Top five terms

The terms ranked by TF-IDF score in Document 0 are:

1. come – 0.716704
2. promis – 0.562682
3. account – 0.522548
4. disappoint – 0.507943
5. refund – 0.388516

The word `come` receives the highest score because it appears in fewer documents than the other terms. The word `refund` appears in more documents, so its IDF and TF-IDF scores are lower.

### TF-IDF confusion matrix

Category order:
1. app_or_account
2. food_quality
3. late_delivery
4. payment_failure
5. refund_status
6. wrong_or_missing_item

| Actual / Predicted | App | Food | Late | Payment | Refund | Missing |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

### Error analysis

The TF-IDF classifier misclassified 10 out of 180 test tickets.

Five examples from the test set are shown below.

| Actual category | Predicted category | Ticket content and explanation |
|---|---|---|
| refund_status | wrong_or_missing_item | The customer cancelled an order and reported that the money had not returned, but also mentioned a wrong item and missing side. Multiple issue keywords caused confusion. |
| refund_status | payment_failure | The customer mentioned a processed refund that had not reached the bank, along with a declined transaction. Refund and payment terminology overlap. |
| refund_status | app_or_account | The refund complaint was combined with an app crash when opening the cart. The classifier picked up the app-related terms. |
| wrong_or_missing_item | late_delivery | The customer reported a missing cold coffee and a delayed delivery partner. Both issue categories were present. |
| food_quality | refund_status | The customer described cold, stale food and also mentioned an outstanding refund. Refund-related words influenced the prediction. |

These errors suggest that tickets containing multiple complaints are harder to classify using a single-label model. A possible improvement would be multi-label classification or a separate mechanism for identifying secondary issues.


## Sentence embedding MLP

The sentence embedding classifier uses the pretrained
`sentence-transformers/all-MiniLM-L6-v2` model to convert each
ticket into a 384-dimensional embedding.

The dataset contains 900 tickets. A stratified 80/20 split
was used with `random_state=42`, giving 720 training samples
and 180 test samples.

The neural network contains:
- Input layer: 384 features
- Hidden layer: 128 neurons with ReLU
- Dropout: 0.25
- Output layer: 6 classes
- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.01
- Weight decay: 0.0001
- Training epochs: 100

### Embedding configuration

| Setting | Value |
|---|---|
| Backend | MiniLM |
| Model | all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Training samples | 720 |
| Test samples | 180 |
| Epochs | 100 |
| Dropout | 0.25 |
| Weight decay | 0.0001 |

### Classification results

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9667 | 0.9667 | 0.9667 | 30 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 | 30 |
| **Macro average** | **0.9783** | **0.9778** | **0.9779** | **180** |

Accuracy: **0.9778 (97.78%)**

### Confusion matrix

Rows represent actual categories and columns represent predicted categories.

Category order:
1. app_or_account
2. food_quality
3. late_delivery
4. payment_failure
5. refund_status
6. wrong_or_missing_item

| Actual / Predicted | App | Food | Late | Payment | Refund | Missing |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

### Training loss

| Epoch | Training loss |
|---:|---:|
| 10 | 0.428141 |
| 20 | 0.100923 |
| 30 | 0.042092 |
| 40 | 0.023934 |
| 50 | 0.016079 |
| 60 | 0.011937 |
| 70 | 0.008871 |
| 80 | 0.010175 |
| 90 | 0.010461 |
| 100 | 0.010947 |

The loss decreased substantially during training. There was a small increase in the final epochs, but the model retained strong test performance.

The trained model was saved as `models/ticket_mlp_v1.pt`.

## Classifier comparison and selection

| Metric | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Accuracy | 95.56% | 97.78% |
| Macro-F1 | 0.9554 | 0.9779 |
| Test samples | 180 | 180 |

The MiniLM-based MLP achieved better results than the TF-IDF Logistic Regression model on the same stratified test split. Its macro-F1 score was 0.9779 compared with 0.9554 for TF-IDF.

Based on these results, MiniLM + MLP is selected as the preferred classifier for this experiment because it achieved better overall accuracy and balanced performance across the six categories. Further testing on unseen customer tickets would be necessary before production use.

## Required prediction test

The trained TF-IDF classifier was tested using the required sample ticket:

**Input:**

`my order has not arrived and it is late`

**Actual output:**

```text
('late_delivery', 0.8115731004511829)
```

The predicted category was `late_delivery`, with a confidence score of approximately 81.16%. This matches the expected category, so the required prediction test passed.
