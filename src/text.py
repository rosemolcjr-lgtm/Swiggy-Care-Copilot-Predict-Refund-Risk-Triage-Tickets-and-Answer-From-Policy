import os
import re, string, joblib
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

URL=re.compile(r"https?://\S+|www\.\S+",re.I)
ORDER=re.compile(r"order\s*#?\s*ord\d{6}",re.I)
MENTION=re.compile(r"@\w+")
HASHTAG=re.compile(r"#\w+")
def clean_text(s):
    s=str(s).lower()
    s=URL.sub(" ",s); s=ORDER.sub(" ",s); s=MENTION.sub(" ",s); s=HASHTAG.sub(" ",s)
    s=re.sub(r"[^a-z\s]"," ",s)
    return " ".join(s.split())
def preprocess(s):
    from nltk.stem import PorterStemmer
    stemmer=PorterStemmer()
    return " ".join(stemmer.stem(w) for w in clean_text(s).split() if w not in ENGLISH_STOP_WORDS)


def train_ticket_model():
    """Train and evaluate the TF-IDF ticket classifier."""

    import json
    import pandas as pd

    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        classification_report,
        confusion_matrix
    )

    # 1. Load ticket dataset
    df = pd.read_csv("data/raw/tickets.csv")

    # 2. Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        df["ticket_text"],
        df["category"],
        test_size=0.20,
        random_state=42,
        stratify=df["category"]
    )

    # 3. Build TF-IDF and Logistic Regression pipeline
    pipe = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=preprocess,
                ngram_range=(1, 2),
                min_df=1
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=2000,
                C=8,
                class_weight="balanced"
            )
        )
    ])

    # 4. Train model
    pipe.fit(X_train, y_train)

    # 5. Predict test tickets
    predictions = pipe.predict(X_test)

    # 6. Classification report
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    # 7. Confusion matrix
    class_names = sorted(y_test.unique())

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=class_names
    )

    # 8. Find actual misclassified tickets
    comparison = pd.DataFrame({
        "ticket_text": X_test.values,
        "actual_category": y_test.values,
        "predicted_category": predictions
    })

    errors = comparison[
        comparison["actual_category"] !=
        comparison["predicted_category"]
    ]

    misclassified = errors.head(5).to_dict(
        orient="records"
    )

    # 9. Save model and diagnostics
    Path("models").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("docs").mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        pipe,
        "models/ticket_tfidf_v1.pkl"
    )

    diagnostics = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_order": class_names,
        "test_samples": int(len(y_test)),
        "total_misclassified": int(len(errors)),
        "five_misclassified_tickets": misclassified
    }

    with open(
        "docs/tfidf_diagnostics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            diagnostics,
            file,
            indent=2,
            ensure_ascii=False
        )

    # 10. Display results
    print("\nTF-IDF classification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nTF-IDF confusion matrix:")
    print(cm)

    print("\nFive actual misclassified tickets:")
    for item in misclassified:
        print("\nTicket:", item["ticket_text"])
        print("Actual:", item["actual_category"])
        print("Predicted:", item["predicted_category"])

    print("\nDiagnostics saved to docs/tfidf_diagnostics.json")

    # Preserve the original return structure
    return pipe, (X_test, y_test)

def classify_ticket(text):
    path=Path("models/ticket_tfidf_v1.pkl")
    if not path.exists(): train_ticket_model()
    model=joblib.load(path)
    p=model.predict_proba([text])[0]; i=p.argmax()
    return str(model.classes_[i]),float(p[i])
def tfidf_manual(corpus,doc_index,term):
    docs=[preprocess(x).split() for x in corpus]
    total=len(docs); words=docs[doc_index]
    tf=words.count(term.lower())/max(len(words),1)
    df=sum(term.lower() in set(d) for d in docs)
    import math
    return tf*math.log(total/max(df,1))


def train_embedding_mlp(epochs=100, learning_rate=0.01):
    """Train a PyTorch ticket classifier using MiniLM embeddings."""

    import os
    import pandas as pd
    import numpy as np
    import torch

    from torch import nn
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix
    from .embeddings import Embedder

    # 1. Require the assignment's MiniLM embedding model
    os.environ["SWIGGY_EMBEDDING_BACKEND"] = "minilm"

    # 2. Load ticket data
    df = pd.read_csv("data/raw/tickets.csv")

    labels = LabelEncoder()
    y = labels.fit_transform(df["category"])

    # 3. Generate MiniLM embeddings
    embedder = Embedder()
    X = embedder.encode([clean_text(t) for t in df["ticket_text"]])

    if embedder.backend != "minilm":
        raise RuntimeError("Assignment requires all-MiniLM-L6-v2")

    assert X.shape[1] == 384

    print("Embedding backend:", embedder.backend)
    print("Embedding model: all-MiniLM-L6-v2")
    print("Embedding shape:", X.shape)

    # 4. Stratified train-test split
    idx_train, idx_test = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 5. Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(1)

    # 6. Define neural network
    class Net(nn.Module):
        def __init__(self, n_classes):
            super().__init__()

            self.layers = nn.Sequential(
                nn.Linear(384, 128),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(128, n_classes)
            )

        def forward(self, x):
            return self.layers(x)

    model = Net(len(labels.classes_))

    # 7. Define loss and optimizer
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )

    # 8. Prepare training tensors
    X_train = torch.tensor(
        X[idx_train],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        y[idx_train],
        dtype=torch.long
    )

    X_test = torch.tensor(
        X[idx_test],
        dtype=torch.float32
    )

    losses = []

    # 9. Train the model
    for epoch in range(1, epochs + 1):

        model.train()
        optimizer.zero_grad()

        logits = model(X_train)
        loss = loss_fn(logits, y_train)

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            losses.append({
                "epoch": epoch,
                "loss": float(loss.item())
            })

            print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.6f}")

    # 10. Evaluate the model
    model.eval()

    with torch.no_grad():
        predictions = model(X_test).argmax(dim=1).numpy()

    y_test = y[idx_test]

    # 11. Generate evaluation metrics
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(labels.classes_)),
        target_names=labels.classes_,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(labels.classes_))
    )

    # 12. Save the trained model
    Path("models").mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": labels.classes_.tolist(),
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384
        },
        "models/ticket_mlp_v1.pt"
    )

    # 13. Return actual results
    return {
        "report": report,
        "confusion_matrix": cm.tolist(),
        "losses": losses,
        "embedding_backend": embedder.backend,
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dimension": int(X.shape[1]),
        "learning_rate": float(learning_rate),
        "epochs": int(epochs),
        "regularization": "Dropout=0.25 and weight_decay=1e-4"
    }
