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
    import pandas as pd
    df=pd.read_csv("data/raw/tickets.csv")
    X_train,X_test,y_train,y_test=__import__("sklearn.model_selection",fromlist=["train_test_split"]).train_test_split(
        df.ticket_text,df.category,test_size=.2,random_state=42,stratify=df.category)
    pipe=Pipeline([("tfidf",TfidfVectorizer(preprocessor=preprocess,ngram_range=(1,2),min_df=1)),
                   ("clf",LogisticRegression(max_iter=2000,C=8,class_weight="balanced"))])
    pipe.fit(X_train,y_train); joblib.dump(pipe,"models/ticket_tfidf_v1.pkl")
    return pipe,(X_test,y_test)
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
    """Train a compact 384-input PyTorch ticket classifier with dropout regularisation."""
    import pandas as pd, numpy as np, torch
    from torch import nn
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix
    from .embeddings import Embedder
    df=pd.read_csv("data/raw/tickets.csv")
    labels=LabelEncoder(); y=labels.fit_transform(df.category)
    embedder=Embedder()
    X=embedder.encode([clean_text(t) for t in df.ticket_text])
    assert X.shape[1]==384
    idx_train,idx_test=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    class Net(nn.Module):
        def __init__(self,n):
            super().__init__(); self.layers=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,n))
        def forward(self,x): return self.layers(x)
    model=Net(len(labels.classes_)); opt=torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss(); xt=torch.tensor(X[idx_train],dtype=torch.float32); yt=torch.tensor(y[idx_train],dtype=torch.long)
    losses=[]
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad(); logits=model(xt); loss=loss_fn(logits,yt); loss.backward(); opt.step()
        if epoch%10==0: losses.append({"epoch":epoch,"loss":float(loss.item())})
    model.eval()
    with torch.no_grad(): pred=model(torch.tensor(X[idx_test],dtype=torch.float32)).argmax(1).numpy()
    report=classification_report(y[idx_test],pred,target_names=labels.classes_,output_dict=True,zero_division=0)
    torch.save({"state_dict":model.state_dict(),"classes":labels.classes_.tolist()},"models/ticket_mlp_v1.pt")
    return {"report":report,"confusion_matrix":confusion_matrix(y[idx_test],pred).tolist(),"losses":losses,
            "embedding_backend":embedder.backend,"embedding_dimension":int(X.shape[1]),
            "learning_rate":float(learning_rate),"epochs":int(epochs),"regularization":"dropout=0.25 and weight_decay=1e-4"}
