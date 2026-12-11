from .text import train_ticket_model, train_embedding_mlp
from sklearn.metrics import classification_report,confusion_matrix
import json
if __name__=="__main__":
    model,(x,y)=train_ticket_model(); pred=model.predict(x)
    rep=classification_report(y,pred,output_dict=True,zero_division=0)
    mlp=train_embedding_mlp(epochs=100)
    with open("docs/text_report.md","w") as f:
        f.write("# Ticket text report\n\n## TF-IDF logistic regression\n\n```json\n"+json.dumps(rep,indent=2)+"\n```\n\n## Sentence embedding MLP\n\n```json\n"+json.dumps(mlp,indent=2)+"\n```\n")
    print("Ticket models trained",rep["macro avg"],mlp["report"]["macro avg"])
