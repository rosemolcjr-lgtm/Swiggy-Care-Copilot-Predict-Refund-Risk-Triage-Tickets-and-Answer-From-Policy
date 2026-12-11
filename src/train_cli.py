from .train import train_models
import json
if __name__=="__main__":
    r=train_models()
    with open("docs/modelling_report.md","w") as f: f.write("# Modelling report\n\n```json\n"+json.dumps(r,indent=2)+"\n```\n")
    print(json.dumps(r,indent=2))
