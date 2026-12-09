"""Run research stages locally; never deploy or place orders."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--as-of",required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    history=a.history.resolve()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    labels=out/"labels"
    if labels.exists() or (out/"predictions.csv").exists():
        p.error("Use a fresh output directory to prevent stale results")
    status={"as_of":a.as_of,"stages":[],"status":"running"}
    def save():
        tmp=out/"status.tmp"
        tmp.write_text(json.dumps(status,indent=2),encoding="utf-8")
        tmp.replace(out/"status.json")
    save()
    steps=[
      ("labels","research_multi_horizon.py",["--history",str(history),"--out",str(labels)]),
      ("walkforward","research_walkforward.py",["--labels",str(labels),"--out",str(out/"predictions.csv"),"--as-of",a.as_of]),
      ("portfolio","research_path_replay.py",["--predictions",str(out/"predictions.csv"),"--history",str(history),"--out",str(out/"portfolio.json")])]
    for name,script,args in steps:
        stage={"name":name,"started":datetime.now(timezone.utc).isoformat(),"status":"running"}
        status["stages"].append(stage); save()
        try:
            with (out/(name+".log")).open("w",encoding="utf-8") as log:
                subprocess.run([sys.executable,str(root/script),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
        except Exception as exc:
            stage.update(status="failed",error=str(exc)); status["status"]="failed"; save(); raise
        stage["status"]="completed"; save()
    status["status"]="completed"; save()
if __name__=="__main__": main()
