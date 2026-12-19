import argparse, hashlib, json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);a=p.parse_args();m=json.loads(a.manifest.read_text()); groups=[m["calibration"],m["holdout"]]; texts=[x["text"] for g in groups for x in g]; ids=[tuple(x["token_ids"]) for g in groups for x in g]
 assert len(texts)==len(set(texts)) and len(ids)==len(set(ids))
 assert all(x["sha256"]==hashlib.sha256(x["text"].encode()).hexdigest() for g in groups for x in g)
 for i,x in enumerate(texts):
  for y in texts[i+1:]: assert not (x.startswith(y) or y.startswith(x))
 for i,x in enumerate(ids):
  for y in ids[i+1:]: assert not (len(x)<=len(y) and x==y[:len(x)]) and not (len(y)<=len(x) and y==x[:len(y)])
 print(json.dumps({"status":"PASS","calibration":len(groups[0]),"holdout":len(groups[1]),"total":len(texts),"leakage":False}))
if __name__=="__main__":main()
