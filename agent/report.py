"""Produce one CSV row per run. Only score choices with supplied external labels."""
import argparse
import csv
import json
import sys
from pathlib import Path
from .data import read


def describe(root,labels):
    summary = read(root/"summary.json")
    cfg = read(root/"run.json")
    events = [json.loads(l) for l in (root/"history.jsonl").read_text(encoding="utf8").splitlines()]
    timeline = read(root/"timeline.json") if (root/"timeline.json").exists() else {}
    accepted = {v["path"] for v in timeline.values() if v["source"]=="L4GM"}
    ious, hits, decisions = [], [], []
    for event in events:
        if event["event"]=="observation" and event["tool"]=="l4gm":
            ious.extend(r["iou"] for r in event["result"]["frames"] if r["asset"] in accepted)
        if event["event"]=="decision" and "action" in event["response"]:
            decisions.append(event["response"]["action"])
    if summary["scope"] in ("select","rank") and summary["status"]=="completed":
        for obj,values in read(root/"selection.json").items():
            truth = labels.get(summary["scope"],{}).get(obj)
            if truth is not None:
                if summary["scope"]=="rank":
                    chosen = values[0]["id"]
                else:
                    chosen = values[1] if len(values)>1 else values[0]
                hits.append(chosen in truth)
    return dict(run=str(root),scope=summary["scope"],synthetic=summary["synthetic"],
                policy=summary["policy"],ablation=cfg["arguments"].get("ablate"),
                status=summary["status"],frames=len(timeline),api_calls=summary["api_calls"],
                sam_batches=summary["counts"]["sam"],candidates=summary["counts"].get("candidates",0),
                align=summary["counts"]["align"],l4gm=summary["counts"]["l4gm"],
                rollback=decisions.count("ROLLBACK"),reinitialize=decisions.count("RECONSTRUCT"),
                committed_l4_iou=sum(ious)/len(ious) if ious else None,
                labeled=len(hits),top1=sum(hits)/len(hits) if hits else None)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--labels")
    args = parser.parse_args()
    labels = read(args.labels) if args.labels else {}
    rows = [describe(p,labels) for p in args.runs]
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
