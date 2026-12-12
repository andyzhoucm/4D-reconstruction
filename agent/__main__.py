import argparse
import os
from pathlib import Path
from .controller import Controller
from .tools import Live, Offline
from .data import prepare,read,write,demo,rgb,mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=["demo","prepare","run","check","select","rank"])
    p.add_argument("--config",default="agent/config.json")
    p.add_argument("--frames")
    p.add_argument("--reuse",help="previous rank output directory, with same target and inputs")
    p.add_argument("--video")
    p.add_argument("--masks")
    p.add_argument("--out")
    p.add_argument("--policy",choices=["rule","vlm"],default="rule")
    p.add_argument("--start",type=int)
    p.add_argument("--end",type=int)
    p.add_argument("--anchor-only",action="store_true")
    p.add_argument("--ablate",choices=["target","area","fit","rule"])
    args = p.parse_args()
    if args.reuse and args.command!="rank":
        p.error("--reuse only works with rank")
    if args.command != "check" and not args.out:
        p.error("--out must be a new directory")
    if args.command == "prepare":
        if not args.video or not args.masks:
            p.error("provide --video and --masks")
        prepare(args.video,args.masks,args.out)
        return
    cfg = read(args.config)
    if args.policy=="vlm" and not os.getenv("AGENT_MODEL"):
        p.error("set AGENT_MODEL")
    if args.ablate:
        cfg.update({"target":{"top_k":0},"area":{"area_only":True},
                    "fit":{"fit_only":True},"rule":{"rule_only":True}}[args.ablate])
    if args.start is not None:
        cfg["start"] = args.start
    if args.end is not None:
        cfg["end"] = args.end
    if args.command=="demo":
        cfg.update(objects=["blue","red"],seeds=[0],span=4)
        tools = Offline()
    else:
        if not args.frames:
            p.error("--frames is required")
        frames = read(args.frames)
        tools = Live(cfg) if args.command != "select" else None
        for frame in frames:
            frame["rgb"]=str(Path(frame["rgb"]).resolve())
            frame["masks"]={n:str(Path(v).resolve()) for n,v in frame["masks"].items()
                            if n in cfg["objects"]}
            size = rgb(frame["rgb"]).size
            if tools and list(size) != tools.template["image"]["size"]:
                raise ValueError("Update template image.size and intrinsics")
            for path in frame["masks"].values():
                if mask(path).shape != size[::-1]:
                    raise ValueError(f"Bad mask dimensions: {path}")
        required = [Path(cfg["pipeline"]), Path(cfg["sam_repo"])/"notebook/inference.py"]
        if args.command=="select" or args.reuse:
            required = []
        elif args.command!="rank" and not args.anchor_only:
            required.extend([Path(cfg["weights"]),Path(cfg["l4_repo"])/"core/models.py"])
        absent = [str(x) for x in required if not x.is_file()]
        if absent:
            raise FileNotFoundError(absent)
        if args.command=="check":
            print("Input files and upstream paths OK. GPU and API not invoked.")
            return
    out = Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    if args.command=="demo":
        frames = demo(out)
    write(out/"run.json",dict(config=cfg,arguments=vars(args),model=os.getenv("AGENT_MODEL")))
    agent = Controller(frames,cfg,out,tools,args.policy)
    summary = dict(synthetic=args.command=="demo",policy=args.policy,scope="anchor" if args.anchor_only else "sequence")
    try:
        if args.command in ("select","rank"):
            summary["scope"] = args.command
            result = {}
            cached = {}
            if args.reuse:
                previous = Path(args.reuse)
                metadata = read(previous/"run.json")
                if (read(previous/"summary.json")["status"]!="completed"
                        or metadata["arguments"]["command"]!="rank"
                        or metadata["config"].get("start",min(agent.frames))!=agent.start
                        or Path(metadata["arguments"]["frames"]).resolve()!=Path(args.frames).resolve()):
                    raise ValueError("Previous rank run must use the same frames and target")
                cached = read(previous/"selection.json")
                if set(cached)!=set(agent.names):
                    raise ValueError("Track mismatch")
            for name in agent.names:
                result[name] = (agent.references(agent.start,name) if args.command=="select"
                                else agent.candidates(agent.start,name,0,cached.get(name)))
                write(out/"selection.json",result)
        else:
            agent.run(args.anchor_only)
        summary["status"]="completed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        summary.update(counts=agent.counts,api_calls=agent.policy.calls,committed=list(agent.timeline))
        write(out/"summary.json",summary)
        print(summary)


if __name__=="__main__":
    main()
