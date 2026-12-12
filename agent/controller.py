"""Finite, budgeted action space for a tracked video. All indices are absolute."""
import re
import time
import json
from .data import inspect, rgb, mask, write
from .policy import Policy


class Controller:
    def __init__(self, frames, cfg, out, tools, mode):
        self.frames = {f["id"]:f for f in frames}
        self.cfg, self.out, self.tools = cfg, out, tools
        self.start = cfg.get("start", min(self.frames))
        self.end = cfg.get("end", max(self.frames))
        if (len(self.frames) != len(frames) or self.start > self.end
                or any(i not in self.frames for i in range(self.start, self.end+1))):
            raise ValueError("Need contiguous unique frame IDs")
        self.names = cfg["objects"]
        if (not self.names or len(self.names) != len(set(self.names))
                or any(not re.fullmatch(r"[\w-]+", n) for n in self.names)):
            raise ValueError("Use unique simple object IDs")
        self.policy = Policy(mode, self.log, cfg.get("max_api_calls", 60))
        self.history, self.timeline = [], {}
        self.counts = {"sam":0, "align":0, "l4gm":0}
        self.begin = time.monotonic()

    def log(self, event, **data):
        row = dict(event=event, elapsed=round(time.monotonic()-self.begin, 3), **data)
        with (self.out/"history.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        print(event, data.get("response", data.get("tool", "")), flush=True)

    def tool(self, name, *args):
        if name=="sam":
            limit = self.cfg.get("max_candidates", 100)
            if self.counts.get("candidates",0)+len(args[-1]) > limit:
                raise RuntimeError("candidate budget exhausted")
            self.counts["candidates"] = self.counts.get("candidates",0)+len(args[-1])
        if self.counts[name] >= self.cfg["budget"][name]:
            raise RuntimeError(f"{name} budget exhausted")
        self.counts[name] += 1
        folder = self.out/f"{name}_{self.counts[name]:03}"
        folder.mkdir()
        self.log("call", tool=name, folder=folder.name)
        result = getattr(self.tools, name)(folder, *args)
        write(folder/"tool_result.json", result)
        self.log("observation", tool=name, result=result)
        return result

    def references(self, t, n, widen=False):
        target = self.frames[t]
        query = inspect(target, n)
        radius = self.cfg.get("radius", 24)*(2 if widen else 1)
        sizes = {i:int(mask(f["masks"][n]).sum()) for i,f in self.frames.items()
                 if abs(i-t) <= radius and n in f["masks"]}
        if self.cfg.get("top_k", 2) == 0:
            return [t]
        pool = sorted(i for i,v in sizes.items() if v and i != t)
        if not pool:
            self.log("target_only", object=n, frame=t)
            return [t]

        if self.cfg.get("area_only"):
            return [t]+sorted(pool,key=lambda i:-sizes[i])[:self.cfg["top_k"]]

        def search(indices):
            options = [str(i) for i in sorted(set(indices))]
            order = sorted(options, key=lambda k:(-sizes[int(k)],abs(int(k)-t)))
            ranking = self.policy.ask(
                "Rank reference frames by identity, articulation/shape agreement, visibility and "
                "sharpness. Exclude uncertain or incompatible states, even if clearer. [] is allowed.",
                dict(target=t, object=n, layout="full image | masked object crop"),
                [("target",query)]+[(k,inspect(self.frames[int(k)], n)) for k in options],
                options, order, True)
            return [int(k) for k in ranking]

        stride = max(1, (len(pool)+7)//8)
        ranked = search(pool[::stride])
        if ranked and stride > 1:
            nearby = sorted(pool, key=lambda i:min(abs(i-r) for r in ranked[:2]))[:8]
            ranked = search(nearby)
        return [t]+ranked[:self.cfg.get("top_k", 2)]

    def candidates(self, t, n, retry, cached=None):
        sources = self.references(t, n, retry) if cached is None else sorted({c["source"] for c in cached})
        seeds = self.cfg.get("seeds", [0])
        jobs = [(i,s+retry*10007) for i in sources for s in seeds]
        if not jobs:
            raise ValueError("Provide at least one seed")
        items = self.tool("sam", self.frames[t], n, [(self.frames[i],s) for i,s in jobs]) if cached is None else cached
        if not items:
            raise RuntimeError(f"No candidates for {n}")
        items = sorted(items,key=lambda c:c["id"])
        options = {str(j):c for j,c in enumerate(items)}
        scores = {j:c["quality"] for j,c in options.items()}
        order = sorted(options, key=scores.get, reverse=True)
        ranks = order if self.cfg.get("fit_only") else self.policy.ask(
            "Rank ALL candidates best first by target state, multiview plausibility, completeness "
            "and geometric fit. Images after the target are candidate views. Report observable defects.",
            dict(object=n, target=t, fit_scores=scores, references=sources),
            [("target",inspect(self.frames[t],n))]+[(j,rgb(c["views"])) for j,c in options.items()],
            options, order, True)
        if set(ranks) != set(options):
            raise ValueError("Incomplete candidate ranking")
        weight = self.cfg.get("semantic_weight", .5)
        combined = {j:(1-weight)*scores[j]+weight*(1-ranks.index(j)/max(1,len(ranks)-1))
                    for j in options}
        result = [dict(options[j], score=combined[j]) for j in sorted(options,key=combined.get,reverse=True)]
        self.log("ranking", target=t, object=n, order=[c["id"] for c in result])
        return result

    def anchor(self, t):
        pool = {n:self.candidates(t,n,0) for n in self.names}
        choice = {n:0 for n in pool}
        retry = {n:0 for n in pool}
        seen = set()
        variant = 0
        for _ in range(self.cfg.get("max_align_attempts", 3)):
            current = {n:pool[n][j] for n,j in choice.items()}
            key = tuple(c["id"] for c in current.values())
            seen.add((key,variant))
            result = self.tool("align", self.frames[t], current, variant)
            if result["accepted"]:
                return result
            actions = {}
            for n in self.names:
                for j,c in enumerate(pool[n]):
                    new = tuple(c["id"] if a==n else current[a]["id"] for a in self.names)
                    if (new,0) not in seen:
                        actions["REPLACE:"+n] = (n,j)
                        break
            if (key,1) not in seen:
                actions["REALIGN"] = None
            if self.counts["sam"] < self.cfg["budget"]["sam"]:
                actions.update({"RECONSTRUCT:"+n:None for n in self.names if not retry[n]})
            if not actions or _+1 >= self.cfg.get("max_align_attempts",3):
                break
            action = self.policy.ask(
                "Choose a recovery tool. REALIGN is a pose retry. REPLACE uses a ranked alternative. "
                "RECONSTRUCT searches a wider window with new seeds. IDs after colon are objects.",
                dict(target=t, diagnostics=result, previous=self.history[-3:]),
                [("target",rgb(self.frames[t]["rgb"]))]+[(n,rgb(c["views"])) for n,c in current.items()],
                actions, next(iter(actions)))
            self.history.append([t,action])
            variant = int(action=="REALIGN")
            if action.startswith("REPLACE:"):
                n,j = actions[action]
                choice[n] = j
            if action.startswith("RECONSTRUCT:"):
                n = action.split(":")[1]
                retry[n] += 1
                pool[n] = self.candidates(t,n,retry[n])
                choice[n] = 0
        raise RuntimeError(f"No accepted composition at frame {t}")

    def commit(self, i, path, source):
        self.timeline[i] = {"path":path, "source":source}
        write(self.out/"timeline.json", self.timeline)

    def run(self, anchors_only=False):
        i = self.start
        scene = self.anchor(i)
        self.commit(i, scene["asset"], "SAM3D")
        span = self.cfg.get("span", 15)
        if not 1 <= span <= 15:
            raise ValueError("span must be 1..15")
        length = span
        while i < self.end and not anchors_only:
            end = min(self.end,i+length)
            segment = [self.frames[j] for j in range(i,end+1)]
            proposal = self.tool("l4gm", segment, self.timeline[i]["path"])
            rows = proposal["frames"]
            if [r["id"] for r in rows] != list(range(i+1,end+1)):
                raise ValueError("Incomplete propagation")
            gate = self.cfg["min_iou"]
            first_bad = next((r["id"] for r in rows if not gate <= r["iou"] <= 1),None)
            actions = [] if first_bad else ["CONTINUE"]
            if end-i > 1:
                actions.append("ROLLBACK")
            actions.append("RECONSTRUCT")
            weakest = min(rows,key=lambda r:r["iou"])
            decision = actions[0] if self.cfg.get("rule_only") else self.policy.ask(
                "Review the proposed segment. CONTINUE commits all frames. ROLLBACK discards it and "
                "retries a shorter segment. RECONSTRUCT discards it and invokes SAM3D on the next "
                "frame. Check drift and identity, not just IoU. Prefer low cost when reliable.",
                dict(start=i,end=end,first_bad=first_bad,history=self.history[-4:],
                     iou=[round(r["iou"],4) for r in rows],costs=self.counts),
                [(str(r["id"])+" observed | predicted",rgb(r["comparison"]))
                 for r in rows if r["id"] in (i+1,weakest["id"],end)],
                actions, actions[0])
            self.history.append([i,end,decision])
            if decision=="ROLLBACK":
                length = max(1,(end-i)//2)
                if first_bad is not None:
                    length = max(1,first_bad-i-1)
                continue
            if decision=="RECONSTRUCT":
                scene = self.anchor(i+1)
                self.commit(i+1,scene["asset"],"SAM3D")
                i += 1
            else:
                for row in rows:
                    self.commit(row["id"],row["asset"],"L4GM")
                i = end
            length = span
        return self.timeline
