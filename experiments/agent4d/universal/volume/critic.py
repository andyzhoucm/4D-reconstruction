"""Cache validated tool selections by prompt and image bytes."""

from measure import *
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import hashlib, fcntl, traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common01"))
from policy import Policy


def save(p, r):
    f = p.with_suffix(".tmp")
    f.write_text(json.dumps(r, ensure_ascii=False, indent=2))
    f.replace(p)


def query(root, tag, prompt, images, valid):
    h = hashlib.sha256(prompt.encode())
    for img in images:
        h.update(img.tobytes())
    job = root / "critics" / h.hexdigest()
    job.mkdir(exist_ok=True, parents=True)
    with open(job / "lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = job / "answer.json"
        if result.exists():
            decision = read(result)
            if isinstance(decision, dict) and valid(decision):
                return decision

        def unwrap(q):
            if isinstance(q, str):
                q = json.loads(
                    q.strip()
                    .removeprefix("```json")
                    .removeprefix("```")
                    .removesuffix("```")
                )
            if (
                isinstance(q, list)
                and q
                and all(isinstance(z, dict) and "issue" in z for z in q)
            ):
                q = dict(
                    objects=q,
                    verdict="repair"
                    if any(z.get("issue") not in ["none", "uncertain"] for z in q)
                    else "uncertain",
                    parsed="object_list",
                )
            if (
                isinstance(q, list)
                and q
                and all(isinstance(z, dict) and "action" in z for z in q)
            ):
                q = dict(actions=q, parsed="action_list")
            if isinstance(q, list) and len(q) == 5 and tag == "permutation":
                q = dict(
                    votes=[
                        x.get("winner", x.get("vote", x.get("choice", "")))
                        if isinstance(x, dict)
                        else x
                        for x in q
                    ]
                )
            if (
                tag == "blind"
                and isinstance(q, list)
                and q
                and all(isinstance(z, dict) and "winner" in z for z in q)
            ):
                votes = [r["winner"] for r in q]
                q = dict(
                    winner=max(("A", "B"), key=votes.count)
                    if abs(votes.count("A") - votes.count("B")) >= 2
                    else "tie",
                    acceptable=False,
                    per_item=q,
                )
            while isinstance(q, list) and len(q) == 1:
                q = q[0]
            if isinstance(q, list) and q and isinstance(q[0], dict) and "root" in q[0]:
                q = dict(q[0], objects=q)
            if isinstance(q, dict) and valid(q):
                return q

        log = job / "decisions.jsonl"
        if not log.exists() and os.environ.get("AGENT4D_OFFLINE") != "1":
            try:
                Policy(job, 1).ask(tag, prompt, images, valid)
            except Exception as e:
                print(tag, type(e).__name__, flush=True)
        if log.exists():
            for line in log.read_text().splitlines()[::-1]:
                try:
                    q = unwrap(json.loads(line)["reply"])
                    if q:
                        save(result, q)
                        return q
                except (ValueError, TypeError, KeyError):
                    pass
        raise ValueError(
            "no valid visual decision, retained for inspection: " + str(job)
        )


def crop(im, box, w=250):
    x, y, b, h = box
    s = max(10, round(max(b, h) * 1.27))
    return cv2.resize(
        cv2.getRectSubPix(im, (s, s), (x + b * 0.5, y + h * 0.5)),
        (w, w),
        interpolation=cv2.INTER_AREA if s >= w else cv2.INTER_CUBIC,
    )


def grid(ims, ncol):
    return Image.fromarray(
        np.vstack([np.hstack(ims[i : i + ncol]) for i in range(0, len(ims), ncol)])[
            :, :, ::-1
        ]
    )
