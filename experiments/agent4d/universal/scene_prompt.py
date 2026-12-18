"""One short scene description and one ordered object list for each visual task."""

from pathlib import Path
import json


def brief(d, targets=None, extra=None):
    d = Path(d)
    p = d / "intent.txt"
    scene = p.read_text().strip() if p.exists() else ""
    if extra and extra.get("scene"):
        scene = extra["scene"].strip()
    if not targets and (d / "targets.json").exists():
        targets = json.loads((d / "targets.json").read_text())
    if not targets and (d / "subject.json").exists():
        targets = json.loads((d / "subject.json").read_text())["subject"]
    if isinstance(targets, str):
        targets = [targets]
    if not scene:
        scene = "请结合原片多个时刻判断主体的动作、朝向和遮挡。"
    message = "视频内容：" + scene + "\n"
    if targets:
        message += (
            "建模对象（按索引顺序）："
            + "；".join(f"{j}. {v}" for j, v in enumerate(targets))
            + "。只建模清单中的主体及其一体部件。\n"
        )
    return message
