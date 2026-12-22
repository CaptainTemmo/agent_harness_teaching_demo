"""Text-to-pixel grounding and a closed-loop computer-use task on a private canvas."""
import random
import re

from registry import lesson
import graph_lab


# 3x5 public font. Each cell becomes 2x2 pixels. Plate backgrounds and ink are distinct.
FONT = ("111101101101111", "010110010010111", "111001111100111", "111001111001111",
        "101101111001001", "111100111001111", "111100111101111", "111001001001001",
        "111101111101111", "111101111001111")


def draw(labels, occlude=None):
    canvas = [["0"] * 120 for _ in range(72)]
    top = 4 if len(labels) > 1 else 28
    for i, code in enumerate(labels):
        y = top + 24 * i
        for j in range(y, y+16):
            canvas[j][6:114] = ["1"] * 108
        for d, digit in enumerate(code):
            if occlude == code and d == 2:
                continue
            for cell, bit in enumerate(FONT[int(digit)]):
                row, col = divmod(cell, 3)
                left = 49 + 8*d + 2*col
                if bit == "1":
                    for dy in (0, 1):
                        canvas[y+3+2*row+dy][left:left+2] = ["2", "2"]
    return ["".join(row) for row in canvas]


def read_digit(frame, x, y):
    # Majority of a 2x2 block tolerates one bad pixel. Reject invalid or tied cells.
    features = []
    for j in range(5):
        for i in range(3):
            votes = sum(frame[y+2*j+dy][x+2*i+dx] == "2" for dx in range(2) for dy in range(2))
            if votes == 2:
                return "?"
            features.append("1" if votes >= 3 else "0")
    template = "".join(features)
    return str(FONT.index(template)) if template in FONT else "?"


def validate_observation(instruction, frame):
    if not isinstance(instruction, str):
        raise ValueError("识别指令必须是文本")
    match = re.fullmatch(r"(打开|核对) RB-([0-9]{3})", instruction)
    if not match or not isinstance(frame, list) or len(frame) != 72 or any(
            not isinstance(row, str) or not re.fullmatch("[012]{120}", row) for row in frame):
        raise ValueError("仅支持「打开 RB-三位编号」或「核对 RB-三位编号」及 120×72 三色像素")
    return match[1] == "核对", match[2]


def locate(instruction, frame, reader=read_digit):
    """Observation interface: only the instruction and quantized image, no hit boxes or DOM."""
    verify, target = validate_observation(instruction, frame)
    # Connected foreground bands are the controls. Their positions come from the image.
    controls = []
    top = None
    for y, row in enumerate(frame + ["0"*120]):
        if row.strip("0"):
            if top is None:
                top = y
        elif top is not None:
            left = min(len(s)-len(s.lstrip("0")) for s in frame[top:y])
            right = max(len(s.rstrip("0")) for s in frame[top:y])
            if (y-top != 16 or right-left < 26 or any(
                    "0" in s[left:right] for s in frame[top:y])):
                return {"action": "stop", "reason": "画面裁切或控件变形", "controls": []}
            cx, cy = (left+right)//2, (top+y)//2
            code = "".join(reader(frame, cx-11+8*k, cy-5) for k in range(3))
            controls.append({"code": code, "x": cx, "y": cy})
            top = None
    candidates = [r for r in controls if r["code"] == target]
    if len(candidates) != 1 or any("?" in r["code"] for r in controls):
        return {"action": "stop", "reason": "目标缺失、重复或数字被遮挡", "controls": controls}
    if len(controls) != (1 if verify else 3):
        return {"action": "stop", "reason": "界面阶段不匹配", "controls": controls}
    return {"action": "done" if verify else "click", **candidates[0], "controls": controls}


def hit_test(layout, x, y):
    if not 6 <= x < 114:
        return None
    return next((label for i, label in enumerate(layout) if 4+24*i <= y < 20+24*i), None)


@lesson(
    "computer-use", "advanced", "多模态 Agent 操作与复核", "Computer Use · Visual Grounding · Closed Loop",
    "用自然语言指令和三色画布像素找到手册。图检索给出目标，视觉策略定位坐标，执行器点击后重新观察详情页。"
    "只操作实验中的虚拟控制台，页面「综合实战」还能读取浏览器画布执行点击。",
    "为什么识别了正确编号还会点错？怎样判断任务已完成？",
    "观察和点击之间可能发生排序变化。动作绑定观察帧，过期时重新定位，限制尝试次数。"
    "最后检查新的像素和阶段，不能把成功发出点击当作成功。应用于真实桌面时还要限制权限和操作范围。",
    "先用 graph_search 确定唯一手册。draw 产生像素，locate 没有接收控件名或 DOM，只能从图像找行并读数字。"
    "设置 fault 为 reorder、occluded、duplicate 或 wrong_detail，对照重试、拒绝与验收失败。"
    "默认使用确定性的字模识别。命令行 vision_train.py 可以训练小型图文双编码器替换 read_digit。",
    {"order": "ord-801", "seed": 17, "fault": "reorder"},
    check=lambda r: r["status"] == "done" and r["clicks"] == 1 and r["replans"] == 1
    and r["opened"] == r["target"] == "RB-105" and r["trace"][-1]["action"] == "done",
)
def computer_use(order, seed, fault, *, reader=read_digit):
    if (not re.fullmatch("ord-[0-9]{3}", order) or type(seed) is not int or not 0 <= seed < 2**32
            or fault not in ("none", "reorder", "occluded", "duplicate", "wrong_detail")):
        raise ValueError("订单格式 ord-801，种子为无符号 32 位整数，故障为 none/reorder/occluded/duplicate/wrong_detail")
    graph = graph_lab.graph_search(order, graph_lab.DOCUMENTS, 3, "local")
    target = graph["target"]
    result = {"status": "stopped", "target": target, "opened": None, "clicks": 0, "replans": 0,
              "evidence": graph["answer"], "trace": []}
    if not target:
        return result
    code = target[3:]
    layout = ["105", "207", "309"]
    random.Random(seed).shuffle(layout)
    if fault == "duplicate":
        layout[(layout.index(code)+1) % 3] = code
    for step in range(2):
        image = draw(layout, code if fault == "occluded" else None)
        action = locate("打开 " + target, image, reader)
        result["trace"].append(action)
        if action["action"] != "click":
            return result
        if fault == "reorder" and not step:
            layout = layout[1:] + layout[:1]
        if image != draw(layout):
            result["replans"] += 1
            action["action"] = "stale"
            continue
        selected = hit_test(layout, action["x"], action["y"])
        if selected is None:
            return result
        result["clicks"] += 1
        detail = layout[(layout.index(selected)+1) % 3] if fault == "wrong_detail" else selected
        result["opened"] = "RB-" + detail
        check = locate("核对 " + target, draw([detail]), reader)
        result["trace"].append(check)
        if check["action"] == "done" and detail == code:
            result["status"] = "done"
        return result
    return result
