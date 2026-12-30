"""Narrated with on-screen captions, silently. Use after scenes.py and panel.py."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import json, sys, os, subprocess

src = Path(sys.argv[1])
fontpath = os.getenv("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
bg = "#0A1827"
t = "#55E9CD"
gold = "#FFBE78"
muted = "#B6C8D8"
white = "#FBFCFE"


@lru_cache(None)
def font(n):
    return ImageFont.truetype(fontpath, n)


def page():
    global im, d
    im = Image.new("RGB", (1920, 1080), bg)
    d = ImageDraw.Draw(im)


def txt(x, y, s, sz=31, c=white, anchor="lm", b=0):
    d.text(
        (x, y), s, font=font(sz), fill=c, stroke_width=b, stroke_fill=c, anchor=anchor
    )


@lru_cache(64)
def pic(folder, step, w):
    with Image.open(src / folder / f"{step:03}.png") as f:
        return f.resize((w, w * 3 // 4), Image.Resampling.LANCZOS)


def title(s, tag):
    txt(69, 70, s, 50, white, b=1)
    txt(1852, 70, tag, 28, t, "rm")


def intro(k):
    page()
    title("一台机械臂试 3 次，另一台能直接用吗？", "ReLink    /    仿真实验    01")
    txt(72, 175, "Fetch  测量三个方向的响应", 35, t, b=1)
    im.paste(pic("fetch", k, 880), (72, 225))
    txt(
        72,
        946,
        [
            "初始位置",
            "第 1 次    沿 X 轴发指令",
            "第 2 次    沿 Y 轴发指令",
            "第 3 次    沿 Z 轴发指令",
        ][k],
        36,
        white,
        b=1,
    )
    txt(1040, 209, "指令经过同一个未知变换", 38, white, b=1)
    txt(1040, 282, "每试一次，填入一列估计值", 32, muted)
    for j, w in enumerate("XYZ"):
        x = 1175 + 240 * j
        txt(x, 414, w + " 指令", 31, t if j < k else muted, "mm")
        for i in range(3):
            if j >= k:
                val = "—"
            else:
                val = f"{cal['M'][i][j]:+.3f}"
            txt(x, 509 + 100 * i, val, 46, t if j == k - 1 else white, "mm")
    txt(1040, 859, "9 个数描述三维指令如何改变方向和幅度。", 32, white)
    txt(1040, 925, "原有抓取、投篮和装配程序保持不变。", 32, muted)
    txt(
        72, 1028, "第 1 组    数值显示到小数点后三位。实际控制使用完整精度。", 25, muted
    )
    return im


tasks = [
    "assembly-v3",
    "basketball-v3",
    "drawer-open-v3",
    "hammer-v3",
    "bin-picking-v3",
    "door-open-v3",
]
labels = ["套环装配", "投篮", "拉开抽屉", "锤钉", "从箱中取物", "开门"]


def demo(k):
    page()
    title("Sawyer 收到 9 个数，直接执行原有动作", "ReLink    /    仿真实验    02")
    for j, (name, stop) in enumerate(zip(tasks, steps)):
        x = 99 + 590 * (j % 3)
        y = 129 + 438 * (j // 3)
        z = min(k, stop)
        fr = z if z == stop else min(139, z)
        im.paste(pic(name, fr, 516), (x, y))
        txt(x, y + 411, labels[j], 29, white, b=1)
        state = "第 %d 步" % fr
        if z == stop:
            state += "    " + ("超时" if stop == 500 else "成功")
        txt(x + 516, y + 411, state, 26, gold if stop == 500 and z == stop else t, "rm")
    txt(
        99,
        1039,
        "同一组指令变换，六个独立任务。完成后定格，开门从第 139 步跳至第 500 步。",
        26,
        muted,
    )
    return im


def results(stats):
    page()
    title("换错这 9 个数，会怎样？", "ReLink    /    仿真实验    03")
    txt(
        71, 173, "12 套指令变换，每套测试 50 项已有技能。每个条件共 600 轮。", 34, muted
    )
    for j, (m, s) in enumerate(
        [
            ("nominal", "正常指令"),
            ("broken", "打乱后不校准"),
            ("shuffled", "给错另一套参数"),
            ("transfer", "用 Fetch 测得的参数"),
            ("oracle", "直接给出真实变换"),
        ]
    ):
        y = 312 + j * 127
        num = stats["hits"][m]
        c = [muted, gold, gold, t, muted][j]
        txt(76, y, s, 37, t if j == 3 else white, b=int(j == 3))
        d.rectangle((530, y - 18, 1510, y + 18), "#203448")
        d.rectangle((530, y - 18, 530 + 980 * num / 600, y + 18), c)
        txt(1824, y, f"{num} / 600", 44, c, "rm", 1)
    txt(
        72,
        955,
        "两台机械臂共用同一套线性指令变换。Sawyer 沿用 Meta-World 的 50 个任务脚本。",
        32,
        white,
    )
    txt(72, 1022, "本实验只检验校准参数能否共用，尚未上真机。", 29, muted)
    return im


def clip(stats):
    for k, n in enumerate([23, 33, 33, 56]):
        frame = intro(k)
        if k == 3:
            frame.save("media/probe.png")
        for _ in range(n):
            yield frame
    for k in list(range(1, 141, 2)) + [500]:
        frame = demo(k)
        if k == 500:
            frame.save("media/jobs.png")
        for _ in range(3 if k < 500 else 55):
            yield frame
    if stats:
        frame = results(stats)
        frame.save("media/comparison.png")
        for _ in range(120):
            yield frame


if __name__ == "__main__":
    cal = json.loads(Path("results/calibration.jsonl").read_text().splitlines()[0])
    rows = list(map(json.loads, open("results/bridge.jsonl")))
    steps = [
        next(
            r["steps"]
            for r in rows
            if r["id"] == 0 and r["mode"] == "transfer" and r["task"] == a
        )
        for a in tasks
    ]
    if sys.argv[2] == "preview":
        intro(3).save("media/probe.png")
        demo(500).save("media/jobs.png")
    else:
        from panel import verify_panels

        stats = verify_panels()
        pipe = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                "20",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                sys.argv[2],
            ],
            stdin=subprocess.PIPE,
        )
        for i, f in enumerate(clip(stats)):
            pipe.stdin.write(f.tobytes())
        pipe.stdin.close()
        assert pipe.wait() == 0
        print(i + 1)
