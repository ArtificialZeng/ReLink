"""Side-by-side replays of logged trials. Rendered via capture.py, no extra rollouts."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import os, sys, json, subprocess

frames = Path(sys.argv[1])
fontpath = os.getenv("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")


@lru_cache(None)
def font(n):
    return ImageFont.truetype(fontpath, n)


white = "#F0F6FD"
teal = "#48E9C0"
left = "#FFC282"
gray = "#ACC1D1"
back = "#0B1929"


def shot(name, label, topic, desc, times, repeat, snap):
    folders = [frames / name / k for k in ["broken", "relink"]]
    traces = [json.loads((d / "trace.json").read_text()) for d in folders]
    for idx, t in enumerate(times):
        canvas = Image.new("RGB", (1600, 900), back)
        dr = ImageDraw.Draw(canvas)

        def txt(x, y, s, n, c=white, anchor="lm", bold=0):
            dr.text(
                (x, y),
                s,
                fill=c,
                anchor=anchor,
                font=font(n),
                stroke_width=bold,
                stroke_fill=c,
            )

        txt(48, 52, topic, 40, bold=1)
        txt(1553, 42, "ReLink    /    " + label, 26, gray, "rm")
        txt(1553, 80, "ArtificialZeng     仿真回放     变速播放", 20, gray, "rm")
        for j, (folder, trace) in enumerate(zip(folders, traces)):
            x = 48 + 768 * j
            k = min(t, len(trace) - 1)
            r = trace[k]
            color = [left, teal][j]
            txt(
                x,
                123,
                ["原策略    /    无校准", "同一策略    /    加上自校准"][j],
                28,
                color,
                bold=1,
            )
            txt(x + 736, 123, "第 %d 步" % (k + 1), 24, gray, "rm")
            dr.rectangle((x, 155, x + 735, 159), fill=color)
            pic = Image.open(folder / f"{k:03}.png")
            if name == "push":
                dr.rectangle((x, 160, x + 735, 711), fill="#203146")
                canvas.paste(pic, (x + 112, 180))
            else:
                canvas.paste(pic, (x, 160))
            details = (
                "目标覆盖率  %.1f%%" % (100 * r["score"])
                if name == "push"
                else (
                    "距离目标  %.1f 厘米" % (100 * r["score"])
                    if name in ("fetch", "miss")
                    else ("校准中" if j == 1 and t < 187 else "执行装配动作")
                )
            )
            txt(x, 751, details, 26)
            status = (
                ("通过" if r["ok"] else "未通过")
                if k == len(trace) - 1
                else (
                    "完成校准  %d 次" % r["fits"] if j == 1 and r["fits"] else "进行中"
                )
            )
            if k == len(trace) - 1 and t > k:
                status += "（定格）"
            txt(x + 736, 751, status, 26, color, "rm")
            dr.rectangle((x, 786, x + 735, 790), fill="#2F4559")
            denom = {"assembly": 500, "push": 300}.get(name, 50)
            dr.rectangle((x, 786, x + 735 * (k + 1) / denom, 790), fill=color)
        txt(48, 846, desc, 26, white)
        txt(1552, 846, "同一初态   /   同一指令映射变化", 22, gray, "rm")
        if idx == snap:
            canvas.save("media/" + name + ".png")
        for _ in range(repeat):
            yield canvas
    for _ in range(26):
        yield canvas


def all_frames():
    yield from shot(
        "fetch",
        "Fetch    91001",
        "两次改变控制方向，机械臂还能把方块举到红点吗？",
        "第 3 步和第 17 步改变三维指令映射。右边用抓手位移估计新的方向和幅度。",
        list(range(50)),
        3,
        49,
    )
    yield from shot(
        "assembly",
        "Sawyer    5100",
        "开机时指令就被打乱，原来的装配程序还能用吗？",
        "右边用前 187 步做校准，随后接回 Meta-World 原有的装配策略。",
        [*range(0, 500, 6), 499],
        2,
        46,
    )
    yield from shot(
        "push",
        "PushT    91000",
        "只许推，不能抓。把灰色工件推到绿色轮廓上",
        "推杆在第 4 步和第 23 步遇到方向变化。右边在第 59 步通过，随后定格。",
        [*range(59), *range(60, 299, 9), 299],
        2,
        35,
    )
    yield from shot(
        "miss",
        "Fetch    91045",
        "也有救不回来的时候",
        "这次右边只成功更新一次校准结果。第 50 步结束，方块仍然没有到达目标。",
        list(range(50)),
        2,
        49,
    )


if __name__ == "__main__":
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
            "1600x900",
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
    for i, im in enumerate(all_frames()):
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    print(i + 1, "frames")
