"""Rebuild the vector figures from the archived run columns and selection record."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches, ticker
import numpy as np
from PIL import Image

SITE = Path(__file__).resolve().parent
OUTPUT = SITE / "public/figures"
EVALUATION = SITE.parent / "policies/g1/teleop-3pt/evaluation.json"
INK, GREEN, MUTED, ORANGE = "#20382f", "#28684e", "#53655c", "#ab5026"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "svg.fonttype": "none", "svg.hashsalt": "telemimic", "pdf.fonttype": 42,
})


def save(fig, name, pdf=True):
    svg = OUTPUT / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    if pdf:
        fig.savefig(OUTPUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


SERIF = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "svg.fonttype": "path"}
SLATE, LINE = "#22343b", "#5b6d72"
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def human_pose(frame):
    """Front view of one replay frame, in metres relative to the pelvis."""
    values = np.fromfile(SITE / "public/motions/dance.f32", "<f4").reshape(-1, 81)[frame]
    points = (values[:72].reshape(24, 3) - values[:3]) @ values[72:].reshape(3, 3).T
    return np.c_[.35 * points[:, 0] + .94 * points[:, 1], points[:, 2]]


class Canvas:
    """Drawing helpers in pixel-like units with y pointing down."""

    def __init__(self, width, height, scale=160):
        self.fig, self.ax = plt.subplots(figsize=(width / scale, height / scale))
        self.fig.subplots_adjust(0, 0, 1, 1)
        self.ax.set(xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")
        self.pt = 72 / scale

    def text(self, x, y, value, size=27, color=SLATE, ha="center", **kw):
        self.ax.text(x, y, value, fontsize=size * self.pt, color=color, ha=ha, va="center",
                     linespacing=1.35, zorder=6, **kw)

    def box(self, x, y, w, h, fill, edge, lw=2.2, r=10, z=2, dash=None):
        self.ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                                 fc=fill, ec=edge, lw=lw * self.pt, zorder=z, ls=dash or "-"))

    def arrow(self, *points, color=LINE, dash=False, head=True, lw=2.4):
        xs, ys = zip(*points)
        style = dict(color=color, lw=lw * self.pt, zorder=3, ls=(0, (4, 2.4)) if dash else "-")
        self.ax.plot(xs, ys, solid_joinstyle="round", solid_capstyle="butt", **style)
        if head:
            self.ax.annotate("", xy=points[-1], xytext=(np.array(points[-1]) * .999 + np.array(points[-2]) * .001),
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=20 * self.pt * 1.25,
                                             shrinkA=0, shrinkB=0), zorder=4)

    def bars(self, x, y, heights, color, gap=27, w=14):
        for i, h in enumerate(heights):
            self.box(x + i * gap - w / 2, y - h / 2, w, h, color, "none", 0, w / 2, 4)

    def norm(self, x, y, label):
        self.box(x - 37, y - 35, 74, 70, "#d3e8f1", "#4a8aa3")
        self.text(x, y, rf"$\mathcal{{N}}_{{\rm {label}}}$", 29)

    def latent(self, x, y, values, cmap, w=330, h=32):
        n = len(values)
        colors = plt.get_cmap(cmap)(.18 + .62 * (np.asarray(values) + 1) / 2)
        for i in range(n):
            self.ax.add_patch(patches.Rectangle((x + i * w / n, y - h / 2), w / n * .82, h, fc=colors[i], lw=0, zorder=4))

    def skeleton(self, x, y, points, scale, color, alpha=1., lw=4., joints=range(24), dots=True):
        xy = np.c_[x + points[:, 0] * scale, y - points[:, 1] * scale]
        for i in joints:
            if i:
                a, b = xy[PARENTS[i]], xy[i]
                self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw * self.pt, alpha=alpha, zorder=4,
                             solid_capstyle="round")
            if dots:
                self.ax.plot(*xy[i], "o", ms=7 * self.pt, color=color, alpha=alpha, zorder=5, mew=0)
        return xy

    def robot(self, x, y, h):
        with Image.open(SITE / "artwork/robot.png") as source:
            image = source.crop(source.getchannel("A").point(lambda a: 255 * (a > 200)).getbbox())
        pixels = Image.new("RGB", image.size, "white")
        pixels.paste(image, mask=image.getchannel("A"))
        w = h * pixels.width / pixels.height
        self.ax.imshow(pixels, extent=[x - w / 2, x + w / 2, y + h / 2, y - h / 2], aspect="auto", zorder=3,
                       interpolation="none")
        self.ax.set_aspect("auto")

    def full_body_goal(self, x, y, scale=88):
        for k, frame in enumerate((268, 281, 294, 307, 320)):
            self.skeleton(x + (k - 4) * .25 * scale, y, human_pose(frame), scale, "#2b4a5e", .13 + .06 * k if k < 4 else 1.,
                          dots=k == 4)

    def three_point_goal(self, x, y, scale=88):
        pose = human_pose(320)
        self.skeleton(x, y, pose, scale, "#c9cfcf", dots=False, lw=3)
        legs = self.skeleton(x, y, pose, scale, "#c98a3c", joints=[1, 2, 4, 5, 7, 8, 10, 11], lw=4.5)
        for joint, color in ((15, "#d9ab3f"), (20, "#4f6fb8"), (21, "#9a4a86")):
            self.ax.plot(*legs[joint], "o", ms=19 * self.pt, mfc=color, mec=SLATE, mew=1.3 * self.pt, zorder=6)


GREEN_BOX, BLUE_BOX, ROSE_BOX = ("#c9e4da", "#1f5c48"), ("#dfe2f1", "#8391bd"), ("#eedbe3", "#a0718a")
SAND_BOX, REPLAY_BOX, WORLD_BOX = ("#f6e9c4", "#a3916a"), ("#f4e4d1", "#9c5f33"), ("#dde6cf", "#74875b")


def architecture():
    """Training and control graph of the dual-encoder G1 policy, laid out left to right."""
    latents = json.loads((SITE / "artwork/latents.json").read_text())
    with plt.rc_context(SERIF):
        c = Canvas(2000, 1010)
        top, low, mid = 268, 610, 440
        c.text(40, 52, "Operator goals", 31, ha="left")
        c.text(529, 52, "Two encoders", 31)
        c.text(811, 52, "64-D motion latent", 31)
        c.text(1133, 52, "One shared decoder", 31)
        # Goals, normalizers and encoders
        c.text(40, top - 128, "Full body", 29, ha="left")
        c.text(40, top - 94, "24 joints × 5 frames, 390-D", 22, LINE, ha="left")
        c.full_body_goal(205, top + 26, 112)
        c.text(40, low - 128, "Three points + legs", 29, ha="left")
        c.text(40, low - 94, "head, hands, 0.9 s leg preview, 267-D", 22, LINE, ha="left")
        c.three_point_goal(170, low + 26, 112)
        for y, label, (fill, edge), name, sym, color in (
                (top, "smpl", BLUE_BOX, "Full-body\nencoder", r"$E_{\rm smpl}$", "#a9b2d2"),
                (low, "3pt", ROSE_BOX, "Three-point\nencoder", r"$E_{\rm 3pt}$", "#cfa3b8")):
            c.arrow((285, y), (330, y))
            c.norm(369, y, label)
            c.arrow((406, y), (447, y))
            c.box(450, y - 140, 158, 280, fill, edge)
            c.text(529, y - 90, name, 27)
            c.text(529, y - 34, sym, 31)
            c.bars(488, y + 62, (122, 92, 64, 64), color)
            c.arrow((608, y), (643, y))
            c.latent(646, y, latents["full_body" if y == top else "three_point"], "GnBu" if y == top else "RdPu")
        c.text(811, top - 42, r"$z^{\rm smpl}$", 31)
        c.text(811, low - 42, r"$z^{\rm 3pt}$", 31)
        c.text(811, mid - 18, "either latent drives the decoder", 24, LINE)
        c.text(811, mid + 18, "one goal type per training episode", 24, LINE)
        for y in (top, low):
            c.arrow((976, y), (1045, y))
        # Shared decoder, action map and robot
        c.box(1048, 128, 170, 622, *GREEN_BOX, lw=2.8)
        c.text(1133, 196, "Shared\npolicy\ndecoder", 28)
        c.text(1133, 274, r"$D$", 32)
        c.bars(1089, 500, (120, 196, 276, 356), "#74a894", gap=29.5)
        c.arrow((1218, mid), (1270, mid))
        c.text(1243, mid - 22, r"$a_t$", 28)
        c.box(1273, mid - 58, 152, 116, *SAND_BOX)
        c.text(1349, mid - 22, "Action map", 27)
        c.text(1349, mid + 20, r"$q_0+\alpha\odot a_t$", 27)
        c.arrow((1425, mid), (1512, mid))
        c.text(1468, mid - 24, r"$q^{\rm target}$", 28)
        c.robot(1580, mid, 372)
        c.text(1580, mid + 216, "Unitree G1, 29 joints", 25)
        c.text(1580, mid + 246, "policy 50 Hz, physics 200 Hz", 22, LINE)
        # Closed loop through the measured state
        c.arrow((1580, 244), (1580, 88), (1133, 88), (1133, 125))
        c.text(1580, 52, r"Robot history  $\mathcal{N}_o(o_{t-9:t})$,  10 × 99", 29)
        # Replay, world model and imagination
        c.arrow((1655, mid), (1737, mid))
        for k in (2, 1, 0):
            c.box(1740 + 6 * k, mid - 28 - 5 * k, 140, 56, *REPLAY_BOX, z=3 - .1 * k)
        c.text(1810, mid, "Replay", 27)
        c.text(1815, mid - 88, "2,048 parallel\nsimulations", 23, LINE)
        c.arrow((1886, mid), (1930, mid), (1930, 868), (1889, 868))
        c.text(1944, 690, "fit", 25, LINE, ha="left")
        c.box(1430, 806, 456, 124, *WORLD_BOX, lw=2.6)
        c.text(1658, 847, "Learned world model", 30)
        c.text(1658, 890, r"$s_{t+1}=f(s_t,a_t,a_{t-1},\xi)$", 27)
        c.arrow((1430, 868), (529, 868), (529, 753), dash=True)
        c.arrow((1133, 868), (1133, 753), dash=True)
        c.arrow((529, 868), (425, 868), (425, 440), (529, 440), (529, 411), dash=True)
        c.text(965, 905, "32-step imagined rollouts through the frozen world model, with a critic at the horizon", 25)
        c.text(965, 942, r"the return gradient trains $E_{\rm smpl}$, $E_{\rm 3pt}$ and $D$; the paired G1 motion defines the reward",
               25, LINE)
        save(c.fig, "architecture")


def architecture_mobile():
    """The same graph stacked for narrow screens."""
    latents = json.loads((SITE / "artwork/latents.json").read_text())
    with plt.rc_context(SERIF):
        c = Canvas(1000, 1720)
        for x, title, sub, label, (fill, edge), name, bars, key, cmap in (
                (255, "Full body", "24 joints × 5 frames, 390-D", "smpl", BLUE_BOX, r"Full-body encoder $E_{\rm smpl}$",
                 "#a9b2d2", "full_body", "GnBu"),
                (745, "Three points + legs", "head, hands, leg preview, 267-D", "3pt", ROSE_BOX,
                 r"Three-point encoder $E_{\rm 3pt}$", "#cfa3b8", "three_point", "RdPu")):
            c.text(x, 42, title, 42)
            c.text(x, 88, sub, 31, LINE)
            (c.full_body_goal if key == "full_body" else c.three_point_goal)(x + (45 if key == "full_body" else 0), 228, 125)
            c.arrow((x, 382), (x, 414))
            c.norm(x, 452, label)
            c.arrow((x, 487), (x, 517))
            c.box(x - 215, 520, 430, 92, fill, edge)
            c.text(x, 566, name, 34)
            c.arrow((x, 612), (x, 647))
            c.latent(x - 190, 668, latents[key], cmap, w=380, h=38)
            c.arrow((x, 690), (x, 767))
        c.text(500, 728, "64-D latent,\none per episode", 30, LINE)
        c.box(120, 770, 760, 118, *GREEN_BOX, lw=2.8)
        c.text(500, 806, r"Shared policy decoder $D$", 40)
        c.text(500, 854, r"with robot history $\mathcal{N}_o(o_{t-9:t})$, 10 × 99", 32)
        c.arrow((330, 888), (330, 947))
        c.box(150, 950, 360, 110, *SAND_BOX)
        c.text(330, 984, "Action map", 36)
        c.text(330, 1028, r"$q^{\rm target}=q_0+\alpha\odot a_t$", 34)
        c.arrow((510, 1005), (612, 1005))
        c.robot(700, 1090, 350)
        c.arrow((770, 1000), (850, 1000), (850, 891))
        c.text(866, 948, "state", 30, LINE, ha="left")
        c.text(330, 1112, "Unitree G1, 29 joints", 34)
        c.text(330, 1154, "policy 50 Hz, physics 200 Hz", 30, LINE)
        c.arrow((700, 1272), (700, 1305))
        for k in (2, 1, 0):
            c.box(590 + 7 * k, 1320 - 6 * k, 220, 74, *REPLAY_BOX, z=3 - .1 * k)
        c.text(700, 1357, "Replay", 36)
        c.arrow((700, 1394), (700, 1447))
        c.text(718, 1420, "fit", 30, LINE, ha="left")
        c.box(300, 1450, 580, 112, *WORLD_BOX, lw=2.6)
        c.text(590, 1484, "Learned world model", 38)
        c.text(590, 1530, r"$s_{t+1}=f(s_t,a_t,a_{t-1},\xi)$", 34)
        c.arrow((300, 1506), (65, 1506), (65, 829), (117, 829), dash=True)
        c.arrow((65, 829), (65, 730), (18, 730), (18, 566), (37, 566), dash=True)
        c.text(500, 1612, "32-step imagined rollouts (frozen model, critic)", 33)
        c.text(500, 1660, r"train $E_{\rm smpl}$, $E_{\rm 3pt}$ and $D$; paired G1 motion sets the reward", 33, LINE)
        save(c.fig, "architecture-mobile", pdf=False)


def losses():
    with (OUTPUT / "training-losses.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    record = json.loads(EVALUATION.read_text())
    time = np.array([float(r["wall_h"]) for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(9.8, 5.85), sharex=True)
    fig.subplots_adjust(left=.16, right=.97, bottom=.13, top=.88, hspace=.23)
    for ax, (key, title, ticks) in zip(axes, [
        ("wm_loss", "World model", [.1, .3, 1.]),
        ("pi_loss", "Policy", [-10, -5, 0]),
        ("v_loss", "Critic", [.006, .02, .08]),
    ]):
        values = np.array([float(r[key]) for r in rows])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite value in {key}")
        median = [np.median(values[max(0, i-10):i+1]) for i in range(len(values))]
        if key != "pi_loss":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-10.6, .1)
        raw, = ax.plot(time, values, c="#9db8ab", lw=.95, alpha=.8, label="Logged loss")
        smooth, = ax.plot(time, median, c=GREEN, lw=1.9, label="11-sample trailing median")
        selection = ax.axvline(record["train_wall_h"], ls=(0,(4,3)), lw=1.45, c=ORANGE,
                               label="Selected checkpoint (1.75 h)")
        ax.set_ylabel(title + ("\n(log scale)" if key != "pi_loss" else ""))
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y", color="#dce4dc", linewidth=.8)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#bcc9be")
        ax.tick_params(axis="both", length=0, pad=6)
    axes[-1].set(xlim=(0, 2.13), xticks=np.arange(0,2.1,.25), xlabel="Recorded training time (hours)")
    fig.legend([raw, smooth, selection], [p.get_label() for p in (raw,smooth,selection)],
               loc="upper center", bbox_to_anchor=(.52,.99), ncol=3, frameon=False, fontsize=9)
    save(fig, "training-losses")


if __name__ == "__main__":
    architecture()
    architecture_mobile()
    losses()
