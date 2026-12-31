"""Draw the test plots and two animations from real fitted trees and one customer's actual paths."""
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import precision_recall_curve

from settings import MODEL_NAMES, TARGET
from tree_traces import DRAWN_DEPTH

BG, PANEL, LINE = "#0b1222", "#141f32", "#30405a"
INK, MUTED = "#f0f5ff", "#a3b1c9"
COLORS = {"random_forest": "#00a888", "xgboost": "#e76624", "mlp": "#8f7bf5"}
SYMBOLS = {"<=": "≤", ">": ">", "<": "<", ">=": "≥"}
RAISES, LOWERS = "#eb6263", "#338ced"
S, W, H = 2, 1200, 780  # Draw at double resolution, then downsample to smooth the lines.


def dark_axes(title):
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True, facecolor=BG)
    fig.get_layout_engine().set(w_pad=.18, h_pad=.18)
    ax.set_facecolor(BG)
    ax.set_title(title, loc="left", color=INK, weight="bold", size=15, pad=16)
    ax.grid(color=LINE, alpha=.55, lw=.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=10.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig, ax


def finish(fig, ax, xlabel, ylabel, legend, path):
    ax.set_xlabel(xlabel, color=MUTED, size=11, labelpad=10)
    ax.set_ylabel(ylabel, color=MUTED, size=11, labelpad=10)
    ax.legend(frameon=False, loc=legend, labelcolor=INK, fontsize=11)
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def model_comparison_plot(metrics, path, goal=.75):
    """Precision and recall of every model. The title and the highlight follow the results."""
    scores = {name: metrics["models"][key]["test"] for key, name in MODEL_NAMES.items()}
    best = max(scores, key=lambda name: scores[name]["f1"])
    above = [name for name, test in scores.items() if min(test["precision"], test["recall"]) >= goal]
    reason = "It has the highest F1 score, which combines precision and recall."
    if above == [best]:
        reason = f"It is the only model above {goal:.0%} in both, and it has the highest F1 score (precision and recall combined)."
    fig, ax = dark_axes(" ")
    fig.set_size_inches(10, 6.2)
    ax.set_title(f"{best} performed best in this test", loc="left", color=INK, weight="bold", size=19, pad=34)
    ax.text(0, 1.035, reason, transform=ax.transAxes, color=MUTED, size=11.5)
    ax.grid(axis="x", visible=False)
    for i, (name, test) in enumerate(scores.items()):
        chosen = name == best
        if chosen:
            ax.add_patch(FancyBboxPatch((i - .44, .01), .88, 1.13, boxstyle="round,pad=0,rounding_size=.03",
                                        fc=PANEL, ec=INK, lw=1.8, zorder=0))
            ax.text(i, 1.075, "★ Best balance", color=INK, size=14, weight="bold", ha="center", va="center")
        for shift, key, color in ((-.18, "precision", "#338ced"), (.18, "recall", "#c98500")):
            top = test[key] == max(other[key] for other in scores.values())
            fill = np.array(mix(color, 1 if chosen else .5, BG)) / 255  # The other models step back.
            ax.bar(i + shift, test[key], .34, color=fill, zorder=2)
            # A value goes inside its bar when the space above belongs to the goal line.
            inside = goal - .1 < test[key] < goal + .03
            ax.text(i + shift, test[key] + (-.025 if inside else .012), f"{test[key]:.1%}", size=17, weight="bold",
                    color=BG if inside and chosen else INK, ha="center", va="top" if inside else "bottom", zorder=3)
            if top:
                ax.text(i + shift, test[key] + (.015 if inside else .1), "highest", color=INK, size=11, ha="center")
            ax.text(i + shift, .035, key.title(), color=BG if chosen else INK, size=12.5, weight="bold", ha="center", zorder=3)
    ax.axhline(goal, color=INK, ls=(0, (4, 4)), lw=1.3, zorder=2.5)
    ax.text(2.49, goal + .012, f"{goal:.0%}", color=INK, size=11, ha="right")
    ax.set(xlim=(-.5, 2.5), ylim=(0, 1.16), yticks=[0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.set_xticks(range(len(scores)), [f"{name}\nF1 score: {test['f1']:.3f}" for name, test in scores.items()],
                  size=13, color=INK, weight="bold", linespacing=1.5)
    test = scores[best]
    fig.supxlabel(f"{test['rows']} test customers, {test['events']} of whom left. Precision: how many alerts were right. Recall: how many leavers were found.\n"
                  "The differences are small, so another group of customers could change the order.", color=MUTED, size=10.5, linespacing=1.5)
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def precision_recall_plot(test, metrics, path):
    fig, ax = dark_axes("Who appears near the top of the risk list?")
    for key, name in MODEL_NAMES.items():
        p, r, _ = precision_recall_curve(test[TARGET], test[f"{key}_risk"])
        ap = metrics["models"][key]["test"]["average_precision"]
        ax.step(r, p, where="post", color=COLORS[key], lw=2, label=f"{name}  ·  AP {ap:.3f}")
        chosen = metrics["models"][key]["test"]
        ax.plot(chosen["recall"], chosen["precision"], "o", color=COLORS[key], ms=10, mec=INK, mew=1.5, zorder=4)
    rate = test[TARGET].mean()
    ax.axhline(rate, color=MUTED, ls=(0, (4, 4)), lw=1.2, label=f"Random ranking  ·  {rate:.1%}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    finish(fig, ax, "Recall: share of customers who left that we found  (dots: chosen cutoffs)", "Precision: share of alerts who left",
           "center left", path)


def calibration_plot(metrics, path):
    fig, ax = dark_axes("Do the predicted risks match what happened?")
    limit = 0
    for key, name in MODEL_NAMES.items():
        groups = metrics["models"][key]["test"]["risk_groups"]
        predicted, observed = [g["mean_risk"] for g in groups], [g["churn_rate"] for g in groups]
        limit = max(limit, *predicted, *observed)
        ax.plot(predicted, observed, "o-", color=COLORS[key], lw=2, ms=9, mec=BG, mew=1.6, label=name, zorder=3)
    limit *= 1.08
    ax.plot([0, limit], [0, limit], color=MUTED, ls=(0, (4, 4)), lw=1.2, label="Predicted equals observed")
    ax.set(xlim=(0, limit), ylim=(0, limit))
    finish(fig, ax, "Average predicted risk in each tenth of the test customers", "Share who had left by the end of month 12",
           "upper left", path)


@lru_cache(maxsize=None)
def font(size, bold=False):
    # Matplotlib ships these fonts, so text placement also works on headless systems.
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size * S)


def mix(color, amount, base=PANEL):
    """Blend a color into the surface behind it. A GIF has no partial transparency."""
    front, back = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (color, base))
    return tuple(int(v) for v in np.round(back + (front - back) * np.clip(amount, 0, 1)))


class Canvas:
    """Small drawing helpers in final-image coordinates."""

    def __init__(self):
        self.image = Image.new("RGB", (W * S, H * S), BG)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, value, color=INK, size=14, bold=False, anchor="lm"):
        self.pen.text((x * S, y * S), value, fill=color, font=font(size, bold), anchor=anchor)

    def line(self, points, color, width=1.):
        self.pen.line([(x * S, y * S) for x, y in points], fill=color, width=max(1, round(width * S)), joint="curve")

    def dot(self, x, y, radius, fill, outline=None, width=1.5):
        self.pen.ellipse([(x - radius) * S, (y - radius) * S, (x + radius) * S, (y + radius) * S],
                         fill=fill, outline=outline, width=round(width * S))

    def box(self, x0, y0, x1, y1, fill=PANEL, outline=LINE, radius=14):
        self.pen.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius * S, fill=fill, outline=outline, width=S)

    def bar(self, x0, y0, x1, y1, fill):
        self.pen.rectangle([x0 * S, min(y0, y1) * S, x1 * S, max(y0, y1) * S], fill=fill)


def draw_tree(c, trace, n, revealed, accent):
    """Draw the top levels of fitted tree n and light the customer's path down to `revealed` decisions."""
    path, value = trace["paths"][n - 1], trace["tree_outputs"][n - 1]
    forest = trace["base_log_odds"] is None
    c.box(40, 116, 640, 640)
    c.text(64, 144, f"Tree {n} of {trace['trees']}", size=17, bold=True)
    c.text(616, 144, "real fitted splits, customer's path lit", MUTED, 12, anchor="rm")

    def place(node):
        depth = node.bit_length() - 1
        return 64 + (node - (1 << depth) + .5) / (1 << depth) * 552, 184 + depth * 52

    # Nodes use heap numbering: the children of node k are 2k (left) and 2k + 1 (right).
    nodes = trace["layouts"][n - 1]
    for node in nodes:
        if node > 1:
            c.line([place(node // 2), place(node)], mix(MUTED, .28), 1.2)
    route = [1]
    for _, _, operator, _ in path[:DRAWN_DEPTH]:
        route.append(2 * route[-1] + (operator in (">", ">=")))
    lit = route[:revealed + 1]
    for parent, child in zip(lit, lit[1:]):
        c.line([place(parent), place(child)], accent, 3.2)
    for node in nodes:
        c.dot(*place(node), 5, mix(MUTED, .22), mix(MUTED, .5), 1.2)
    for i, node in enumerate(lit):
        x, y = place(node)
        c.dot(x, y, 11, accent if i < len(path) else INK, BG, 2)
        if i < min(len(path), DRAWN_DEPTH):
            c.text(x, y, str(i + 1), BG, 12, True, "mm")

    for i, (feature, observed, operator, cut) in enumerate(path[:DRAWN_DEPTH]):
        y, on = 436 + i * 31, i < revealed
        c.dot(75, y, 10, accent if on else mix(MUTED, .25))
        c.text(75, y, str(i + 1), BG if on else MUTED, 11, True, "mm")
        if on:
            c.text(98, y, feature.replace("_", " "), MUTED, 14)
            c.text(520, y, f"{observed:g} {SYMBOLS[operator]} {cut:g}", INK, 14, True, "rm")
            c.text(616, y, "go left" if operator in ("<", "<=") else "go right", MUTED, 13, anchor="rm")
    if not path:
        c.text(64, 436, "This tree has a single leaf.", MUTED)
    done = revealed > min(len(path), DRAWN_DEPTH)
    if done and len(path) > DRAWN_DEPTH:
        extra = len(path) - DRAWN_DEPTH
        c.text(98, 558, f"+ {extra} more question{'s' * (extra > 1)} below the levels drawn", MUTED, 13)
    c.line([(64, 582), (616, 582)], LINE)
    c.text(64, 611, "Leaf churn rate" if forest else "Leaf adjustment", MUTED, 15)
    if done:
        c.text(616, 611, f"{value:.1%}" if forest else f"{value:+.3f} log-odds", INK, 19, True, "rm")
    return done


def draw_ensemble(c, trace, count, accent):
    """Show the output of each tree so far and the running prediction."""
    total, risks, values = trace["trees"], trace["prefix_risks"], trace["tree_outputs"]
    forest = trace["base_log_odds"] is None
    c.box(660, 116, 1160, 640)
    if count:
        now = risks[count - 1]
        note = f"average of {count} tree{'s' * (count > 1)}" if forest else f"after {count} adjustment{'s' * (count > 1)}"
    else:
        now = None if forest else 1 / (1 + np.exp(-trace["base_log_odds"]))
        note = "waiting for the first leaf" if forest else "starting risk, same for every customer"
    c.text(684, 156, "–" if now is None else f"{now:.1%}", INK, 34, True)
    c.text(1136, 144, "Probability", INK, 14, True, "rm")
    c.text(1136, 166, note, MUTED, 13, anchor="rm")

    peak = max(np.abs(values))
    if forest:
        c.text(684, 206, "One dot per tree. Brighter means a higher leaf churn rate.", MUTED, 13)
        for i in range(total):
            x, y = 695 + (i % 20) * 22.7, 236 + (i // 20) * 22.7
            if i < count:
                c.dot(x, y, 8.5, mix(accent, .15 + .85 * values[i] / peak), INK if i == count - 1 else None, 2)
            else:
                c.dot(x, y, 8.5, None, mix(MUTED, .28), 1)
        c.text(684, 384, "0%", MUTED, 12)
        for i in range(40):
            c.bar(710 + i * 3, 379, 713 + i * 3, 389, mix(accent, .15 + .85 * i / 39))
        c.text(838, 384, f"{peak:.0%}", MUTED, 12)
    else:
        c.text(684, 206, "One bar per tree, in log-odds.", MUTED, 13)
        for x, name, color in ((938, "raises risk", RAISES), (1050, "lowers risk", LOWERS)):
            c.dot(x, 206, 5, color)
            c.text(x + 11, 206, name, MUTED, 13)
        up, down = max(max(values), 0), -min(min(values), 0)
        scale = 156 / (up + down)
        zero = 230 + up * scale
        step = 452 / total
        for i, value in enumerate(values[:count]):
            c.bar(684 + i * step, zero, 684 + (i + .7) * step, zero - value * scale, RAISES if value > 0 else LOWERS)
        c.line([(684, zero), (1136, zero)], mix(MUTED, .6), 1)

    x0, x1, top, bottom = 726, 1130, 438, 594
    ceiling = min(1., max(.1, np.ceil(max(risks) * 10) / 10))
    c.text(684, 412, "Running prediction", INK, 13, True)
    for part in (0, .5, 1):
        y = bottom - part * (bottom - top)
        c.line([(x0, y), (x1, y)], mix(MUTED, .22), 1)
        c.text(716, y, f"{ceiling * part:.0%}", MUTED, 12, anchor="rm")
    c.text(x0, 617, "1 tree", MUTED, 12)
    c.text(x1, 617, f"{total} trees", MUTED, 12, anchor="rm")
    points = [(x0 + i / max(total - 1, 1) * (x1 - x0), bottom - r / ceiling * (bottom - top))
              for i, r in enumerate(risks[:count])]
    if len(points) > 1:
        c.line(points, accent, 2.6)
    if points:
        c.dot(*points[-1], 6.5, accent, PANEL, 2)


def draw_frame(key, trace, customer_id, n, revealed, final, progress):
    accent, total = COLORS[key], trace["trees"]
    forest = key == "random_forest"
    c = Canvas()
    c.text(40, 40, "Random Forest: many trees, one average" if forest else "XGBoost: each tree corrects the sum so far", size=27, bold=True)
    c.text(40, 74, "Months 1–9 of phone use. Has this customer left by the end of month 12?", MUTED, 15)
    c.text(1160, 40, customer_id, size=20, bold=True, anchor="rm")
    c.text(1160, 72, "UCI Iranian Churn  ·  test customer", MUTED, 13, anchor="rm")
    c.line([(40, 98), (1160, 98)], LINE)
    done = draw_tree(c, trace, n, revealed, accent)
    draw_ensemble(c, trace, n if done else n - 1, accent)

    if final:
        title = f"Predicted risk: {trace['risk']:.1%}"
        detail = "This is the value in the test predictions CSV."
    elif n <= 3:
        title = "One tree asks a series of questions"
        detail = ("At the leaf, the risk is the share of matching training rows that churned." if forest
                  else "The leaf holds a small push up or down, added to the running log-odds.")
    else:
        title = "Every tree saw a different sample" if forest else "Each new tree fixes part of the remaining error"
        detail = ("Single trees disagree. Their average settles as more of them contribute." if forest
                  else "The pushes add up in log-odds. A sigmoid turns the sum into a probability.")
    c.box(40, 656, 1160, 738)
    c.text(64, 682, title, INK, 18, True)
    c.text(64, 712, detail, MUTED, 14)
    c.line([(40, 748), (40 + 1120 * progress, 748)], accent, 2)
    c.text(40, 765, f"All {total} fitted trees are included. Values come from the trained model.", MUTED, 11)
    return c.image.resize((W, H), Image.Resampling.LANCZOS)


def palette(accent):
    """Ramps of every color over both surfaces keep colors stable across frames."""
    colors = [mix(c, 1) for c in (BG, PANEL, LINE)]
    for base in (BG, PANEL):
        for color in (INK, MUTED, accent, RAISES, LOWERS, LINE):
            colors += [mix(color, i / 20, base) for i in range(1, 21)]
    image = Image.new("P", (1, 1))
    image.putpalette([v for c in list(dict.fromkeys(colors))[:255] for v in c])
    return image


def draw_animation(key, trace, customer_id, out):
    total = trace["trees"]
    # Walk through three trees step by step, then speed up. Every tree still enters the ensemble.
    steps = []
    for n in range(1, min(3, total) + 1):
        levels = min(len(trace["paths"][n - 1]), DRAWN_DEPTH)
        steps += [(n, level, False, 650 if n == 1 else 300) for level in range(levels + 1)]
        steps.append((n, levels + 1, False, 1300 if n == 1 else 700))
    steps += [(int(n), DRAWN_DEPTH + 1, False, 160) for n in np.unique(np.linspace(min(4, total), total, 45).astype(int))]
    steps += [(total, DRAWN_DEPTH + 1, False, 1200), (total, DRAWN_DEPTH + 1, True, 4500)]
    colors = palette(COLORS[key])
    frames = []
    for i, (n, revealed, final, _) in enumerate(steps):
        frame = draw_frame(key, trace, customer_id, n, revealed, final, (i + 1) / len(steps))
        frames.append(frame.quantize(palette=colors, dither=Image.Dither.NONE))
    frame.save(out / f"{key}.png", optimize=True)
    frames[0].save(out / f"{key}.gif", save_all=True, append_images=frames[1:], loop=0,
                   duration=[s[3] for s in steps], disposal=1, optimize=True)
