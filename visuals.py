"""Draw the test precision-recall curves and two animations from real fitted tree paths."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import precision_recall_curve

from settings import MODEL_NAMES

PAPER, INK, MUTED = "#f6f5ee", "#182b2b", "#405b59"
COLORS = {"random_forest": "#09675b", "xgboost": "#a34220"}


def precision_recall_plot(test, metrics, path):
    fig, ax = plt.subplots(figsize=(9, 4.9), constrained_layout=True, facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for key, name in MODEL_NAMES.items():
        p, r, _ = precision_recall_curve(test.churn_30d, test[f"{key}_risk"])
        ap = metrics["models"][key]["test"]["average_precision"]
        ax.step(r, p, where="post", color=COLORS[key], lw=1.6, label=f"{name}   AP {ap:.3f}")
    ax.axhline(test.churn_30d.mean(), color=MUTED, ls="--", lw=1, label="Test churn rate")
    ax.set(xlabel="Recall  /  share of cancellations found", ylabel="Precision  /  share of alerts that cancelled",
           xlim=(0, 1), ylim=(0, 1))
    ax.set_title("Who appears near the top of the risk list?", loc="left", color=INK, weight="bold", pad=14)
    ax.grid(alpha=.13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_animation(key, trace, account_id, out):
    # Use the bundled Matplotlib fonts so text placement also works on headless systems.
    regular = font_manager.findfont("DejaVu Sans")
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    fonts = {size: ImageFont.truetype(bold if emph else regular, pixels) for size, pixels, emph in
             [("title", 35, True), ("big", 32, True), ("body", 19, False), ("label", 15, True),
              ("small", 16, False), ("rule", 18, True)]}
    total = trace["trees"]
    risks = trace["prefix_risks"]
    accent = COLORS[key]
    forest = key == "random_forest"
    # Each displayed tree is a checkpoint; all intervening trees contribute to the line.
    checkpoints = np.unique(np.r_[1, 2, 3, np.linspace(5, total, 15).astype(int)])
    frames = []
    for n in checkpoints:
        frame = Image.new("RGB", (1080, 604), PAPER)
        pen = ImageDraw.Draw(frame)

        def label(x, y, value, style="body", fill=INK):
            pen.text((x, y), value, font=fonts[style], fill=fill)

        label(36, 24, "SAAS CHURN LAB    /    ACCOUNT WALKTHROUGH", "label", accent)
        label(36, 52, "How Random Forest averages risk" if forest else "How XGBoost builds risk", "title")
        label(36, 110, f"{account_id}   /   90 days of activity   /   30-day cancellation forecast", "body", MUTED)
        for bounds in [(32, 168, 506, 492), (526, 168, 1048, 492)]:
            pen.rounded_rectangle(bounds, 14, fill="#ffffff", outline="#bbc9c4")
        label(54, 190, f"TREE {n} OF {total}   /   ACCOUNT PATH", "label", accent)
        path = trace["paths"][n - 1]
        label(54, 224, "First decisions on this path", "rule")
        for i, (feature, observed, op, cut) in enumerate(path[:3]):
            y = 262 + i * 51
            label(55, y, feature.replace("_", " "), "small", MUTED)
            label(55, y + 19, f"{observed:g} {op} {cut:g}", "rule")
        if not path:
            label(55, 265, "This tree has a single leaf.", "body")
        pen.line((54, 427, 482, 427), fill="#d6dfdb")
        value = trace["tree_outputs"][n - 1]
        output = f"Leaf churn rate   {value:.1%}" if forest else f"Leaf adjustment   {value:+.3f} log-odds"
        label(54, 446, output, "rule", accent)

        label(550, 190, "ENSEMBLE   /   RAW PROBABILITY", "label", accent)
        label(550, 219, f"{risks[n - 1]:.2%}", "big")
        label(550, 270, "Mean of leaf churn rates" if forest else "Sigmoid of accumulated log-odds", "small", MUTED)
        x0, y0, x1, y1 = 604, 313, 1010, 420
        ceil = min(1.0, max(.1, np.ceil(max(risks) * 10) / 10))
        for fraction in (0, .5, 1):
            y = y1 - fraction * (y1 - y0)
            pen.line((x0, y, x1, y), fill="#dee5e1")
            label(547, y - 10, f"{ceil * fraction:.0%}", "small", MUTED)
        points = [(x0 + i / (total - 1) * (x1 - x0), y1 - risks[i] / ceil * (y1 - y0)) for i in range(n)]
        if len(points) > 1:
            pen.line(points, fill=accent, width=4)
        x, y = points[-1]
        pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=accent)
        label(x0, 440, "1 tree", "small", MUTED)
        label(x1 - 77, 440, f"{total} trees", "small", MUTED)
        status = (f"Full ensemble: {trace['raw_risk']:.2%} raw   →   {trace['calibrated_risk']:.2%} calibrated"
                  if n == total else f"Reading tree {n} of {total}")
        label(36, 518, status, "rule", accent)
        label(36, 554, "Synthetic account  •  Each checkpoint uses the fitted tree and the account's observed values.",
              "small", MUTED)
        frames.append(frame)
    frames[-1].save(out / f"{key}.png")
    frames[0].save(out / f"{key}.gif", save_all=True, append_images=frames[1:], loop=0,
                   duration=[650] * (len(frames) - 1) + [3200], disposal=2, optimize=True)
