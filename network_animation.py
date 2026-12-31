"""Follow one customer through the trained neural network and draw it as an animation."""
import numpy as np
from PIL import Image
from scipy.special import expit

from settings import FEATURES
from visuals import (BG, COLORS, INK, LINE, LOWERS, MUTED, PANEL, RAISES, Canvas, H, W, mix, palette)

ACCENT = COLORS["mlp"]
ROWS, TOP, STEP = 16, 200, 25.5  # Neurons are drawn in columns of 16.
MIDDLE = TOP + STEP * (ROWS - 1) / 2
OUTPUT, GAUGE = (905, MIDDLE), (1040, 1068, 216, 568)


def trace_network(bundle, row):
    """Repeat the network's arithmetic by hand and check it against scikit-learn."""
    scaler, network = bundle["estimator"][0], bundle["estimator"][-1]
    x = row[bundle["features"]]
    signal = scaler.transform(x)[0]
    trace = {"inputs": x.iloc[0].astype(float).tolist(), "standardized": signal.tolist(), "layers": [], "links": []}
    for weights, bias in zip(network.coefs_[:-1], network.intercepts_[:-1]):
        links = signal[:, None] * weights  # What each neuron receives from each input.
        signal = np.maximum(links.sum(axis=0) + bias, 0)  # ReLU: a negative total becomes zero.
        trace["links"].append(links)
        trace["layers"].append(signal.tolist())
    pushes = signal * network.coefs_[-1][:, 0]
    order = [int(i) for i in np.argsort(-np.abs(pushes)) if pushes[i] != 0]
    start = float(network.intercepts_[-1][0])
    totals = start + np.r_[0, np.cumsum(pushes[order])]
    risk = float(bundle["estimator"].predict_proba(x)[0, 1])
    np.testing.assert_allclose(expit(totals[-1]), risk, atol=1e-9)
    return {**trace, "pushes": pushes.tolist(), "push_order": order, "start_log_odds": start,
            "running_risks": expit(totals).tolist(), "risk": risk, "cutoff": bundle["threshold"]}


def places(trace):
    """Coordinates of every input and hidden neuron."""
    inputs = [(300, y) for y in np.linspace(TOP + 6, TOP + STEP * (ROWS - 1) - 6, len(FEATURES))]
    centers = np.linspace(505, 745, len(trace["layers"])) if len(trace["layers"]) > 1 else [620]
    columns = [inputs]
    for center, layer in zip(centers, trace["layers"]):
        width = int(np.ceil(len(layer) / ROWS))
        first = MIDDLE - STEP * (min(len(layer), ROWS) - 1) / 2
        columns.append([(center + (i // ROWS - (width - 1) / 2) * 27, first + i % ROWS * STEP) for i in range(len(layer))])
    return columns


def background(trace, columns, customer_id):
    c = Canvas()
    c.text(40, 40, "Neural network: signals flow through layers", size=27, bold=True)
    c.text(40, 74, "Months 1–9 of phone use. Has this customer left by the end of month 12?", MUTED, 15)
    c.text(1160, 40, customer_id, size=20, bold=True, anchor="rm")
    c.text(1160, 72, "UCI Iranian Churn  ·  test customer", MUTED, 13, anchor="rm")
    c.line([(40, 98), (1160, 98)], LINE)
    c.box(40, 116, 1160, 640)
    heads = [(182, "Customer", f"{len(FEATURES)} facts")]
    heads += [(np.mean([x for x, _ in column]), f"Layer {i}", f"{len(column)} neurons") for i, column in enumerate(columns[1:], 1)]
    for x, title, note in heads + [(OUTPUT[0], "Output", "1 neuron"), (sum(GAUGE[:2]) / 2, "Risk", "0% to 100%")]:
        c.text(x, 143, title, INK, 15, True, "mm")
        c.text(x, 165, note, MUTED, 12, anchor="mm")
    for left, right in zip(columns, columns[1:]):  # Every connection exists, so every one is drawn faintly.
        for a in left:
            for b in right:
                c.line([a, b], mix(MUTED, .05), .5)
    for a in columns[-1]:
        c.line([a, OUTPUT], mix(MUTED, .15), .7)
    return c.image


def strongest(links, active, count=80):
    """The largest contributions that reach a neuron that is switched on."""
    size = np.abs(links) * (np.asarray(active) > 0)
    pairs = [np.unravel_index(i, size.shape) for i in np.argsort(-size, axis=None)[:count]]
    return [(int(a), int(b), float(size[a, b] / size.max())) for a, b in pairs if size[a, b] > 0]


def draw_frame(base, trace, columns, state, title, detail, progress):
    """`state` says how much of each stage is visible, from 0 to 1."""
    c = Canvas()
    c.image.paste(base)
    layers, travel, glow = trace["layers"], state["travel"], state["glow"]
    adding = state["added"] is not None

    for k, links in enumerate(trace["links"]):
        lit = strongest(links, layers[k])
        fade = 1 if glow[k] < 1 else .4  # Finished layers step back.
        for a, b, size in lit if travel[k] > 0 else ():
            (x0, y0), (x1, y1) = columns[k][a], columns[k + 1][b]
            t = travel[k]
            c.line([(x0, y0), (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)], mix(ACCENT, (.2 + .7 * size) * fade), .8 + 1.4 * size)
            if t < 1:
                c.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 2.6, INK)

    if adding:
        peak = max(np.abs(trace["pushes"]))
        for n, i in enumerate(trace["push_order"][:max(state["added"], 1 if state["added"] else 0)]):
            push, latest = trace["pushes"][i], n == state["added"] - 1
            color = RAISES if push > 0 else LOWERS
            c.line([columns[-1][i], OUTPUT], mix(color, 1 if latest else .3 + .4 * abs(push) / peak), 2.6 if latest else 1.3)

    for i, (name, raw, z) in enumerate(zip(FEATURES, trace["inputs"], trace["standardized"])):
        x, y = columns[0][i]
        on = i < state["inputs"]
        c.text(60, y, name, INK if on else mix(MUTED, .5), 12)
        if on:
            c.text(262, y, f"{raw:,.0f}", INK, 13, True, "rm")
            c.text(276, y, "▲" if z > 0 else "▼", MUTED, 9, anchor="mm")
        c.dot(x, y, 10, mix(ACCENT, .3 + .7 * min(abs(z) / 1.5, 1)) if on else PANEL, mix(MUTED, .6), 1.2)

    for k, layer in enumerate(layers):
        top = max(max(layer), 1e-9)
        for i, value in enumerate(layer):
            x, y = columns[k + 1][i]
            if value > 0 and glow[k] > 0:
                color, share = ACCENT, .35 + .65 * (value / top) ** .5
                if adding and k == len(layers) - 1:
                    color = RAISES if trace["pushes"][i] > 0 else LOWERS
                c.dot(x, y, 9, mix(color, share * glow[k]), mix(INK, .75 * glow[k]), 1.1)
            else:
                c.dot(x, y, 9, PANEL, mix(MUTED, .38), 1)

    risk = trace["running_risks"][state["added"]] if adding else None
    c.dot(*OUTPUT, 40, mix(ACCENT, .35) if adding else PANEL, ACCENT if adding else mix(MUTED, .5), 2)
    c.text(*OUTPUT, f"{risk:.1%}" if adding else "?", INK if adding else MUTED, 18, True, "mm")
    left, right, top, bottom = GAUGE
    c.box(left, top, right, bottom, BG, mix(MUTED, .5), 6)
    if adding:
        c.bar(left + 3, bottom - 3 - risk * (bottom - top - 6), right - 3, bottom - 3, ACCENT)
        c.line([(OUTPUT[0] + 42, MIDDLE), (left - 8, MIDDLE)], mix(MUTED, .6), 1.4)
    for part in (0, .5, 1):
        c.text(right + 10, bottom - part * (bottom - top), f"{part:.0%}", MUTED, 12)
    y = bottom - trace["cutoff"] * (bottom - top)
    c.line([(left - 7, y), (right + 7, y)], INK, 2)
    c.text(right + 10, y - 8, "alert", INK, 12, True)
    c.text(right + 10, y + 8, f"{trace['cutoff']:.1%}", INK, 12, True)

    if adding:
        for x, name, color in ((600, "raises the risk", RAISES), (740, "lowers the risk", LOWERS)):
            c.dot(x, 621, 6, color)
            c.text(x + 13, 621, name, MUTED, 12)
    elif any(travel):
        c.dot(500, 621, 6, ACCENT)
        c.text(513, 621, "on: brighter means a stronger signal", MUTED, 12)
        c.dot(790, 621, 6, PANEL, mix(MUTED, .6), 1)
        c.text(803, 621, "off", MUTED, 12)
    else:
        c.text(60, 621, "▲ above average    ▼ below average", MUTED, 12)

    c.box(40, 656, 1160, 738)
    c.text(64, 682, title, INK, 18, True)
    c.text(64, 712, detail, MUTED, 14)
    c.line([(40, 748), (40 + 1120 * progress, 748)], ACCENT, 2)
    c.text(40, 765, "All neurons and values come from the trained model. Only the strongest signals are lit.", MUTED, 11)
    return c.image.resize((W, H), Image.Resampling.LANCZOS)


def draw_network(trace, customer_id, left, out):
    """`left` is the real outcome. It appears only in the last frame."""
    columns, depth = places(trace), len(trace["layers"])
    steps = []

    def add(ms, title, detail, inputs=len(FEATURES), travel=(), glow=(), added=None):
        pad = lambda values: [*values, *[0] * (depth - len(values))]
        steps.append((ms, title, detail, {"inputs": inputs, "travel": pad(travel), "glow": pad(glow), "added": added}))

    text = ("Step 1: nine facts enter the network",
            "Each one is compared with the average customer. A brighter circle is further from the average.")
    for n in range(1, len(FEATURES) + 1):
        add(170 if n < len(FEATURES) else 2400, *text, inputs=n)
    for k, layer in enumerate(trace["layers"]):
        on, done = sum(value > 0 for value in layer), [1] * k
        text = (f"Step {k + 2}: {'each neuron mixes the facts' if k == 0 else 'the next layer combines those signals'}",
                f"A neuron multiplies, adds and decides: is my total above zero? Here {on} of {len(layer)} switch on." if k == 0
                else f"Its neurons do the same calculation with the results of the layer before. {on} of {len(layer)} switch on.")
        for t in np.linspace(.1, 1, 10):
            add(80, *text, travel=[*done, t], glow=done)
        for g in (.25, .5, .75):
            add(80, *text, travel=[*done, 1], glow=[*done, g])
        add(2600, *text, travel=[*done, 1], glow=[*done, .99])
    full = [1] * depth
    text = (f"Step {depth + 2}: the last neuron adds everything up",
            "Red signals push the risk up and blue signals push it down. A formula turns the total into a percentage.")
    for n in range(len(trace["push_order"]) + 1):
        add(1500 if n == 0 else 420 if n < 5 else 170, *text, travel=full, glow=full, added=n)
    alert = trace["risk"] >= trace["cutoff"]
    verdict = f"{'At or above' if alert else 'Below'} the cutoff of {trace['cutoff']:.1%}, so {'the network raises an alert' if alert else 'there is no alert'}."
    truth = f"This customer {'left' if left else 'stayed'}: the network {'was right' if alert == left else 'was wrong this time'}."
    add(1200, *text, travel=full, glow=full, added=len(trace["push_order"]))
    add(5500, f"Predicted risk: {trace['risk']:.1%}", f"{verdict} {truth}", travel=full, glow=full, added=len(trace["push_order"]))

    base, colors, frames = background(trace, columns, customer_id), palette(ACCENT), []
    for i, (_, title, detail, state) in enumerate(steps):
        frame = draw_frame(base, trace, columns, state, title, detail, (i + 1) / len(steps))
        frames.append(frame.quantize(palette=colors, dither=Image.Dither.NONE))
    frame.save(out / "mlp.png", optimize=True)
    frames[0].save(out / "mlp.gif", save_all=True, append_images=frames[1:], loop=0,
                   duration=[s[0] for s in steps], disposal=1, optimize=True)
