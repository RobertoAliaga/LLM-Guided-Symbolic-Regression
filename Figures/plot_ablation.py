"""Ablation summary: components in the loop and iterations until termination.

Edit CONFIGS below; nothing else needs changing.

    python plot_ablation.py --out Figures/ablation.pdf
"""
import argparse
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42})

BUDGET = 12
BLUE, GREEN, RED = "#156082", "#4EA72E", "#c0392b"
ORANGE, GREY, PURPLE = "#e8740c", "#808080", "#6a4c93"
GREEN_LIGHT = "#95ca82"      # the smaller model, a step lighter than Qwen3-14B

# label, bold?, (SR chip, LLM chip, extra chip) -- None draws a greyed placeholder
# runs: iterations until termination; None marks a run that never converged
CONFIGS = [
    dict(label="ADoK-S (baseline)", bold=False, colour=RED,
         chips=("SR", None, None), placeholders=("", "No LLM", ""),
         runs=[3, 4, 5, 7, 8, 8, 8, 10, 10, None]),
    dict(label="DASyR-LLM (full)", bold=True, colour=BLUE,
         chips=("SR", "Qwen3-14B", None), placeholders=("", "", ""),
         runs=[1, 1, 1, 1, 1, 1, 1, 2, 2, 3]),
    dict(label="ADoK-S, three SR repetitions", rule=True, bold=False, colour=RED,
         chips=("SR $\\times$3", None, None), placeholders=("", "No LLM", ""),
         runs=[4, 4, 5, 9, 9]),
    dict(label="Smaller LLM (Qwen3-8B)", rule=True, bold=False, colour=GREEN,
         chips=("SR", "Qwen3-8B", None), placeholders=("", "", ""),
         runs=[1, 2, 3, 3, 5]),
    dict(label="No critique", bold=False, colour=GREEN,
         chips=("SR", "Qwen3-14B", "No critique"), placeholders=("", "", ""),
         runs=[1, 2, 3, 3, 6]),
    dict(label="Less-informed prompt, level 1", rule=True, bold=False, colour=PURPLE,
         chips=("SR", "Qwen3-14B", "No example"), placeholders=("", "", ""),
         runs=[1, 1, 2, 3, 3]),
    dict(label="Less-informed prompt, level 2", bold=False, colour=PURPLE,
         chips=("SR", "Qwen3-14B", "No description"), placeholders=("", "", ""),
         runs=[1, 2, 2, 4, 4]),
    dict(label="Less-informed prompt, level 3", bold=False, colour=PURPLE,
         chips=("SR", "Qwen3-14B", "No reaction"), placeholders=("", "", ""),
         runs=[1, 1, 2, 3, 6]),
    dict(label="LLM only, with data", rule=True, bold=False, colour=ORANGE,
         chips=(None, "Qwen3-14B", "Raw data"), placeholders=("No SR", "", ""),
         runs=[1, 6, 7]),
    dict(label="LLM only, without data", bold=False, colour=GREY,
         chips=(None, "Qwen3-14B", None), placeholders=("No SR", "", ""),
         runs=[6, 12, None]),
]
# SR and LLM chips keep their own colour; the condition chip in the third slot
# takes the colour of the row's markers, so chip and points read as one group.
CHIP_COLOUR = {"SR": BLUE, "SR $\\times$3": BLUE, "Qwen3-8B": GREEN_LIGHT}
FS = 14          # base font size; everything scales from here
FS_HEAD = FS + 2.5   # the three column headers


def chip(ax, x, y, w, text, colour, filled=True):
    """A square-cornered tag: the colour at 10% opacity inside, full strength on
    the rule and the text."""
    face = (*to_rgb(colour), 0.10) if filled else "none"
    ax.add_patch(plt.Rectangle((x, y - 0.26), w, 0.52, linewidth=1.4, facecolor=face,
                               edgecolor=colour if filled else "#cccccc", zorder=3))
    if text:
        ax.text(x + w / 2, y, text, ha="center", va="center", zorder=4, fontsize=FS - 2,
                fontweight="bold", color=colour if filled else "#9a9a9a")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="ablation.pdf")
    args = p.parse_args()

    n = len(CONFIGS)
    fig, (axc, axt) = plt.subplots(
        1, 2, figsize=(13.5, 0.70 * n + 1.3), gridspec_kw=dict(width_ratios=[2.1, 2.0], wspace=0.0))

    for ax in (axc, axt):
        ax.set_ylim(n - 0.4, -0.9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    # ---- left: labels and the chips ---------------------------------
    axc.set_xlim(0, 1)
    axc.set_yticks([])
    axc.set_xticks([])
    axc.text(0.0, -0.85, "Configuration", fontsize=FS_HEAD, fontweight="bold", va="center")
    axc.text(0.69, -0.85, "Components in the loop", fontsize=FS_HEAD, fontweight="bold",
             va="center", ha="center")
    for i, c in enumerate(CONFIGS):          # hairline between groups of rows
        if c.get("rule"):
            axc.plot([0.0, 1.0], [i - 0.5] * 2, color="#cccccc", lw=0.7, clip_on=False,
                     zorder=1)
            axt.plot([0.3, BUDGET + 0.7], [i - 0.5] * 2, color="#cccccc", lw=0.7,
                     clip_on=False, zorder=1)
        axc.text(0.0, i, c["label"], fontsize=FS - 1, va="center",
                 fontweight="bold" if c["bold"] else "normal")
        x = 0.395
        for slot, (text, ph) in enumerate(zip(c["chips"], c["placeholders"])):
            w = (0.13, 0.215, 0.195)[slot]
            if text:
                colour = c["colour"] if slot == 2 else CHIP_COLOUR.get(text, GREEN)
                chip(axc, x, i, w, text, colour, filled=True)
            elif ph:                              # the component is absent and worth saying
                chip(axc, x, i, w, ph, "#c8c8c8", filled=False)
            x += w + 0.025

    # ---- right: the timeline ----------------------------------------
    axt.set_xlim(0.3, BUDGET + 0.7)
    axt.set_yticks([])
    axt.set_xticks(range(1, BUDGET + 1))
    axt.tick_params(labelsize=FS - 1)
    axt.text((0.3 + BUDGET + 0.7) / 2, -0.85, "Iterations until termination", fontsize=FS_HEAD,
             fontweight="bold", va="center", ha="center")
    for x in range(1, BUDGET + 1):             # one light rule per iteration
        axt.plot([x, x], [-0.45, n - 0.42], color="#dddddd", lw=0.8, zorder=1, clip_on=False)
    axt.plot([0.6, BUDGET + 0.4], [n - 0.42] * 2, color="#333333", lw=0.9, clip_on=False,
             zorder=2)
    for x in range(1, BUDGET + 1):
        axt.plot([x, x], [n - 0.42, n - 0.36], color="#333333", lw=0.9, clip_on=False, zorder=2)
    axt.plot([BUDGET, BUDGET], [-0.42, n - 0.42], color="#999999", lw=0.9, ls=(0, (4, 3)),
             zorder=1, clip_on=False)
    axt.text(BUDGET, -0.55, "Budget", color="#666666", fontsize=FS - 3, ha="center",
             va="center")

    for i, c in enumerate(CONFIGS):
        done = [r for r in c["runs"] if r is not None]
        spread = {}
        failed = False
        for r in c["runs"]:
            x = BUDGET if r is None else r
            k = spread.get(x, 0)
            spread[x] = k + 1
            dy = 0.0 if k == 0 else (0.17 * ((k + 1) // 2) * (1 if k % 2 else -1))
            if r is None:
                axt.plot(x, i + dy, marker="x", ms=7, mew=1.8, color=RED, zorder=6)
                failed = True
            else:
                axt.plot(x, i + dy, "o", ms=6.5, mfc="white", mec=c["colour"], mew=1.4, zorder=5)
        if len(done) > 1:
            m = sum(done) / len(done)
            axt.plot([m, m], [i - 0.26, i + 0.26], color=c["colour"], lw=2.2, solid_capstyle="butt",
                     zorder=4)

    # legend below the iteration numbers, in axes fractions so it clears the ticks
    tr, yl = axt.transAxes, -0.085
    x0 = 0.17                      # start, so the three items sit centred under the panel
    axt.plot(x0 + 0.00, yl, "o", ms=6.5, mfc="white", mec="#555555", mew=1.4, transform=tr,
             clip_on=False)
    axt.text(x0 + 0.025, yl, "One run", fontsize=FS - 2, va="center", color="#333333",
             transform=tr)
    axt.plot([x0 + 0.17, x0 + 0.17], [yl - 0.014, yl + 0.014], color="#555555", lw=2.2,
             solid_capstyle="butt", transform=tr, clip_on=False)
    axt.text(x0 + 0.195, yl, "Mean", fontsize=FS - 2, va="center", color="#333333", transform=tr)
    axt.plot(x0 + 0.31, yl, marker="x", ms=7, mew=1.8, color=RED, transform=tr, clip_on=False)
    axt.text(x0 + 0.335, yl, "Did not converge within the budget", fontsize=FS - 2, va="center",
             color="#333333", transform=tr)

    fig.subplots_adjust(left=0.012, right=0.995, top=0.93, bottom=0.12)
    fig.savefig(args.out, bbox_inches="tight")
    print("written", args.out)


if __name__ == "__main__":
    main()