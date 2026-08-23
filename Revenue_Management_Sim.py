"""
Airline Revenue Management Simulator
=====================================

Two Monte Carlo simulators from the newsvendor model of revenue management:

  1. Overbooking desk        -- how many extra seats to sell given no-show risk
  2. Booking limit /         -- how many seats to protect for a high fare class
     protection level

Run this file directly for an interactive matplotlib window with sliders:

    python revenue_management_sim.py

Or import the simulation functions to use in your own scripts / notebooks:

    from revenue_management_sim import simulate_overbooking, simulate_booking_limit

Requires: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button

N_SAMPLE = 3000  # simulated flights per run -- plenty smooth, still fast

# ---- palette (matches the web version) --------------------------------
BG      = "#0B1420"
PANEL   = "#101B2D"
GRID    = "#1C2A40"
TEXT    = "#E7ECF3"
MUTED   = "#7E93AC"
GOLD    = "#E8A33D"
SKY     = "#4FA8D8"
RED     = "#E2574C"
GREEN   = "#4CAF7D"


# ----------------------------------------------------------------------
# Core simulation logic (no plotting -- reusable on its own, fully vectorized)
# ----------------------------------------------------------------------

def draw_sample(n, dist, mean, std, rng=None):
    """Draw n non-negative integer samples from a Normal or Poisson distribution."""
    rng = rng or np.random.default_rng()
    if dist == "normal":
        raw = rng.normal(mean, std, n)
    elif dist == "poisson":
        raw = rng.poisson(mean, n)
    else:
        raise ValueError("dist must be 'normal' or 'poisson'")
    return np.clip(np.round(raw), 0, None).astype(int)


def simulate_overbooking(capacity, mean, std, dist, Co, Cu, q_range=None, sample=None):
    """
    Newsvendor overbooking simulation.

    Co = cost of denied boarding (overbooked too much)
    Cu = cost of an empty seat   (overbooked too little)
    """
    if sample is None:
        sample = draw_sample(N_SAMPLE, dist, mean, std)
    if q_range is None:
        max_q = int(mean + 4 * std) + 4
        q_range = np.arange(0, max_q + 1)

    # vectorized over the whole q_range at once: shape (len(q_range), N_SAMPLE)
    diff = q_range[:, None] - sample[None, :]
    cost = np.where(diff > 0, Co * diff, Cu * -diff)
    avg_cost = cost.mean(axis=1)

    best_idx = int(np.argmin(avg_cost))
    return {
        "critical_ratio": Cu / (Cu + Co),
        "best_q": int(q_range[best_idx]),
        "q_range": q_range,
        "avg_cost": avg_cost,
        "sample": sample,
    }


def simulate_booking_limit(capacity, rL, rH, meanH, stdH, dist, q_range=None, sample=None):
    """
    Booking limit / protection level simulation for two nested fare classes.

    Co = rL          (cost of over-protecting: one empty seat that could've sold low fare)
    Cu = rH - rL     (cost of under-protecting: turning away a high-fare customer)
    """
    if sample is None:
        sample = draw_sample(N_SAMPLE, dist, meanH, stdH)
    if q_range is None:
        q_range = np.arange(0, capacity + 1)

    Co, Cu = rL, rH - rL
    high_sold = np.minimum(sample[None, :], q_range[:, None])
    low_sold = capacity - q_range[:, None]
    avg_revenue = (high_sold * rH + low_sold * rL).mean(axis=1)

    best_idx = int(np.argmax(avg_revenue))
    best_q = int(q_range[best_idx])
    return {
        "critical_ratio": Cu / (Cu + Co),
        "best_q": best_q,
        "booking_limit": capacity - best_q,
        "q_range": q_range,
        "avg_revenue": avg_revenue,
        "sample": sample,
        "revenue_no_protection": capacity * rL,
    }


def _sanity_check():
    ob = simulate_overbooking(capacity=100, mean=8, std=2, dist="normal", Co=68, Cu=150)
    print(f"[Overbooking check]  slide answer: overbook 9   -> simulated: {ob['best_q']}")
    bl = simulate_booking_limit(capacity=100, rL=150, rH=400, meanH=30, stdH=6, dist="normal")
    print(f"[Booking limit check] slide answer: protect 32, limit 68 -> "
          f"simulated: protect {bl['best_q']}, limit {bl['booking_limit']}")


# ----------------------------------------------------------------------
# Interactive matplotlib dashboard
# ----------------------------------------------------------------------

def _style_axes(ax, title):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.title.set_color(TEXT)
    ax.title.set_fontsize(10)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.set_title(title)


def launch_dashboard():
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(12, 7.5), facecolor=BG)
    fig.suptitle("Airline Revenue Management Simulator", fontsize=15,
                 fontweight="bold", color=TEXT, x=0.32, y=0.97)
    fig.text(0.32, 0.935, "Monte Carlo newsvendor models, run live", fontsize=9,
              color=MUTED, ha="center")

    gs = fig.add_gridspec(1, 2, left=0.36, right=0.97, top=0.88, bottom=0.42, wspace=0.28)
    ax_curve = fig.add_subplot(gs[0])
    ax_mix = fig.add_subplot(gs[1])

    # ---- mode selector ----
    ax_mode = fig.add_axes([0.03, 0.88, 0.26, 0.08], facecolor=PANEL)
    mode_radio = RadioButtons(ax_mode, ["Overbooking", "Booking limit"],
                               activecolor=GOLD)
    for lbl in mode_radio.labels:
        lbl.set_color(TEXT)
        lbl.set_fontsize(9)
    ax_mode.set_title("Module", color=MUTED, fontsize=9, loc="left")

    # ---- two independent slider sets (avoids rebuilding sliders on toggle) ----
    def make_slider(y, label, lo, hi, val, step, color):
        ax = fig.add_axes([0.16, y, 0.20, 0.028], facecolor=GRID)
        s = Slider(ax, label, lo, hi, valinit=val, valstep=step,
                   color=color, initcolor="none")
        s.label.set_color(MUTED)
        s.label.set_fontsize(8)
        s.valtext.set_color(TEXT)
        s.valtext.set_fontsize(8)
        return s

    y0 = 0.34
    dy = 0.045
    ob_sliders = {
        "capacity": make_slider(y0 - 0*dy, "Capacity",              50, 400, 180, 10, SKY),
        "mean":     make_slider(y0 - 1*dy, "Avg no-shows",           1,  40,  14,  1, SKY),
        "std":      make_slider(y0 - 2*dy, "Std dev",                1,  12,   4,  1, SKY),
        "Co":       make_slider(y0 - 3*dy, "Denied-boarding cost", 100, 1500, 650, 10, GOLD),
        "Cu":       make_slider(y0 - 4*dy, "Empty-seat cost",       50, 1000, 220, 10, GOLD),
        "Q":        make_slider(y0 - 5*dy, "Seats overbooked (Q)",   0,  60,  14,  1, GREEN),
    }
    bl_sliders = {
        "capacity": make_slider(y0 - 0*dy, "Capacity",           50, 400, 150, 10, SKY),
        "rL":       make_slider(y0 - 1*dy, "Low fare (rL)",      50, 500, 180, 10, SKY),
        "rH":       make_slider(y0 - 2*dy, "High fare (rH)",    100, 1200, 520, 10, GOLD),
        "meanH":    make_slider(y0 - 3*dy, "Avg high-fare demand", 1, 200,  45,  1, GOLD),
        "stdH":     make_slider(y0 - 4*dy, "Demand std dev",       1,  30,   9,  1, GOLD),
        "Q":        make_slider(y0 - 5*dy, "Protection level (Q)", 0, 200,  45,  1, GREEN),
    }
    for s in bl_sliders.values():
        s.ax.set_visible(False)

    ax_reroll = fig.add_axes([0.16, 0.03, 0.20, 0.05])
    reroll_btn = Button(ax_reroll, "\u21bb  Simulate new season", color=PANEL, hovercolor=GRID)
    reroll_btn.label.set_color(TEXT)
    reroll_btn.label.set_fontsize(9)

    state = {"mode": "Overbooking", "seed": 0}
    cache = {"curve_key": None, "curve": None, "sample": None}

    # persistent artists, created once, updated in place (fast)
    (curve_line,) = ax_curve.plot([], [], color=GOLD, lw=2.2, zorder=3)
    best_vline = ax_curve.axvline(0, color=GREEN, ls="--", lw=1.4, zorder=2, label="optimal")
    your_vline = ax_curve.axvline(0, color=SKY, ls=":", lw=1.4, zorder=2, label="your setting")
    curve_legend = ax_curve.legend(fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    mix_bars = ax_mix.barh([0, 1, 2], [0, 0, 0], color=[RED, SKY, GREEN], height=0.55)
    ax_mix.set_yticks([0, 1, 2])

    def curve_params(mode):
        if mode == "Overbooking":
            return (mode, ob_sliders["capacity"].val, ob_sliders["mean"].val,
                    ob_sliders["std"].val, ob_sliders["Co"].val, ob_sliders["Cu"].val,
                    state["seed"])
        else:
            return (mode, bl_sliders["capacity"].val, bl_sliders["rL"].val,
                    bl_sliders["rH"].val, bl_sliders["meanH"].val, bl_sliders["stdH"].val,
                    state["seed"])

    def recompute_curve_if_needed():
        """Only re-runs the Monte Carlo simulation when a parameter that
        actually changes the curve has moved -- dragging Q alone is free."""
        mode = state["mode"]
        key = curve_params(mode)
        if key == cache["curve_key"]:
            return cache["curve"]

        rng = np.random.default_rng(1000 + state["seed"])
        if mode == "Overbooking":
            _, capacity, mean, std, Co, Cu, _ = key
            sample = draw_sample(N_SAMPLE, "normal", mean, std, rng=rng)
            res = simulate_overbooking(capacity, mean, std, "normal", Co, Cu, sample=sample)
        else:
            _, capacity, rL, rH, meanH, stdH, _ = key
            sample = draw_sample(N_SAMPLE, "normal", meanH, stdH, rng=rng)
            res = simulate_booking_limit(capacity, rL, rH, meanH, stdH, "normal", sample=sample)

        cache["curve_key"] = key
        cache["curve"] = res
        return res

    def redraw(_=None):
        mode = state["mode"]
        res = recompute_curve_if_needed()
        sample = res["sample"]

        if mode == "Overbooking":
            Q = ob_sliders["Q"].val
            y = res["avg_cost"]
            curve_line.set_data(res["q_range"], y)
            ax_curve.set_xlim(res["q_range"].min(), res["q_range"].max())
            pad = (y.max() - y.min()) * 0.08 + 1
            ax_curve.set_ylim(y.min() - pad, y.max() + pad)
            _style_axes(ax_curve, f"Expected cost vs. seats overbooked  |  CR = {res['critical_ratio']:.3f}")
            ax_curve.set_xlabel("Seats overbooked (Q)")
            ax_curve.set_ylabel("Avg cost / flight ($)")
            best_vline.set_xdata([res["best_q"], res["best_q"]])
            your_vline.set_xdata([Q, Q])
            best_vline.set_label(f"optimal Q = {res['best_q']}")
            your_vline.set_label(f"your Q = {int(Q)}")

            bumped = int((sample < Q).sum())
            empty = int((sample > Q).sum())
            exact = len(sample) - bumped - empty
            for bar, val, color in zip(mix_bars, [bumped, empty, exact], [RED, SKY, GREEN]):
                bar.set_width(val)
                bar.set_color(color)
            ax_mix.set_yticklabels(["Denied boarding", "Empty seats", "Exact fill"])
            ax_mix.set_xlim(0, len(sample))
            _style_axes(ax_mix, f"Outcome mix at Q = {int(Q)}  ({len(sample):,} flights)")

        else:
            Q = bl_sliders["Q"].val
            capacity = bl_sliders["capacity"].val
            rL, rH = bl_sliders["rL"].val, bl_sliders["rH"].val
            y = res["avg_revenue"]
            curve_line.set_data(res["q_range"], y)
            ax_curve.set_xlim(res["q_range"].min(), res["q_range"].max())
            pad = (y.max() - y.min()) * 0.08 + 1
            ax_curve.set_ylim(y.min() - pad, y.max() + pad)
            _style_axes(ax_curve, f"Expected revenue vs. protection level  |  CR = {res['critical_ratio']:.3f}")
            ax_curve.set_xlabel("Protection level (Q)")
            ax_curve.set_ylabel("Avg revenue / flight ($)")
            best_vline.set_xdata([res["best_q"], res["best_q"]])
            your_vline.set_xdata([Q, Q])
            best_vline.set_label(f"optimal Q = {res['best_q']}  (limit {capacity - res['best_q']})")
            your_vline.set_label(f"your Q = {int(Q)}  (limit {int(capacity - Q)})")

            high_sold = np.minimum(sample, Q).mean()
            unsold = np.clip(Q - sample, 0, None).mean()
            low_sold = capacity - Q
            for bar, val, color in zip(mix_bars, [high_sold, unsold, low_sold], [GOLD, RED, SKY]):
                bar.set_width(val)
                bar.set_color(color)
            ax_mix.set_yticklabels(["High-fare sold", "Protected unsold", "Low-fare sold"])
            ax_mix.set_xlim(0, capacity)
            _style_axes(ax_mix, f"Avg seat mix at Q = {int(Q)}  ({len(sample):,} flights)")

        ax_curve.legend(fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="upper right")
        fig.canvas.draw_idle()

    def on_mode_change(label):
        state["mode"] = label
        show_ob = label == "Overbooking"
        for s in ob_sliders.values():
            s.ax.set_visible(show_ob)
        for s in bl_sliders.values():
            s.ax.set_visible(not show_ob)
        redraw()

    def on_reroll(_):
        state["seed"] += 1
        redraw()

    for s in ob_sliders.values():
        s.on_changed(redraw)
    for s in bl_sliders.values():
        s.on_changed(redraw)
    mode_radio.on_clicked(on_mode_change)
    reroll_btn.on_clicked(on_reroll)

    redraw()
    plt.show()


if __name__ == "__main__":
    _sanity_check()
    print("\nLaunching interactive dashboard (close the window to exit)...")
    launch_dashboard()