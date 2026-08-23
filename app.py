"""
Airline Revenue Management Simulator (Streamlit)
=================================================

Two Monte Carlo simulators from the newsvendor model of revenue management:

  1. Overbooking desk        -- how many extra seats to sell given no-show risk
  2. Booking limit /         -- how many seats to protect for a high fare class
     protection level

Run with:

    streamlit run revenue_management_streamlit.py

Or import the simulation functions to use in your own scripts / notebooks:

    from revenue_management_streamlit import simulate_overbooking, simulate_booking_limit

Requires: streamlit, numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

N_SAMPLE = 3000  # simulated flights per run -- plenty smooth, still fast

# ---- palette (matches the earlier matplotlib/web versions) ------------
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
# Core simulation logic -- UNCHANGED from the matplotlib version.
# Same math, same critical-ratio logic, fully vectorized, importable on its own.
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
# Plotting helpers -- same visual language as the matplotlib dashboard
# ----------------------------------------------------------------------

def _style_axes(fig, ax, title, xlabel, ylabel):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def make_curve_fig(x, y, best_q, your_q, x_label, y_label, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, color=GOLD, lw=2.2, zorder=3)
    ax.axvline(best_q, color=GREEN, ls="--", lw=1.4, zorder=2, label=f"optimal Q = {best_q}")
    ax.axvline(your_q, color=SKY, ls=":", lw=1.4, zorder=2, label=f"your Q = {int(your_q)}")
    _style_axes(fig, ax, title, x_label, y_label)
    legend = ax.legend(fontsize=8, facecolor=PANEL, edgecolor=GRID, loc="best")
    for text in legend.get_texts():
        text.set_color(TEXT)
    fig.tight_layout()
    return fig


def make_mix_fig(labels, values, colors, x_max, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(labels, values, color=colors, height=0.55)
    ax.set_xlim(0, x_max)
    _style_axes(fig, ax, title, "", "")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Streamlit app
# ----------------------------------------------------------------------

def run_app():
    st.set_page_config(page_title="Airline Revenue Management Simulator", layout="wide")

    # minimal dark styling to match the matplotlib palette
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {BG}; }}
        section[data-testid="stSidebar"] {{ background-color: {PANEL}; }}
        h1, h2, h3, p, label, .stMarkdown {{ color: {TEXT}; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("\u2708\ufe0f Airline Revenue Management Simulator")
    st.caption("Monte Carlo newsvendor models, run live -- same math as the desktop dashboard.")

    if "seed" not in st.session_state:
        st.session_state.seed = 0

    mode = st.sidebar.radio("Module", ["Overbooking", "Booking limit"])
    st.sidebar.markdown("---")

    if st.sidebar.button("\U0001f504 Simulate new season"):
        st.session_state.seed += 1

    rng = np.random.default_rng(1000 + st.session_state.seed)

    if mode == "Overbooking":
        st.sidebar.subheader("Cabin & cost inputs")
        capacity = st.sidebar.slider("Capacity", 50, 400, 180, step=10)
        mean = st.sidebar.slider("Avg no-shows / flight", 1, 40, 14, step=1)
        std = st.sidebar.slider("No-show std deviation", 1, 12, 4, step=1)
        Co = st.sidebar.slider("Denied-boarding cost (Co, $)", 100, 1500, 650, step=10)
        Cu = st.sidebar.slider("Empty-seat cost (Cu, $)", 50, 1000, 220, step=10)
        max_q = int(mean + 4 * std) + 4
        Q = st.sidebar.slider("Seats overbooked (Q)", 0, max_q, min(14, max_q), step=1)

        sample = draw_sample(N_SAMPLE, "normal", mean, std, rng=rng)
        res = simulate_overbooking(capacity, mean, std, "normal", Co, Cu, sample=sample)

        col1, col2, col3 = st.columns(3)
        col1.metric("Critical ratio", f"{res['critical_ratio']:.3f}", help="Cu / (Cu + Co)")
        col2.metric("Recommended overbook", f"+{res['best_q']}", f"booking limit = {capacity + res['best_q']}")
        cost_here = res["avg_cost"][int(np.where(res['q_range'] == Q)[0][0])] if Q in res["q_range"] else np.nan
        col3.metric("Cost at your Q", f"${cost_here:,.0f}", "avg / flight")

        c1, c2 = st.columns(2)
        with c1:
            fig1 = make_curve_fig(
                res["q_range"], res["avg_cost"], res["best_q"], Q,
                "Seats overbooked (Q)", "Avg cost / flight ($)",
                "Expected cost vs. seats overbooked",
            )
            st.pyplot(fig1)
        with c2:
            bumped = int((sample < Q).sum())
            empty = int((sample > Q).sum())
            exact = len(sample) - bumped - empty
            fig2 = make_mix_fig(
                ["Denied boarding", "Empty seats", "Exact fill"],
                [bumped, empty, exact],
                [RED, SKY, GREEN],
                len(sample),
                f"Outcome mix at Q = {Q}  ({len(sample):,} flights)",
            )
            st.pyplot(fig2)

    else:
        st.sidebar.subheader("Fare class inputs")
        capacity = st.sidebar.slider("Capacity", 50, 400, 150, step=10)
        rL = st.sidebar.slider("Low fare (rL, $)", 50, 500, 180, step=10)
        rH = st.sidebar.slider("High fare (rH, $)", rL + 20, 1200, max(520, rL + 20), step=10)
        meanH = st.sidebar.slider("Avg high-fare demand", 1, capacity, min(45, capacity), step=1)
        stdH = st.sidebar.slider("Demand std deviation", 1, 30, 9, step=1)
        Q = st.sidebar.slider("Protection level (Q)", 0, capacity, min(45, capacity), step=1)

        sample = draw_sample(N_SAMPLE, "normal", meanH, stdH, rng=rng)
        res = simulate_booking_limit(capacity, rL, rH, meanH, stdH, "normal", sample=sample)

        col1, col2, col3 = st.columns(3)
        col1.metric("Critical ratio", f"{res['critical_ratio']:.3f}", help="Cu / (Cu + Co)")
        col2.metric("Recommended protection", res["best_q"], f"booking limit = {res['booking_limit']}")
        rev_here = res["avg_revenue"][int(np.where(res['q_range'] == Q)[0][0])] if Q in res["q_range"] else np.nan
        col3.metric("Revenue at your Q", f"${rev_here:,.0f}", f"vs. sell-all-low ${res['revenue_no_protection']:,.0f}")

        c1, c2 = st.columns(2)
        with c1:
            fig1 = make_curve_fig(
                res["q_range"], res["avg_revenue"], res["best_q"], Q,
                "Protection level (Q)", "Avg revenue / flight ($)",
                "Expected revenue vs. protection level",
            )
            st.pyplot(fig1)
        with c2:
            high_sold = np.minimum(sample, Q).mean()
            unsold = np.clip(Q - sample, 0, None).mean()
            low_sold = capacity - Q
            fig2 = make_mix_fig(
                ["High-fare sold", "Protected unsold", "Low-fare sold"],
                [high_sold, unsold, low_sold],
                [GOLD, RED, SKY],
                capacity,
                f"Avg seat mix at Q = {Q}  ({len(sample):,} flights)",
            )
            st.pyplot(fig2)

    st.markdown("---")
    st.caption(
        "Each module runs a Monte Carlo simulation instead of a single textbook calculation. "
        "The critical ratio (Cu / (Cu+Co)) sets the target service level; the \"recommended\" "
        "value is the Q that minimizes cost (overbooking) or maximizes revenue (protection level) "
        "across the simulated flights. Hit \"Simulate new season\" to re-roll the random draws."
    )


if __name__ == "__main__":
    run_app()
