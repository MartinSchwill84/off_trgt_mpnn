"""pubstyle.py - one matplotlib style for all publication figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

MM = 1 / 25.4
COL1 = 86 * MM    # single column width in inches
COL2 = 178 * MM   # double column width in inches

INK, GRAY, LIGHT = "#1A1A1A", "#6E6E6E", "#C9C9C9"
PALETTE = {"blue": "#2B5C8A", "orange": "#D1783A",
           "teal": "#3C8D83", "plum": "#8C5A8F"}
PALETTE_LIST = list(PALETTE.values())


def apply():
    mpl.rcParams.update({
        # output
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600,            # only affects rasterized layers
        "figure.constrained_layout.use": True,
        # text
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "mathtext.default": "regular",
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        # axes
        "axes.linewidth": 0.6, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        # marks
        "lines.linewidth": 1.0, "lines.markersize": 3,
        "axes.prop_cycle": cycler(color=PALETTE_LIST),
        "legend.frameon": False,
    })


def panel_letter(ax, letter):
    """Bold lowercase panel letter above the top-left corner of an axes."""
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="left", va="bottom")


def save_pdf(fig, path):
    """Fixed-size vector PDF. Never use bbox_inches='tight' here."""
    fig.savefig(path, format="pdf")
    plt.close(fig)
