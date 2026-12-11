"""Write a compact vector PDF from the already formatted cells of a result table."""

from pathlib import Path

import matplotlib.pyplot as plt


def save_table_pdf(path, columns, rows):
    rows = list(rows)
    if not columns or not rows or any(len(row) != len(columns) for row in rows):
        raise ValueError("A result table needs headers and equally sized, nonempty rows.")
    cells = [list(columns), *rows]
    # Size columns to their longest entry, including an explanatory row label.
    widths = [max(len(str(cell)) for cell in values) + 3 for values in zip(*cells)]
    total_width = sum(widths)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(max(3.0, 0.082 * total_width),
                                        0.22 * len(cells) + 0.16))
        try:
            ax.set_axis_off()
            table = ax.table(cellText=rows, colLabels=columns, cellLoc="right",
                             colWidths=[width / total_width for width in widths],
                             bbox=[0, 0, 1, 1])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            for (r, c), cell in table.get_celld().items():
                cell.visible_edges = "TB" if r == 0 else ("B" if r == len(rows) else "")
                cell.set_linewidth(0.55)
                cell.PAD = 0.04
                cell.get_text().set_ha("left" if c == 0 else "right")
            fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.05)
        finally:
            plt.close(fig)
