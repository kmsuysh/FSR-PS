"""Check the text font used in the paper's synthetic figures."""

from matplotlib import font_manager


def require_times_new_roman():
    """Fail clearly if Matplotlib would substitute a different font."""
    try:
        return font_manager.findfont(
            font_manager.FontProperties(family=["Times New Roman"]),
            fallback_to_default=False,
        )
    except ValueError as exc:
        raise RuntimeError(
            "The paper figures use Times New Roman. Install that font, restart "
            "Python, and run the plotting command again."
        ) from exc
