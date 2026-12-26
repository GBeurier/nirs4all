"""
ChartConfig - Configuration for chart appearance and behavior.

Provides font and figure sizes.
All parameters have sensible defaults for seamless usage.
"""
from dataclasses import dataclass


@dataclass
class ChartConfig:
    """Configuration for chart appearance and behavior.

    Provides font and figure sizes.
    All parameters have sensible defaults for seamless usage.

    Attributes:
        title_fontsize: Font size for titles (default: 14).
        label_fontsize: Font size for axis labels (default: 10).
        tick_fontsize: Font size for tick labels (default: 9).
        legend_fontsize: Font size for legend text (default: 9).
        figsize_small: Small figure size (default: (10, 6)).
        figsize_medium: Medium figure size (default: (12, 8)).
    """

    # Font settings
    title_fontsize: int = 14
    label_fontsize: int = 10
    tick_fontsize: int = 9
    legend_fontsize: int = 9

    # Figure sizes
    figsize_small: tuple = (10, 4)
    figsize_medium: tuple = (12, 8)

    def get_figsize(self, size: str = 'medium') -> tuple:
        """Get figure size by name.

        Args:
            size: Size name ('small', 'medium').

        Returns:
            Tuple of (width, height).
        """
        sizes = {
            'small': self.figsize_small,
            'medium': self.figsize_medium
        }
        return sizes.get(size, self.figsize_medium)
