"""``chart_utils`` can be the first import of a script."""

import subprocess
import sys


def test_chart_utils_can_be_imported_first():
    code = "from nirs4all.visualization.chart_utils import ChartAnnotator, ScoreNormalizer; ChartAnnotator({'title_fontsize': 9})"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
