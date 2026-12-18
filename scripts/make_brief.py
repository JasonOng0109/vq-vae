"""Write MORNING_BRIEF.md from docs/brief.template.md with the placeholder rules of make_report.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_report import ROOT, load_context, render  # noqa: E402

if __name__ == "__main__":
    out = render((ROOT / "docs/brief.template.md").read_text(), load_context())
    (ROOT / "MORNING_BRIEF.md").write_text(out)
    print("wrote MORNING_BRIEF.md")
