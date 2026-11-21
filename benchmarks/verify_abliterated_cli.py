"""QIN native abliterated model CLI smoke, read-only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.cli import main
main(["status"])
main(["model-preflight"])
main(["abliterated-expert","--layer","0","--expert","99","--device","cuda"])
