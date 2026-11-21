"""Local direct QIN native CLI smoke; single real model recurrent layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qin.cli import main
main(["qwen38-native-token","--token-id","151644","--layers","1","--device","cuda"])
