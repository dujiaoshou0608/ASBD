"""PSNET dual-pointer training in the MOSS-compatible pressure environment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common'))
from pressure_training import main
if __name__=='__main__':main('psnet')
