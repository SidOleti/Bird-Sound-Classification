#Run the following command after creating a Xeno Canto account and receiving a key:
#os.environ["XC_KEY"] = "[XC KEY HERE]"

from pathlib import Path
import os, json, math, time, requests, concurrent.futures as fut
from tqdm.auto import tqdm

#user tweaks
QUERY       = 'type:song cnt:India q:A len:2-180 seen:yes'  # Xeno‑Canto query string
MIN_REC     = 5      # keep species with at least this many recordings
STRIDE_SEC  = 2.5     # window stride
WIN_SEC     = 5.0     # window length

ROOT        = Path.home() / 'xc'            # everything under ~/xc
MP3_DIR     = ROOT / 'mp3'
WAV_DIR     = ROOT / 'wav'
SPECS_DIR   = ROOT / 'specs'
MANIFEST    = ROOT / 'metadata.jsonl'

for d in (MP3_DIR, WAV_DIR, SPECS_DIR):
    d.mkdir(parents=True, exist_ok=True)

API_BASE = 'https://xeno-canto.org/api/3/recordings'
API_KEY  = os.getenv('XC_KEY')
assert API_KEY, 'XC_KEY not set in environment!'
