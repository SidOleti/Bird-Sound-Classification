# Download and convert MP3 to wav files 
import subprocess, os
def safe_name(s):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s) or 'unk'

def dl_one(rec, session):
    url = rec.get("file") or ""
    if not url:
        # skip broken entry
        return

    # XC returns URLs like "//xeno-canto.org/12345/download"
    if url.startswith("//"):
        url = "https:" + url

    sp = sp_key(rec)
    out = MP3_DIR / sp / f"XC{rec['id']}_{safe_name(rec.get('en','unknown'))}.mp3"
    if out.exists():
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)

sess = requests.Session()
metadata = [r for r in metadata if r.get("file")]
print(f"After stripping broken rows: {len(metadata)} recordings")
with fut.ThreadPoolExecutor(max_workers=8) as ex:
    list(tqdm(ex.map(lambda r: dl_one(r, sess), metadata), total=len(metadata)))
print('Downloads complete')

def mp3_to_wav(mp3_path):
    mp3 = Path(mp3_path)
    rel = mp3.relative_to(MP3_DIR)
    wav = WAV_DIR / rel.with_suffix('.wav')
    wav.parent.mkdir(parents=True, exist_ok=True)
    if wav.exists():
        return wav
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(mp3),
           '-ar', '32000', '-ac', '1', '-sample_fmt', 's16', str(wav)]
    subprocess.run(cmd, check=True)
    return wav

mp3_files = list(MP3_DIR.rglob('*.mp3'))
with fut.ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
    list(tqdm(ex.map(mp3_to_wav, mp3_files), total=len(mp3_files)))
print('MP3→WAV done')
