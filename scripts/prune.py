from collections import Counter
import json, re

# canonical species key: Genus_species (Latin)
def sp_key(rec):
    return f"{rec.get('gen','unk')}_{rec.get('sp','unk')}".replace(' ', '_')

cnt = Counter(sp_key(r) for r in metadata)
keep = {s for s,c in cnt.items() if c >= MIN_REC}
metadata = [r for r in metadata if sp_key(r) in keep]
print(f'Keeping {len(keep)} species, {len(metadata)} recordings after pruning')
