def xc_search(query, page=1):
    params = {'query': query, 'page': page, 'key': API_KEY}
    r = requests.get(API_BASE, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def harvest(query):
    meta = []
    j = xc_search(query, 1)
    pages = int(j.get('numPages', 1))
    meta.extend(j['recordings'])
    for p in range(2, pages+1):
        time.sleep(0.3)
        meta.extend(xc_search(query, p)['recordings'])
    return meta

metadata = harvest(QUERY)
print(f'Fetched {len(metadata):,} recordings')

# save raw metadata
with MANIFEST.open('w', encoding='utf-8') as f:
    for rec in metadata:
        f.write(json.dumps(rec) + '\n')
