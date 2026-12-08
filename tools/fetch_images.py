"""Download public Wikimedia Commons images (thumbnails, <=1280 px wide) for calibration/test sets.
Usage: python -I fetch_images.py OUTDIR KIND   (KIND = faces | text)
Writes OUTDIR/*.jpg and OUTDIR/manifest.json (title, url, query). Images are untrusted data: only
decoded with PIL, re-saved as plain JPEG."""
import io, json, os, sys, time, urllib.parse, urllib.request
from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
UA = "image-benchmark-fetch/0.1 (research script)"
QUERIES = {
    "faces": ["group photo people", "wedding guests", "family portrait", "students class photo", "conference participants",
              "team photograph members", "street portrait people", "crowd festival people", "people at party",
              "politicians meeting", "football team", "audience people", "tourists posing", "friends smiling",
              "choir members", "children playing", "interview portrait", "press conference"],
    "text": ["street sign", "shop sign storefront", "advertising poster", "newspaper page", "book page scan",
             "restaurant menu", "billboard advertisement", "road sign", "bus stop sign", "notice board",
             "railway station signage", "warning sign", "museum label", "store front lettering", "protest banner",
             "price list", "bookshelf spines", "license plate car", "graffiti lettering", "old book title page"],
}

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def main(out, kind, per_query=22):
    os.makedirs(out, exist_ok=True)
    manifest, seen = [], set()
    for q in QUERIES[kind]:
        params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": f"filetype:bitmap {q}",
                  "gsrnamespace": "6", "gsrlimit": str(per_query), "prop": "imageinfo", "iiprop": "url|size|mime",
                  "iiurlwidth": "1280"}
        try:
            data = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
        except Exception as e:
            print("query failed", q, e); continue
        for page in data.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            title, url = page.get("title"), ii.get("thumburl")
            if not url or title in seen or ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            if min(ii.get("width", 0), ii.get("height", 0)) < 400:
                continue
            seen.add(title)
            try:
                img = Image.open(io.BytesIO(get(url))); img.load(); img = img.convert("RGB")
            except Exception as e:
                print("skip", title, e); continue
            name = f"{len(manifest):04d}.jpg"
            img.save(os.path.join(out, name), quality=92)
            manifest.append({"file": name, "title": title, "url": url, "query": q, "size": img.size})
            time.sleep(0.4)
        print(q, len(manifest), flush=True)
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
