import re, os, urllib.request, hashlib
root = "x/headers"
seen, todo = set(), []
for dp, _, fs in os.walk(root):
    for f in fs:
        if f.endswith(".h"): todo.append(os.path.join(dp, f))
fetched = []
while todo:
    p = todo.pop()
    if p in seen: continue
    seen.add(p)
    for inc in re.findall(r'#include "(tensorflow/[^"]+)"', open(p, encoding="utf-8", errors="replace").read()):
        q = os.path.join(root, inc)
        if not os.path.exists(q):
            os.makedirs(os.path.dirname(q), exist_ok=True)
            url = "https://raw.githubusercontent.com/tensorflow/tensorflow/v2.16.1/" + inc
            try:
                data = urllib.request.urlopen(url).read()
            except Exception as e:
                print("MISSING upstream", inc, e); continue
            open(q, "wb").write(data); fetched.append((inc, hashlib.sha256(data).hexdigest()))
            todo.append(q)
for f in fetched: print(*f)
