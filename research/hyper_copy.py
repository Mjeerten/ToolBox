"""Does copying traders work? Hyperliquid (every account is public). Fetches a random sample of leaderboard accounts that traded for real
plus copy vaults, with their profit history; analysis elsewhere. Nothing is picked on results here: sampling = random by seed among accounts
with >= $1M all-time volume (losers included as far as Hyperliquid lists them).
python -m research.hyper_copy OUT [minutes]"""
import gzip
import json
import random
import sys
import time
import urllib.request

OUT, MIN = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20
MINVOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e6


def req(url, body=None, tries=5):
    for k in range(tries):
        try:
            r = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                       headers={"Content-Type": "application/json", "User-Agent": "copy-trading research"})
            return json.load(urllib.request.urlopen(r, timeout=60))
        except Exception as e:  # noqa
            print(url[-30:], str(e)[:80], flush=True)
            time.sleep(5 * (k + 1))
    return None


def main():
    lb = req("https://stats-data.hyperliquid.xyz/Mainnet/leaderboard")
    rows = lb["leaderboardRows"]
    print("leaderboard rows", len(rows), json.dumps(rows[0])[:500])
    va = req("https://stats-data.hyperliquid.xyz/Mainnet/vaults")
    print("vaults", len(va or []), json.dumps((va or [None])[0])[:700])
    vol = lambda r: float(dict(r["windowPerformances"])["allTime"]["vlm"])
    pool = [r for r in rows if vol(r) >= MINVOL]
    print("pool", MINVOL, len(pool))
    random.Random(1).shuffle(pool)
    with gzip.open(OUT + "/leaderboard.json.gz", "wt") as f:
        json.dump([[r["ethAddress"], r["accountValue"], r["windowPerformances"]] for r in rows], f)
    with gzip.open(OUT + "/vaults.json.gz", "wt") as f:
        json.dump(va, f)
    t0, got = time.time(), {}
    for r in pool:
        if time.time() - t0 > MIN * 60:
            break
        a = r["ethAddress"]
        p = req("https://api.hyperliquid.xyz/info", {"type": "portfolio", "user": a}, 3)
        if p:
            d = dict(p)
            got[a] = {k: d[k] for k in ("allTime", "perpAllTime") if k in d}
        if len(got) == 1:
            print(json.dumps(p)[:900])
        time.sleep(1.05)                       # within the API's published limit (1,200 weight a minute, 20 a call)
    with gzip.open(OUT + "/portfolios.json.gz", "wt") as f:
        json.dump(got, f)
    print("portfolios", len(got))


main()
