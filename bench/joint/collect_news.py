"""Stream FineWeb-2 tha_Thai parquet row groups remotely; keep pages from Thai news sites (text, url).

    python collect_news.py fw_news.jsonl 20000

FineWeb-2 is ODC-By. The nine source articles of UD_Thai-TDT (SKIP) are left out by URL.
"""
import json, re, sys
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
NEWS = ["thestandard.co", "dailynews.co.th", "khaosod.co.th", "matichon.co.th", "matichonweekly.com", "thaipost.net",
        "thairath.co.th", "bangkokbiznews.com", "prachachat.net", "posttoday.com", "mgronline.com", "thaipbs.or.th",
        "pptvhd36.com", "workpointtoday.com", "springnews.co.th", "naewna.com", "siamrath.co.th", "tnnthailand.com",
        "amarintv.com", "nationtv.tv", "voicetv.co.th", "isranews.org", "hfocus.org", "komchadluek.net",
        "thansettakij.com", "sanook.com/news", "news.ch3plus.com", "mcot.net", "prachatai.com", "bbc.com/thai",
        "thaigov.go.th", "prd.go.th", "bot.or.th", "thaipr.net", "infoquest.co.th", "ryt9.com"]
SKIP = ["thestandard.co/glo-repeat-not-selling-3-digits", "dailynews.co.th/news/2059100", "khaosod.co.th/politics/news_9913301",
        "matichon.co.th/politics/news_5352797", "matichon.co.th/weekly/hot-news/article_656016",
        "matichonweekly.com/hot-news/article_656027", "thaipost.net/politics-news/842177",
        "thairath.co.th/news/politic/2651053", "thairath.co.th/news/politic/2878514"]
out, want = sys.argv[1], int(sys.argv[2])
fs = HfFileSystem()
n = 0
with open(out, "w", encoding="utf-8") as fo:
    for shard in ["000_00000", "001_00000", "002_00000", "003_00000"]:
        f = pq.ParquetFile(fs.open(f"datasets/HuggingFaceFW/fineweb-2/data/tha_Thai/train/{shard}.parquet", "rb", block_size=2**24))
        for g in range(f.num_row_groups):
            t = f.read_row_group(g, columns=["text", "url"]).to_pydict()
            for text, url in zip(t["text"], t["url"]):
                u = url or ""
                if any(d in u for d in NEWS) and not any(s in u for s in SKIP):
                    fo.write(json.dumps({"url": u, "text": text}, ensure_ascii=False) + "\n"); n += 1
            print(shard, g, f.num_row_groups, n, flush=True)
            if n >= want:
                raise SystemExit(0)
