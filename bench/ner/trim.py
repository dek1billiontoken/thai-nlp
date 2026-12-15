"""Python mirror of thai_nlp_core::ner_bert::trim_edges (same order of checks)."""
PAIRS = [("(", ")"), ('"', '"'), ("“", "”"), ("‘", "’"), ("[", "]")]
LEAD = ["ของ", "ใน"]
NONSTART = set("ัำ") | {chr(c) for c in range(0x0E34, 0x0E3B)} | {chr(c) for c in range(0x0E47, 0x0E4F)}
def sp(c): return c.isspace() or "\x1c" <= c <= "\x1f"
def trim(t, a, b):
    b = min(b, len(t))
    while a < b:
        w = t[a:b]; f, l = w[0], w[-1]
        if sp(f) or f in "-–": a += 1; continue
        if sp(l): b -= 1; continue
        if any(f == o and c not in w[1:] for o, c in PAIRS): a += 1; continue
        if any(l == c and o not in w[:-1] for o, c in PAIRS): b -= 1; continue
        for word in LEAD:
            k = len(word)
            if len(w) > k and w.startswith(word) and not (word == "ใน" and w.startswith("ในหลวง")) and w[k] not in NONSTART:
                a += k; break
        else:
            break
    return a, max(a, b)
def trim_all(text, ents):
    out = []
    for s, e, ty in ents:
        s2, e2 = trim(text, s, e)
        if s2 < e2: out.append([s2, e2, ty])
    return out
if __name__ == "__main__":
    for s, want in [("(20 ส.ค. 61","20 ส.ค. 61"),("-16 ม.ค.","16 ม.ค."),("ในประเทศไทย","ประเทศไทย"),("ของการรถไฟแห่งประเทศไทย","การรถไฟแห่งประเทศไทย"),
                    ("สำนักงาน (องค์การมหาชน)","สำนักงาน (องค์การมหาชน)"),("ทีดีอาร์ไอ)","ทีดีอาร์ไอ"),("“สยาม”","“สยาม”"),("สยาม”","สยาม"),
                    ("ในหลวง ร.10","ในหลวง ร.10"),("ใน","ใน"),(" กทม. ","กทม."),("(","")]:
        a, b = trim(s, 0, len(s)); assert s[a:b] == want, (s, s[a:b])
    print("same cases as the Rust test: ok")
