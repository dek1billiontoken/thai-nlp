# Synthetic multi-register Thai documents with sentence boundaries, written by Qwen3-8B (Apache-2.0) with vLLM.
# Output: $SYNTH_OUT (default synth.jsonl), one {"register", "topic", "sep", "sentences": [...]} per line.
import json, random, re, os, sys
from vllm import LLM, SamplingParams

N = int(os.environ.get("SYNTH_N", "8000"))
random.seed(int(os.environ.get("SYNTH_SEED", "7")))

REGISTERS = {
    "news": "ข่าวหนังสือพิมพ์ ภาษาทางการ",
    "breaking": "ข่าวด่วนสั้นๆ แบบพาดหัวและเนื้อข่าว",
    "academic": "บทคัดย่อหรือเนื้อหางานวิจัยทางวิชาการ",
    "legal": "ภาษากฎหมาย คำพิพากษา หรือมาตราในพระราชบัญญัติ อ้างเลขมาตราเป็นคำอ่าน",
    "government": "ประกาศหรือหนังสือราชการ",
    "fiction": "เรื่องสั้นหรือนิยาย มีบทบรรยายและบทสนทนาในเครื่องหมายคำพูด",
    "dialogue": "บทสนทนาระหว่างคนสองคนในชีวิตประจำวัน",
    "poem": "กลอนเปล่าหรือบทกวี แต่ละประโยคแบ่งเป็นหลายบรรทัด",
    "lyrics": "เนื้อเพลงไทย แบ่งเป็นท่อน",
    "social": "โพสต์โซเชียลมีเดีย ภาษาพูด ใช้คำลงท้าย ค่ะ ครับ จ้า นะ อาจมีอีโมจิ",
    "review": "รีวิวสินค้าหรือร้านอาหารจากลูกค้า",
    "forum": "กระทู้ถามตอบในเว็บบอร์ด",
    "recipe": "สูตรอาหารหรือวิธีทำทีละขั้นตอน",
    "manual": "คู่มือการใช้งานหรือคำแนะนำทางเทคนิค",
    "email": "อีเมลหรือจดหมายถึงเพื่อนร่วมงาน",
    "speech": "สุนทรพจน์หรือคำกล่าวเปิดงาน",
    "dhamma": "ธรรมะหรือคำสอนทางศาสนา",
    "sports": "บทบรรยายหรือรายงานการแข่งขันกีฬา",
    "history": "บทความประวัติศาสตร์หรือสารานุกรม",
    "health": "บทความสุขภาพหรือคำแนะนำทางการแพทย์",
    "kids": "นิทานสำหรับเด็ก",
    "chat": "ข้อความแชตสั้นๆ ระหว่างเพื่อน ภาษาพูดมาก",
    "subtitle": "บทพูดในภาพยนตร์หรือซีรีส์ ประโยคสั้นๆ ต่อกัน",
    "business": "รายงานธุรกิจหรือข่าวเศรษฐกิจ มีตัวเลข",
}
TOPICS = ["การเดินทางไปเชียงใหม่", "ราคาน้ำมัน", "ฟุตบอลไทยลีก", "การเลือกตั้งท้องถิ่น", "อาหารอีสาน", "โทรศัพท์มือถือรุ่นใหม่",
          "น้ำท่วมภาคใต้", "การศึกษาออนไลน์", "สัญญาเช่าบ้าน", "ภาษีเงินได้", "ความรักของวัยรุ่น", "แมวจรจัด", "ฝุ่น PM2.5",
          "ตลาดหุ้น", "วัดโบราณ", "เทศกาลสงกรานต์", "ปัญญาประดิษฐ์", "การปลูกข้าว", "โรคเบาหวาน", "การออกกำลังกาย",
          "รถไฟฟ้า", "ร้านกาแฟ", "การท่องเที่ยวทะเล", "ประวัติกรุงศรีอยุธยา", "แรงงานต่างด้าว", "สิทธิผู้บริโภค",
          "การสัมภาษณ์งาน", "ครอบครัว", "มิตรภาพ", "ความฝัน", "ฤดูฝน", "งานแต่งงาน", "การย้ายบ้าน", "เกมออนไลน์",
          "พลังงานแสงอาทิตย์", "ภาวะโลกร้อน", "ประกันสังคม", "การกู้เงิน", "ตลาดนัด", "ดนตรีลูกทุ่ง", "มวยไทย",
          "การรักษาฟัน", "วัคซีน", "หมาป่วย", "รถติด", "การทำบุญ", "การสอบเข้ามหาวิทยาลัย", "ข้าวมันไก่", "ทุเรียน",
          "การซื้อของออนไลน์", "คอนโดมิเนียม", "อุบัติเหตุบนถนน", "ศาลปกครอง", "การจดทะเบียนบริษัท", "ลิขสิทธิ์"]

def prompt(reg, topic, n):
    about = f"เรื่อง{topic}" if topic else "เรื่องอะไรก็ได้ที่เหมาะกับแนวนี้"
    return (f"เขียนข้อความภาษาไทยแนว{REGISTERS[reg]} {about} ยาว {n} ประโยค ให้เป็นธรรมชาติเหมือนคนไทยเขียนจริง "
            "ตอบเป็น JSON array ของสตริงเท่านั้น หนึ่งสตริงต่อหนึ่งประโยค ไม่ต้องมีคำอธิบายอื่น "
            "ถ้าประโยคแบ่งหลายบรรทัดให้ใช้ \\n ภายในสตริง เขียนประโยคตามที่คนไทยเขียนจริง จะมีหรือไม่มีเครื่องหมายวรรคตอนก็ได้")

jobs = []
for i in range(N):
    reg = random.choice(list(REGISTERS))
    jobs.append({"register": reg, "topic": random.choice(TOPICS) if random.random() < 0.5 else "", "n": random.choice([3, 4, 5, 6, 8, 10, 12])})

llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", quantization="fp8", max_model_len=3072, gpu_memory_utilization=0.92)
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template([{"role": "user", "content": prompt(j["register"], j["topic"], j["n"])}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for j in jobs]
sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1800, seed=1)
outs = llm.generate(texts, sp)
ok = 0
with open(os.environ.get("SYNTH_OUT", "synth.jsonl"), "w", encoding="utf-8") as f:
    for j, o in zip(jobs, outs):
        t = o.outputs[0].text.strip()
        m = re.search(r"\[.*\]", t, re.S)
        if not m:
            continue
        try:
            sents = json.loads(m.group(0))
        except Exception:
            continue
        sents = [s.strip() for s in sents if isinstance(s, str) and s.strip()]
        thai = sum(1 for s in sents for c in s if "฀" <= c <= "๿")
        cjk = any("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for s in sents for c in s)
        if len(sents) < 2 or thai < 40 or cjk:
            continue
        j = dict(j); j.pop("n"); j["sentences"] = sents
        f.write(json.dumps(j, ensure_ascii=False) + "\n"); ok += 1
print("kept", ok, "of", len(jobs), flush=True)
