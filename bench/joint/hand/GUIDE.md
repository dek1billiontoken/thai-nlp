# Hand-written Thai treebank sentences in the UD Thai-TUD style

Goal: new, original Thai sentences in the style of news reports and Wikipedia articles, each annotated by hand with
word boundaries, UPOS and a dependency tree, following the conventions of UD Thai-TUD exactly. They are training data
for a parser that must also work on news and Wikipedia text.

## Rules

1. Write every sentence yourself. Do not copy or closely paraphrase any real article, any sentence of the reference
   files, or any text you remember. Invent the facts: fictional people, places, companies and numbers are fine and
   preferred. Avoid real living persons in negative contexts.
2. Length like TUD: mostly 40 to 150 characters, some longer (up to ~250). Vary structure: relative clauses with ที่ /
   ซึ่ง, reported speech (กล่าวว่า, ระบุว่า), lists, numbers and dates, names with titles (นาย, นาง, ดร., พล.ต.อ.),
   abbreviations (จ., อ., ต., กทม.), passive with ถูก/โดน, serial verbs, coordination, parentheses, English names or
   loanwords, questions in interviews, etc.
3. Annotate in CoNLL-U, 10 tab-separated columns: ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC.
   LEMMA, XPOS, FEATS and DEPS are `_`. MISC is `SpaceAfter=No` when no space follows the token in `# text`, else `_`
   (the last token of a sentence also gets `SpaceAfter=No`).
4. Each sentence starts with `# sent_id = <your prefix>-<n>` and `# text = <the sentence>`, then the tokens, then one
   blank line. The FORMs joined (with a space where MISC is `_`) must equal `# text` exactly.
5. Exactly one token has HEAD 0 and DEPREL `root`. No cycles.
6. UPOS: NOUN VERB ADV ADP AUX PRON SCONJ PROPN CCONJ ADJ DET NUM PUNCT PART SYM (TUD uses no others).
   DEPREL (no subtypes): nmod obj advmod compound acl nsubj case root obl mark aux conj cc advcl amod ccomp det nummod
   punct cop flat clf fixed xcomp list dep orphan dislocated discourse appos csubj iobj parataxis expl vocative.

## TUD conventions you must follow (check the reference files when unsure)

TUD segments very finely: many common compounds are split into their parts, joined with `compound` to the first part.
Examples from TUD: เจ้า|หน้า|ที่ (NOUN, compound chain), จับ|กุม (VERB + compound), อาศัย|อยู่, ก่อ (VERB) + เหตุ
(obj). TUD is not consistent: พื้นที่ is mostly kept whole, so always follow the majority in TUD itself. **Before you decide how to split or tag any word you are not sure of, grep
`tud-train.conllu` for it** (e.g. `grep -P "\tประชา\t" tud-train.conllu | head`) and follow the majority
analysis. Consistency with TUD matters more than your own linguistic preference.

Frequent patterns in TUD:
- การ / ความ + verb: การ and ความ are NOUN, the verb is `acl` of them (การ ← เฟ้น acl).
- Relative ที่ / ซึ่ง / อัน: PRON, `nsubj` (or `obj`) of the relative clause verb; the verb is `acl` of the noun.
- ได้ / จะ / ต้อง / กำลัง / ควร / อาจ before a verb: AUX `aux`. เป็น / คือ as copula: AUX `cop` on the predicate noun.
- Prepositions ใน, ของ, ที่ (locative), กับ, จาก, ต่อ, โดย, ตาม: ADP `case` on the noun, which is `obl` of a verb or
  `nmod` of a noun.
- Numbers: NUM `nummod` of the noun or classifier; the classifier after a number is NOUN `clf` of the number's head
  pattern as in the references (e.g. 40 ← nummod of อายุ, ปี clf of 40). Check examples.
- Names: title NOUN (นาย), the name PROPN `nmod` of the title or `flat` for further name parts.
- Abbreviations like จ. อ. ต.: NOUN, the place name PROPN `nmod` of it.
- ว่า introducing reported speech: SCONJ `mark` on the head verb of the reported clause, which is `ccomp`.
- และ / หรือ / แต่: CCONJ `cc` on the second conjunct; the second conjunct is `conj` of the first.
- Clause linkers เมื่อ, ขณะ, หาก, ถ้า, เพราะ, เนื่องจาก, พอ: SCONJ `mark` on the verb of the subordinate clause (`advcl`).
- ๆ: PUNCT `punct`. Brackets, quotes, slashes: PUNCT `punct`.
- Sentence-final particles (ครับ, ค่ะ, นะ): PART `discourse`; question มั้ย/ไหม: ADV `advmod` as in TUD.

## Self-check

Run `python3 validate.py <your file>` and fix every error before you finish. Then reread each tree once: is the root
the main verb (or the predicate noun with `cop`)? Does every noun phrase attach to the right verb?
