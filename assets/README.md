# assets/

## species_info.csv

Facts for the species card: one row per class in `splits/classes.txt` (185 rows, same order).
The LLM only rewords these; it is told never to contradict them, so **they must be correct**.

| Column | Meaning |
|---|---|
| `species` | class name exactly as in `splits/classes.txt` (including LeafSnap's spellings, e.g. `aesculus_hippocastamon`) |
| `common_name` | English name shown on the card |
| `ontario_status` | `native` · `non-native` · `invasive` (the app maps these to the status line) |
| `notes` | leaf identification tip + Ontario context (range, species at risk, pests) |
| `verified` | `no` · `first-pass` · `yes` (see below) |
| `to_check` | for `first-pass` rows: the source used, or what still needs confirming |

> **⚠️ Verification is not finished (as of Dec 6, 2026).**
> All 185 rows were drafted from general knowledge, then checked against sources (VASCAN, Ontario
> species-at-risk pages, conservation-authority invasive lists): **102 rows `yes`**, 44 `first-pass` (source
> in `to_check`) and 39 still `no`. Rows 1–93 were reviewed by Allan; rows 94–185 by Akshayan (in progress).

**How to verify a row:** look the Latin name up on [VASCAN](https://data.canadensys.net/vascan) (Ontario =
native / introduced), the Ontario Invasive Plant Council (invasive?) and Ontario's Species at Risk list
(at-risk wording). Fix the row, set `verified = yes`, clear `to_check`. Edit in Google Sheets or a text editor,
not Excel (it can change the encoding and turn values like `1-2` into dates).
