# Topic: Chinese CER depends on how numerals are scored

Author: architect (from data/asr). Sources: `reports/speech/03-latency-quality.md` §2 (scoring rule v3),
`logs/speech-team/data.md`.

data found that recognizers with inverse text normalization (ITN) write "20分钟" while references spell "二十分钟";
on cmd-synth-zh 72 of 170 errors were such mismatches. asr's rule v3 normalizes both sides: NFKC → trad→simp →
`H:MM` → `H点MM` → every Arabic number spelled out with cn2an (years digit by digit, decimals, percentages,
negatives) → 两→二, 〇→零 → punctuation dropped → one token per CJK char / Latin word. SenseVoice now runs ITN-off.

Effect on smoke-zh CER: SenseVoice 6.66 → 5.76, Paraformer 7.60 → 7.34, Zipformer 8.71 → 8.45, Qwen3-ASR-0.6B
4.58 → 4.31, FLM Whisper-turbo 18.80 → 17.99, FLM r2t2 5.72 → 5.83. Ranking unchanged, but absolute numbers moved up
to 0.9 pt — enough to mislead a comparison against published CERs scored differently.

For BU acceptance: specify the ZH scoring normalization in the test spec (or ship the scorer); known remaining gap:
digit strings (phone/order numbers) are read as quantities on both sides. For the product, the ASR output format
(ITN on/off) must match what the LLM prompt expects — numbers as digits are easier for tools.
