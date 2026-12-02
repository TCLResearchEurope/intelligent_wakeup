# Topic: first-turn latency is an LLM prompt-cache problem

Author: architect. Sources: product e2e (`logs/speech-team/product.md`), gufo log excerpt cited there; pre-warm probe
`speech_eval/product/prefix_probe.py` → `reports/speech/data/product/prefix_probe.json` (pending at time of writing).

**Finding.** End of speech → first audio in the cascade is 3.0–3.8 s on the first turn of a new session, 2.2–2.5 s on
later turns, although the README measured 1.45 s on warm turns. gufo logs `cache_miss_reason=no_compatible_boundary`
(common_prefix 1145 tokens) for new sessions: the whole ~1.16k-token system+tools prompt is prefilled, ~1.5 s TTFT.
Speech engines are not the bottleneck there.

**Proposal (team-lead / architect).** Pre-warm: on session open and on `SPEECH_START`, send a `max_tokens` 0/1 request
with the exact prefix of the coming turn, so prefill overlaps the user's speech and the real turn hits the cache.
gufo serves one request at a time → skip while busy, cancel as soon as the real turn or a tool call needs the LLM.
Interface: `as_set_prewarm_cb` (`docs/speech-interface.md` §4a). Alternative server-side fix: a cache checkpoint at
the system+tools boundary in gufo.

**Status:** see `01-architecture.md` §5 for the measured gain once product's probe lands.
