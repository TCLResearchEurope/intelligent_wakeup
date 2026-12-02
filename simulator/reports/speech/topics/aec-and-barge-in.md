# Topic: echo cancellation and barge-in

Author: architect. Sources: product end-to-end runs (`logs/speech-team/product.md`, 2026-11-26 evening;
`/srv/llm/benchmarks/speech/product/runs/r1/cascade/summary.json`), fix commit 8a15915.

**Findings (cascade, EN).**
- Loudspeaker, no AEC (echo at −12 dB): the assistant interrupts itself after its first words and transcribes its own
  speech as user turns ("The bicycle.", "Yes."). With residual echo at −42 dB (what a good AEC delivers) it works.
- Barge-in stops playback 0.53 s after the user starts talking (good), but the LLM kept generating the old reply and
  the new question queued behind it → fixed in 8a15915 (generation abandoned on barge-in).
- A backchannel ("Mm-hmm") during the answer kills the answer; ASR gives "M.M.H" and the reply asks what it meant.
- The UI default "mute mic while assistant speaks" hides all of this but disables barge-in entirely.

**Design consequences** (adopted in `docs/speech-interface.md`):
1. AEC is a hard requirement for a loudspeaker product: either the device audio HAL provides it, or
   `libiwsim_speech` runs WebRTC AEC3 with the played TTS audio as far-end reference (`as_asr_push_reference`).
2. Barge-in is a *confirmed* event (`AS_EV_BARGE_IN`: ≥300 ms speech and a recognized word / non-backchannel), not raw VAD
   onset; backchannels get their own event and do not create a user turn.
3. On barge-in the caller cancels TTS *and* the LLM generation, and truncates the assistant turn in history to what
   was actually spoken (`as_tts_cancel` returns the spoken text offset).
4. Duplex models (MiniCPM-o) handle backchannels and overlap natively — the strongest UX argument for the hybrid
  mode; the cascade has to approximate it with (2).

**Unmeasured:** AEC3 quality on the actual box speaker/mic geometry; barge-in false-trigger rate in ZH.
