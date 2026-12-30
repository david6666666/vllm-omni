# vLive screen and voice · synthetic test artifacts

Functional browser checks for the vLive screen client. Both used a generated canvas (red to blue), synthetic Mandarin microphone input and an isolated muted Chrome instance with one live B300. The saved JPEGs are the actual transmitted views. No personal screen, microphone or account data was used. Local device behavior has not been measured.

- [Native conversation](native/) uses model-controlled listening and speaking.
- [Speech interruption](interrupt/) opts into server VAD and local playback cutoff. The third utterance was injected after detecting speech on the browser output bus. The second reply was interrupted.

In each folder, run.json includes prompt texts, checks and timing observations. events.jsonl contains sanitized event metadata. The response WAVs contain the received 24 kHz mono PCM chunks concatenated per response. These are model-generated outputs, not recordings of playback. Audio arriving after interruption may not have played. Network delays and playback gaps are not encoded as silence in these files. The conversation file contains visible captions.

The model was openbmb/MiniCPM-o-5_5 (b2edea784972888c43d42ce5c76d97ea5814d4b9). The server used vLLM-Omni bc44ccc33d57d7c3cdf4f701be1ea1b71cc0b0b1, vLLM 0.36.0 with the upstream MiniCPM-o 5.5 support backport and the single-GPU settings described in the PR. Only functional behavior is being asserted. Reproduce the scenario using the client README, substitute the recorded prompt texts and switch between the supplied screen images.
