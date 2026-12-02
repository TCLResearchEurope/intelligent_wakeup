# opencode → Intelligent Wakeup Sim

The box serves Qwen3.8 Flash-Next (gufo) as an OpenAI-compatible API at
`https://172.31.4.16/v1` (Caddy, API key required, 128k context). opencode runs on your
computer and does its file edits / shell commands there; the box only runs the model.

## Setup (on your computer)

```sh
npm i -g opencode-ai                                   # or: curl -fsSL https://opencode.ai/install | bash
mkdir -p ~/.config/opencode
curl -o ~/.config/opencode/iwsim-ca.crt http://172.31.4.16/ca.crt     # box's local CA
# copy clients/opencode/opencode.json from this repo to ~/.config/opencode/opencode.json
```

Add to your shell profile (`~/.zshrc` / `~/.bashrc`):

```sh
export IWSIM_API_KEY='<key from data/api_key on the box>'
export NODE_EXTRA_CA_CERTS="$HOME/.config/opencode/iwsim-ca.crt"
```

Then `opencode` in any project (`opencode run "..."` for one-shot tasks).

## Notes

* First run downloads opencode's provider package and model list; it can look stuck for a while.
* First request of a session prefills opencode's ~10k-token system prompt + tools (~9 s);
  later turns reuse gufo's prompt cache (0.2–0.4 s to first token).
* gufo serves one request at a time: a long coding turn delays the voice assistant's router,
  and the other way round.
* Key rotation: new key in `/etc/caddy/iwsim.env` (+ `data/api_key`), `sudo systemctl restart caddy`.
