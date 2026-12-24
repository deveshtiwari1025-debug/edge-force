# EdgeForge

Run large AI models (including Mixture-of-Experts) on low-end laptops — one click, fully local, zero cost.

**Built for:** ASUS TUF Gaming A15, RTX 2050 (4 GB VRAM), 16 GB RAM, Windows 10

## Status

🚧 In development — milestone by milestone. See `docs/architecture.md` and `docs/notes/`.

## Milestones

| Milestone | Goal | Status |
|-----------|------|--------|
| M0 | Architecture document | Done |
| M1 | Hardware detection CLI + tests | Planned |
| M2 | llama.cpp runner wrapper | Planned |
| M3 | Model catalog + fit estimator | Planned |
| M4 | Desktop UI shell | Planned |
| M5 | Performance dashboard | Planned |
| M6 | Packaging, README, REPORT.md | Planned |

## Quick start (once code exists)

```bash
# Clone
git clone <your-repo-url>
cd edgeforge

# Copy env example
copy .env.example .env   # add any local settings here

# Run hardware detection (M1)
cargo run --bin hardware-detect
```

## Safety rules

- No API keys, tokens, or passwords in the repo. Use a local `.env` (git-ignored).
- No model weights committed to git. Models live in `models/` (git-ignored).
- Work on a git branch per milestone.

## License

MIT — see `LICENSE`.
