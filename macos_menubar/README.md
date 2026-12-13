# StrataBar (macOS Menu Bar Controller)

Lightweight native Swift/AppKit menu bar app (`LSUIElement=true`, no Dock icon, zero third-party dependencies) to start, stop, switch configs, and monitor a local Strata-Metal server.

## Build & Launch

```bash
./macos_menubar/build.sh --install --launch
```

- `--install`: copies `StrataBar.app` to `/Applications/StrataBar.app`
- `--launch`: opens `StrataBar.app` immediately

## Features

- Auto-attaches to an already-running server on the selected port (default `10101`) without interrupting it.
- Live status in the menu bar (`tok/s` while generating, RSS via `proc_pid_rusage`, zero-subprocess steady-state polling).
- Auto-discovers `.json` server configs (`gsq-phase4.json`, `gsq-phase3.json`, `config-t3.json`, etc.) with build tags and safe confirmation before interrupting active generation.
- Graceful `SIGTERM` shutdown so `MFlashKV` and persistent conversation spill flush cleanly.
- Quick links: Open Web UI, Copy API URL, Open Server Log, Compact Bar, Launch at Login, Quit (Keep Server) or Stop & Quit.
