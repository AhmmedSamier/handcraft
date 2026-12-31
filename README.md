# Handcraft

A quiet writing companion for any app's text box. It fixes your spelling and grammar as you type, using a model that runs on your own PC by default.

**Platform support:** Handcraft is Windows-only (x64). macOS/Linux adapter code exists in-tree but is not built, tested, or released.

## Features
- **Auto mode:** pause for a moment and Handcraft quietly fixes the sentence you just wrote, in place. Ctrl+Z (or `Ctrl+Alt+Z`) undoes it, and a small Undo chip stays for a few seconds.
- **A pill, not a window:** a thin, soft glass line that only grows when it has something to say. Drag it anywhere, hide it completely with `Ctrl+Alt+H`.
- **Fix**, **Rewrite** by instruction, and **Improve prompt** from the popup (`Ctrl+Alt+Space`).
- **Local or API:** the local model is the default. You can connect an API provider instead, and switching back is one click — from the tray menu or with `Ctrl+Alt+E`.
- **Non-English safety:** non-English text (including Hinglish and Devanagari) is left untouched.
- **Encrypted local cache:** identical requests return instantly from an encrypted SQLite cache.
- **Model manager:** resumable, SHA-256-verified downloads, local GGUF import and a recommendation that fits your hardware.

## Privacy
- With the **local model** (the default), every word is processed on your PC and nothing is sent anywhere.
- With an **API provider** connected, the text you fix (in auto mode, the sentence you just paused on) is sent to that provider. Auto mode only does this after you opt in, and only in the apps you allow. A small ring on the pill shows when the engine is a cloud one.
- Your API key is stored in the operating system's secret vault. It is never written to a settings file and is not passed on a command line.
- The only network traffic Handcraft makes is model downloads you start and, if you connect one, requests to your API provider. Both use the system's `curl`.
- Password fields and terminals are never read, apps running as administrator are left alone, and text/non-GDI clipboard content is restored after edits where possible; clipboard formats that cannot be copied as raw bytes (GDI-handle formats such as bitmaps/metafiles) may not be preserved.

## Shortcuts
All shortcuts except `Tab` can be customized in **Settings → Hotkeys**.

| Keys | What it does |
|---|---|
| `Ctrl+Alt+Space` | Open the popup for the selected text |
| `Ctrl+Alt+A` | Turn auto mode on or off |
| `Ctrl+Alt+P` | Pause or resume auto mode in the app you are typing in |
| `Ctrl+Alt+Z` | Undo the last automatic fix |
| `Ctrl+Alt+O` | Restore the original text |
| `Ctrl+Alt+H` | Hide or show the pill |
| `Ctrl+Alt+E` | Switch engine between API and Local |
| `Tab` | Accept a suggestion (only while one is showing) |

## Install
Download the installer or the portable zip from the [Releases](../../releases) page and check it against `SHA256SUMS.txt`. The build is unsigned, so Windows SmartScreen may warn: click **More info** then **Run anyway**.

Launching a second copy can wake/activate the running instance (it may take up to ~30 s).

On first run, Handcraft opens a setup wizard: pick the recommended local model for your PC or connect an API, then try a fix. You can skip it and reopen it any time from **Settings → About → Run setup again**.
