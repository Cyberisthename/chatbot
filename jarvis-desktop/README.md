# J.A.R.V.I.S. desktop

A local JARVIS you can run on a Windows PC. It talks, keeps notes and reminders, remembers facts you teach it, and answers time, math, and unit questions on its own. If [Ollama](https://ollama.com) is running on the same PC, open questions go to that local model.

This is a desktop assistant. It is not the research models in the rest of this repository, and it does not claim to be sentient.

## Install on your PC

1. Download `JARVIS-for-Windows.zip`.
2. Unzip it.
3. Double-click `Install-JARVIS.bat`.

The installer copies JARVIS to `%LOCALAPPDATA%\JARVIS`, adds Desktop and Start Menu shortcuts, and opens the assistant. No administrator rights are required.

After that, open **JARVIS** from the Desktop or Start Menu.

## Use

- Type, or press **Talk to JARVIS**.
- Turn on **Listen for “Jarvis”** if you want the wake word. The browser will ask for the microphone.
- Voice replies use the PC's speech voices. A British English voice is preferred when Windows has one.

Examples:

- `what time is it`
- `12 miles to km`
- `what is 18 * 7`
- `my name is Alex`
- `remember that the workshop code is 19`
- `note buy solder`
- `remind me in 10 minutes to stretch`
- `what's the weather`

## Run without installing

From this folder:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-JARVIS.ps1
```

That starts a local server on `http://127.0.0.1:8742` and opens JARVIS.

## What stays on the PC

Notes, reminders, your name, and taught facts are stored in the browser profile on that machine. The Windows installer serves JARVIS only on `127.0.0.1`.
