# Information Theory Lab

An interactive dashboard for the full transmission chain: source coding (Shannon-Fano or Huffman for text, JPEG for images), Hamming (7,4) channel coding, an AWGN channel, and two receivers that decode the same received bits, one with error correction and one without.

## Start it on Windows

Double-click **Start Project.bat** in this folder. It checks that Python is installed, creates the virtual environment, installs `requirements.txt` on the first run, then starts the dashboard and opens your browser.
It pauses with a readable message if anything fails; delete the `.venv` folder to reinstall the packages from scratch.

## Other ways to run

- PowerShell, step by step: `docs/INSTALLATION.md`.
- Tests: `python -m pytest -q`.
