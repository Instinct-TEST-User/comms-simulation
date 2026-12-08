# Information Theory Lab

An interactive dashboard for the full transmission chain: source coding (Shannon-Fano or Huffman for text, JPEG for images), Hamming (7,4) or extended Hamming (8,4) channel coding, an AWGN channel, and two receivers that decode the same received bits, one with error correction and one without.

## Start it on Windows

Double-click **Start Project.bat** in this folder. It checks that Python is installed, creates the virtual environment, installs `requirements.txt` on the first run, then starts the dashboard and opens your browser.
It pauses with a readable message if anything fails; delete the `.venv` folder to reinstall the packages from scratch.

## Start it on macOS or Linux

`./run_lab.sh` in this folder starts the same dashboard. It runs from the `.venv` environment, so create that once first with the commands under "Running it from a terminal" below.

## Other ways to run

- PowerShell, step by step: `docs/INSTALLATION.md`.
- Tests: `python -m pytest -q`.

## Running it from a terminal

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

On Windows the interpreter lives in `.venv\Scripts\python.exe` instead of `.venv/bin/python`. Streamlit prints a local address (usually http://localhost:8501); open it in a browser.

## What is in the folder

```text
Start Project.bat      One-click launcher for Windows
run_lab.sh             Shell launcher for macOS and Linux
app.py                 Streamlit dashboard
theme.py               Visual layer, kept separate from the logic
infotheory/            Core library
  text_codec.py        Shannon-Fano and Huffman coding, UTF-8 handling
  image_codec.py       JPEG-style image codec with DC differential coding
  prefix.py            Shared prefix-code helpers
  hamming.py           Hamming (7,4) and (8,4) encode, decode, syndrome correction
  awgn.py              BPSK and AWGN channel
  frame.py             Frame format, CRC-32, strict and lenient parsing
  pipeline.py          End-to-end transmit_text / transmit_image
tests/                 Automated tests for each module and the app
docs/                  Report, installation notes, demo guide, figures
references/            Reference notes for the project (see below)
verify_run.py          Reproducible text run across several Eb/N0 values
render_outputs.py      Renders dashboard screenshots and the report figures
check_limits.py        Timing check for large uploaded images
```

## Documentation

- `PROJECT_BRIEF.md` - the requirements and the interpretation the team agreed on
- `ARCHITECTURE.md` - system flow, frame format, and the conventions used
- `docs/FINAL_REPORT.md` - the written report (also as PDF and DOCX)
- `docs/INSTALLATION.md` - setup detail
- `docs/DEMO_GUIDE.md` - walkthrough for demonstrating the dashboard
- `docs/CHANGES_V1.1.md` - what changed since the delivered version, with measured numbers

## References

`references/` lists the lecture material the project was built against. The lecture
PDFs and the assignment PDF are course material and are not included in this
repository, so links to them from `PROJECT_BRIEF.md`, `ARCHITECTURE.md` and
`references/README.md` will not resolve here.
