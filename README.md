# End-to-End Information Transmission Simulator

An interactive Streamlit dashboard for an Information Theory course project. It takes
text or an image, source-codes it, sends the bits through a simulated noisy channel,
and shows what a receiver recovers with and without error correction.

## What the simulator does

- **Text source coding.** Shannon-Fano and Huffman coding over Unicode text, with
  symbol probabilities, codewords, entropy, average code length and coding efficiency.
- **Image source coding.** An educational JPEG-style pipeline written out stage by
  stage: RGB to YCbCr, 8x8 blocks, DCT, quantization, and Huffman entropy coding, with
  the intermediate matrices and the reconstructed image shown.
- **Framing.** The encoded bitstream is wrapped in a frame (magic, metadata, CRC-32)
  so the receiver is self-contained.
- **Channel.** BPSK over an additive white Gaussian noise channel at a chosen Eb/N0
  and seed, with the flipped bit positions shown.
- **Two receivers on the same received bits.** One decodes the data positions directly
  with no correction; the other runs Hamming (7,4) syndrome decoding first. Results
  report whether correction succeeded, failed, or partially succeeded, plus PSNR for
  images.

## Layout

```text
app.py                 Streamlit dashboard
theme.py               Visual layer, kept separate from the logic
infotheory/            Core library
  text_codec.py        Shannon-Fano and Huffman coding, UTF-8 handling
  image_codec.py       JPEG-style image codec
  prefix.py            Shared prefix-code helpers
  hamming.py           Hamming (7,4) encode, decode, syndrome correction
  awgn.py              BPSK and AWGN channel
  frame.py             Frame format, CRC-32, strict and lenient parsing
  pipeline.py          End-to-end transmit_text / transmit_image
tests/                 Automated tests for each module and the app
docs/                  Report, installation notes, demo guide, figures
references/            Reference notes for the project (see below)
verify_run.py          Reproducible text run across several Eb/N0 values
render_outputs.py      Renders dashboard screenshots and the report figures
check_limits.py        Timing check for large uploaded images
run_lab.sh             Launcher for the light look
run_signal.sh          Launcher for the dark look
```

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Then open the local address Streamlit prints (usually http://localhost:8501).
`run_lab.sh` and `run_signal.sh` do the same thing with a theme selected.

## Tests and checks

```bash
.venv/bin/python -m pytest tests
.venv/bin/python verify_run.py
```

## Documentation

- `PROJECT_BRIEF.md` - the requirements and the interpretation the team agreed on
- `ARCHITECTURE.md` - system flow, frame format, and the conventions used
- `docs/FINAL_REPORT.md` - the written report (also as PDF and DOCX)
- `docs/INSTALLATION.md` - setup detail
- `docs/DEMO_GUIDE.md` - walkthrough for demonstrating the dashboard

## References

`references/` lists the lecture material the project was built against. The lecture
PDFs and the assignment PDF are course material and are not included in this
repository, so links to them from `PROJECT_BRIEF.md`, `ARCHITECTURE.md` and
`references/README.md` will not resolve here.
