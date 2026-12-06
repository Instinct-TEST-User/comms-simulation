# End-to-End Source Coding, AWGN Channel Simulation, and Hamming Error Correction with an Interactive Web Interface.

## Confirmed requirements

### 1. Input handling

- Accept arbitrary user-entered text and uploaded text files.
- Accept PNG and JPG images.

### 2. Text source coding

- Implement Shannon-Fano coding.
- Implement Huffman coding.
- Implement encoding and decoding for both algorithms.
- Calculate symbol probabilities.
- Display codewords, entropy, average code length, and compression efficiency.

**Clarification:** The assignment PDF literally uses the wording 'Shannon & Huffman'. Our agreed interpretation for implementation is Shannon-Fano and Huffman. Therefore, implement Shannon-Fano and Huffman, not a separate Shannon coding algorithm, unless explicitly requested later.

### 3. Image source coding

- Implement and visualize an educational JPEG compression pipeline: RGB-to-YCbCr conversion, 8×8 block splitting, discrete cosine transform (DCT), quantization, and entropy coding with Huffman coding.
- Display intermediate matrices and reconstructed images.
- Compare the quality of the original and reconstructed images.
- Implement the intermediate stages explicitly. A single image compression library call cannot substitute for the pipeline.

### 4. Noisy channel

- Implement AWGN (additive white Gaussian noise) or a clearly explained random bit or symbol error model induced by AWGN.
- Display noise effects and error positions.
- Support direct source decoding without error correction for comparison.

### 5. Hamming error correction

- Implement Hamming (7,4) initially and integrate it into the actual end-to-end transmission pipeline.
- Display detected errors and correction results.
- Report whether correction succeeded, failed, or partially succeeded.

### 6. Interactive web interface

- Provide a dashboard for both text and image inputs.
- Display intermediate processing stages.
- Compare original, corrupted, and corrected results.

### 7. Hard-copy report

- Explain the methodology.
- Document parameters, including the JPEG quantization matrix.
- Include sample outputs and test results.

### Required system flow

```text
User Input
→ Text Source Coding OR JPEG Image Coding
→ Hamming Encoder
→ AWGN Channel
→ Hamming Decoder
→ Source Decoder
→ Final Output and Dashboard
```

## Proposed decisions

- Python is the preferred implementation language.
- Streamlit is the proposed frontend framework.
- Both choices are provisional.

## Unresolved questions

- Which AWGN implementation or AWGN-induced error model will be used, and with what parameters?
- Is full JPEG standard compliance required? It has not been established as a requirement. The confirmed scope is an educational implementation aligned with the assignment.

## Development principles

- Work module by module and test each module before integration.
- Preserve a working version throughout development.
- Keep code modular and understandable.
- Prioritize assignment requirements over unnecessary features.
- Document important technical decisions.
