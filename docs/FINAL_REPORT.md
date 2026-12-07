# End-to-End Information Transmission

**Source coding, BPSK over AWGN, and Hamming (7,4) error correction**

Final project report  
Information Theory  
December 2026

Code checkpoint  
`35628ccf26700c724e8d8b9638717e8c586a4c5d`

<!-- page -->

## Abstract

This project implements an interactive communication simulator for text and images. It combines lossless Shannon-Fano and Huffman coding for Unicode text, an educational JPEG-style image compressor, and a common framed bitstream. The channel uses binary phase-shift keying (BPSK) with additive white Gaussian noise (AWGN). The receiver compares a clean reference, an uncoded noisy reception, and a Hamming (7,4) coded reception. The dashboard exposes intermediate source and channel data, error-correction outcomes, and reconstruction quality. In a reproducible mixed-language text run at 5 dB Eb/N0 with seed 1, Huffman coding and the frameless dashboard path, five raw channel errors left one wrong character in the directly decoded text, and Hamming (7,4) corrected it so the coded output matched the input exactly. On a synthetic image, raising quality from 35 to 85 improved PSNR from 33.29 to 44.09 dB while increasing the source payload from 5,491 to 9,073 bits. All 184 automated tests pass on the current build.

## 1. Objectives and assignment scope

The assignment requests interactive text and image input, source coding and reconstruction, a noisy channel with direct reception, Hamming error correction, and visual evidence of intermediate and final outputs. It also requests a hard-copy report with methodology, parameters, and sample and test outputs [1, pp. 1–3]. The project objectives are to:

- Encode and reconstruct text while preserving its Unicode code points.
- Expose the color conversion, block transform, quantization and entropy coding of an educational image compressor.
- Compare direct and error-corrected reception on a reproducible channel.
- Make the bit budget, error rates and reconstruction quality measurable at each stage.
- Let an examiner reproduce the experiments and inspect their intermediate results through a web interface.

The assignment PDF is the authority for scope. The project brief records the team's interpretation, and the architecture specifies the implemented conventions [2, 3]. Section 11 records two points requiring instructor confirmation.

<!-- page -->

## 2. Theory and system architecture

Source coding reduces the number of bits needed to represent a source by exploiting uneven symbol probabilities or by discarding controlled image detail. Channel coding adds structured redundancy so that a receiver can correct some errors. A prefix code permits left-to-right decoding without separator bits. The image transform concentrates spatial information into frequency coefficients, so coefficient-dependent steps can control distortion. BPSK represents each transmitted bit by one of two amplitudes, and AWGN perturbs each amplitude independently.

The source encoder creates a single logical frame. The transmission pipeline uses that frame in three paths. The clean loopback provides a reference for isolating source distortion. The noisy paths share the logical frame and the target energy per logical frame bit, with independent draws from branch-specific noise streams.

**Figure 1. Implemented signal paths.**

```text
Unicode text or RGB image -> Source encoder -> Logical frame
   Clean:    Frame ---------------------------------> Parse -> Decode
   Direct:   Frame ----------> BPSK/AWGN -> Decide -> Parse -> Decode
   Coded:    Frame -> Hamming -> BPSK/AWGN -> Decide
                                         -> Hamming decode -> Parse -> Decode
                  Pipeline results -> Streamlit dashboard
```

| Module | Implementation | Role |
|---|---|---|
| 1 | `prefix.py`, `text_codec.py` | Text coding and shared prefix logic |
| 2 | `frame.py` | Self-describing frame, CRC and bit conversion |
| 3 | `hamming.py` | Parity encoding and syndrome decoding |
| 4 | `awgn.py` | BPSK, noise sampling and hard decisions |
| 5 | `image_codec.py` | Transform coding and image reconstruction |
| 6 | `pipeline.py` | Independent paths and ground-truth evaluation |
| 7 | `app.py` | Input validation, controls and visualization |

The receiver knows its burst boundary and branch mode. It obtains the codec, original size, codebook and applicable quantization tables from the received frame. The evaluator separately retains the original frame and source data to calculate ground-truth measurements. It never supplies them to the receiver as substitutes for corrupted data. The precise differences from the assignment flowchart are recorded in Section 11.

<!-- page -->

## 3. Module 1 — Text source coding

A text symbol is one Unicode code point. The UTF-8 file reader accepts an optional leading BOM. It performs strict decoding and preserves whitespace, line endings and character sequences without Unicode normalization. Let N be the number of code points, nᵢ the count of symbol i, and ℓᵢ its codeword length.

```text
pᵢ = nᵢ / N
H = −Σ pᵢ log₂(pᵢ)       entropy, bits per code point
L = Σ pᵢ ℓᵢ             mean length, bits per code point
η = H / L                source coding efficiency
P = Σ nᵢ ℓᵢ             encoded source payload bits
```

Shannon-Fano sorts symbols by decreasing count, breaking ties by ascending Unicode code point. It partitions each contiguous group into two nonempty groups with the closest total counts. Cumulative counts locate the boundary, and the earliest boundary wins a tie. The left and right groups receive prefixes 0 and 1, and the split recurses.

Huffman combines the two least frequent nodes until a tree remains. Ties use the smallest symbol in each subtree and then creation order. The first node removed from the priority queue receives edge 0. This bottom-up tree minimizes the weighted length of a binary prefix code for the supplied counts under the usual Huffman model [4]. Shannon-Fano and Huffman can produce different codeword lengths and can also tie. A third coder, Shannon coding proper, is offered alongside them: symbols are ordered by decreasing probability, each codeword length is the ceiling of -log2 of its probability, and the codeword is taken from the binary expansion of the symbol's cumulative probability, so the requirement's wording is covered directly.

The shared incremental prefix decoder builds a validated trie from the received codebook. It rejects duplicate or overlapping codewords, invalid prefixes, incomplete codewords and excess symbols. Text decoding enforces the declared original code-point count. Empty input uses an empty codebook and payload, with H, L and η unavailable. A one-symbol alphabet uses codeword 0 with H = 0 and L = 1.

**Table 1. Measured codebooks for the input `AABBCCDDEEEEE`.**

| Symbol | Count | Probability | Shannon-Fano | Huffman |
|---|---:|---:|---|---|
| A | 2 | 2/13 | 01 | 100 |
| B | 2 | 2/13 | 10 | 101 |
| C | 2 | 2/13 | 110 | 110 |
| D | 2 | 2/13 | 111 | 111 |
| E | 5 | 5/13 | 00 | 0 |

Both runs gave H = 2.192006 bits per code point and recovered the exact 13-character input on all paths in zero-noise mode. Shannon-Fano used 30 payload bits, L = 2.307692 and η = 94.99%. Huffman used 29 payload bits, L = 2.230769 and η = 98.26%. Their serialized frames were 113 and 114 bytes, respectively. Codebook transmission and byte packing explain why the shorter source payload did not yield the shorter frame in this example.

<!-- page -->

## 4. Module 2 — Framing and integrity

The common frame transports source metadata and payload together. Multi-byte integers are big-endian. Bytes are expanded from most significant to least significant bit before channel processing.

| Field | Length | Contents |
|---|---:|---|
| Header | 16 bytes | ITF1 magic, version 1, codec ID, flags, reserved zero byte, metadata byte count M, exact payload bit count P |
| Metadata | M bytes | UTF-8 JSON containing the original symbol count or image dimensions, the codebook and effective image quantization tables when applicable |
| Payload | ⌈P/8⌉ bytes | Encoded source bits, with zero fill in unused low bits of the last byte |
| CRC-32 | 4 bytes when enabled | CRC over the header, metadata and packed payload including its fill |

The codec identifiers are 1 for Shannon-Fano, 2 for Huffman and 3 for images. The receiver checks the fixed header, expected packet size, metadata schema and padding. CRC is enabled for the dashboard's frames. A CRC mismatch stops source decoding. The parser reports the CRC outcome separately from framing and source status. For example, a packet with a correct CRC and invalid padding fails framing. CRC is an integrity check with a finite collision probability. It neither locates nor corrects errors.

## 5. Module 3 — Hamming (7,4)

The encoder places four data bits in positions 3, 5, 6 and 7. Even parity occupies positions 1, 2 and 4. The transmitted order is `[p1, p2, d1, p4, d2, d3, d4]`.

```text
p1 = d1 XOR d2 XOR d4      p2 = d1 XOR d3 XOR d4
p4 = d2 XOR d3 XOR d4
s1 = r1 XOR r3 XOR r5 XOR r7
s2 = r2 XOR r3 XOR r6 XOR r7
s4 = r4 XOR r5 XOR r6 XOR r7
syndrome = s1 + 2s2 + 4s4
```

A nonzero syndrome gives the one-based index of the bit to flip. The decoder then extracts the four data positions. One bit error per codeword is correctable. Multiple errors can produce a zero syndrome or point to an incorrect position. For a synchronized, byte-aligned frame, the input to the Hamming encoder needs no additional fill. A coded burst of N bits yields F = 4N/7 logical frame bits, with N a multiple of 14.

**Table 2. Executed example, data `1011` encoded as `0110011`.**

| Channel changes | Received | Syndrome | Output data |
|---|---|---:|---|
| None | 0110011 | 0 | 1011 |
| Position 1 | 1110011 | 1 | 1011 |
| Positions 1 and 2 | 1010011 | 3 | 0011 |

<!-- page -->

## 6. Module 4 — BPSK and AWGN

For each transmitted bit b ∈ {0, 1}, BPSK maps b = 0 to +1 and b = 1 to −1, so the symbol energy is Eₛ = 1. The channel observes y = x + n, where n is a real, independent Gaussian draw with mean zero and variance σ². The hard decision is 0 when y ≥ 0 and 1 when y < 0.

Let F be the logical frame length in bits and N the number of transmitted BPSK symbols. The effective rate is R = F/N, which is 1 for direct transmission and 4/7 for Hamming. Each logical bit uses 1/R symbols, so Eᵦ = Eₛ/R. For requested SNR d in dB and γ = Eᵦ/N₀, the implementation uses:

```text
γ = 10^(d/10)
N₀ = Eᵦ/γ = 1/(Rγ)
σ² = N₀/2 = 1/(2Rγ)
x = 1 − 2b,   y = x + n,   n ~ Normal(0, σ²)
```

The factor of two is the real AWGN variance convention. At equal logical Eᵦ/N₀, the branches have different noise variance and different transmitted lengths. If symbol duration is fixed, they also have different airtime. The zero-noise setting sends zero noise explicitly. Gaussian runs derive separate NumPy PCG64 streams from the same recorded seed and branch identifiers 0 and 1. The implementation also supports injected noise for deterministic tests.

<!-- page -->

## 7. Module 5 — Educational JPEG-style image coding

PNG and JPEG are accepted as input containers. The dashboard applies EXIF orientation and composites transparency over white before converting to 8-bit RGB. The codec converts RGB to full-resolution YCbCr (4:4:4), clips the channels to 0–255, replicates the bottom and right edges to fill 8×8 blocks, and subtracts 128. The forward color transform is:

```text
Y  =  0.299R + 0.587G + 0.114B
Cb = 128 − 0.168736R − 0.331264G + 0.5B
Cr = 128 + 0.5R − 0.418688G − 0.081312B
```

For the level-shifted block C, the orthonormal two-dimensional DCT-II is D = B C Bᵀ. The basis uses k and n from 0 through 7.

```text
B[k,n] = α(k) cos(π(2n + 1)k/16)
α(0) = 1/√8,    α(k > 0) = √(2/8)
Inverse transform: C = Bᵀ D B
```

For quality Q in 1–100, the scale S is 5000/Q when Q < 50 and 200 − 2Q otherwise. An entry q of the base table becomes q′ = min(255, max(1, floor((qS + 50)/100))). Each DCT coefficient is divided by its effective entry and rounded to nearest with ties to even. Values within 32 × ε × 1024 / q′ of a half-integer, where ε is the float64 machine epsilon, are snapped to the tie before rounding.

Coefficients follow a zigzag path within each block. Every maximal run of equal values becomes a pair (count, signed value). The count is 1–64 and a zero block is (64, 0). Quantized values are validated within −1024 to 1020. One Huffman tree encodes the pairs across the image. The decoder expands exactly 64 positions per block, reverses the scan, multiplies by the effective quantization table, and applies the inverse DCT. It adds 128, crops the reconstructed image to the transmitted dimensions, then applies the inverse color transform and rounds and clips to RGB.

The output is a project frame containing JPEG-style coefficients and entropy-coded runs. It uses a custom run-pair alphabet and has no standard JPEG file output. PNG/JPEG input support comes from the image loader.

For two reconstructed RGB arrays A and B of equal dimensions, MSE averages squared differences over all 3HW channel samples. PSNR relates that distortion to the 8-bit peak value.

```text
MSE = Σ(A − B)² / (3HW)
PSNR = 10 log₁₀(255² / MSE) dB
```

Identical arrays give +∞ dB. Original versus clean measures source distortion. Clean versus received measures additional channel distortion. Original versus received measures their combined effect. The application marks a comparison unavailable when decoding fails or the image dimensions differ.

<!-- page -->

## 7.1 Quantization matrices used at quality 50

The arrays below are the exact entries returned by `quantization_tables(50)` at the checkpoint. Rows and columns are DCT frequency indices in natural matrix order, with DC at the top left. At quality 50 the scale is 100, so these effective tables equal the base tables.

**Table 3. Luminance (Y) quantization matrix.**

```text
16  11  10  16   24   40   51   61
12  12  14  19   26   58   60   55
14  13  16  24   40   57   69   56
14  17  22  29   51   87   80   62
18  22  37  56   68  109  103   77
24  35  55  64   81  104  113   92
49  64  78  87  103  121  120  101
72  92  95  98  112  100  103   99
```

**Table 4. Shared chrominance (Cb and Cr) quantization matrix.**

```text
17  18  24  47  99  99  99  99
18  21  26  66  99  99  99  99
24  26  56  99  99  99  99  99
47  66  99  99  99  99  99  99
99  99  99  99  99  99  99  99
99  99  99  99  99  99  99  99
99  99  99  99  99  99  99  99
99  99  99  99  99  99  99  99
```

The selected quality is a transmitter control. The exact effective matrices travel in the frame, allowing inverse quantization from receiver data alone. Spatial edge padding affects the number of blocks, while cropping returns the original dimensions. The payload size measures entropy-coded coefficients. The larger frame size also includes the serialized tables, codebook, header and CRC.

<!-- page -->

## 8. Module 6 — Integration and evaluation

Clean reception parses and decodes the original frame. Direct reception converts uncoded hard decisions back to bytes and checks the frame. Coded reception first applies syndrome decoding, then checks the reconstructed frame. Each receiver can independently reject an invalid header, CRC, metadata or source payload. Image reconstruction reuses the validated frame so it does not repeat CRC verification.

**Raw BER** uses the whole transmitted stream, while **Frame BER** uses the F logical frame bits. For the coded branch, pre-correction Frame BER compares the received data positions with the original logical frame. Post-correction Frame BER compares extracted data after Hamming decoding with that same reference. Parity positions have no corresponding logical frame bit.

```text
Raw BER = hard-decision mismatches / N
Frame BER = logical frame mismatches / F
```

If there are no raw errors, the status is “no channel errors.” If raw errors occurred and the logical frame is recovered exactly, the status is “succeeded.” A run is “partially succeeded” when some wrong data positions are fixed and others remain wrong. It is “failed” when residual errors remain and no wrong data position was fixed. Newly wrong data positions and parity errors are reported separately. These categories use simulator ground truth. A syndrome and CRC are receiver observations, independent of those categories.

<!-- page -->

## 9. Module 7 — Interactive dashboard

The Streamlit form accepts typed text, a strict UTF-8 file, or a PNG/JPEG upload. Controls select the text coder, image quality, Eᵦ/N₀, seed, zero-noise mode and the diagnostic limit. Submit runs the simulation. The session retains the last result so selecting another plotted path or JPEG block does not repeat the simulation.

The interface displays the input next to the direct and Hamming-corrected decodes of the same received bits, so the comparison isolates the effect of error correction. Expandable sections provide the symbol table, selected YCbCr block and transform matrices, waveform traces and decision threshold, and Hamming block syndromes and attempted flips. Bounded lists are labelled when truncated, and aggregate counts still cover the whole run.

![Figure 2. Live dashboard for the Huffman text run at 5 dB and seed 1 on the frameless demo path. Three panels show the input, the direct decode with one wrong character marked in red, and the Hamming-corrected output, which matches the input.](figures/dashboard-text.png)

<!-- page -->

## 9.1 Image reconstruction view

The image quality panel separates clean source distortion from the additional distortion associated with each received image. Selecting Y, Cb or Cr and a block row and column exposes the 8×8 input and reconstruction matrices, DCT values, quantization tables, zigzag values and run codewords. The original RGB preview uses the same oriented, composited pixel array as the quality reference.

![Figure 3. Live dashboard for the 65×97 image at quality 50 in zero-noise mode. Both received images match the clean reconstruction.](figures/dashboard-image.png)

<!-- page -->

## 10. Experimental results

### 10.1 Text over a noisy channel

The input was “Information Theory | رسالة اختبار”, 44 UTF-8 bytes, encoded with Huffman into a 144-bit source payload. The run used 5 dB Eᵦ/N₀, seed 1, ordinary Gaussian noise, and the dashboard's frameless demo path, which transmits the payload bits without the frame wrapper: Hamming (7,4) expands the 144 payload bits to 252 transmitted bits. The size caption also shows the 394-byte serialized frame for reference.

| Path | Transmitted bits | Channel errors | Channel BER | Data errors after reception | Data BER | Decoded output |
|---|---:|---:|---:|---:|---:|---|
| Direct | 252 | 5 | 0.01984 | 1 | 0.006944 | `Informatiرn Theory | رسالة اختبار` |
| Hamming | 252 | 5 | 0.01984 | 0 | 0 | `Information Theory | رسالة اختبار` |

Both receivers read the same 252 received bits, so the channel columns are identical; only the decoding differs. Hamming correction changed one data position, left no remaining and no newly introduced data errors, and reported four erroneous parity positions, giving the status “succeeded”. The single wrong character in the direct output is the whole visible difference, which is what a single-bit error does to a prefix-coded string. This individual run illustrates why a raw channel error count and a decoded-output comparison measure different things. It does not establish a general BER advantage for either branch from a single trial.

### 10.2 Image quality and bit budget

The 65×97 synthetic RGB input uses zero-based coordinates x and y and pixels (2x, 3y, (2x + 2y) mod 256). Its uncompressed size is 18,915 bytes. All runs used explicit zero-noise mode. Both received images were pixel-identical to the clean reconstruction, so the change from the original reflects source coding only.

| Quality | Payload bits | Frame bits | RGB MSE against original | PSNR (dB) | Reconstructed RGB at y=32, x=48 |
|---|---:|---:|---:|---:|---|
| 35 | 5,491 | 22,024 | 30.499392 | 33.287892 | (97, 98, 163) |
| 50 | 6,114 | 27,048 | 11.352683 | 37.579818 | (97, 100, 161) |
| 85 | 9,073 | 48,216 | 2.533280 | 44.093971 | (95, 96, 161) |

The original pixel at that coordinate is (96, 96, 160). For all three qualities the clean-versus-received MSE is zero, and its PSNR is +∞. On this image, increasing the quality parameter lowered distortion and increased source payload and frame sizes.

<!-- page -->

## 11. Validation, limitations and instructor confirmation

### 11.1 Test methodology and execution

The test suite combines deterministic unit tests, seeded statistical checks, integrated channel cases and Streamlit widget tests. The command `python -B -m unittest discover -s tests` ran **184 tests in 2.1 seconds**, with zero failures and zero errors, using the project virtual environment.

| Test area | Cases | Representative evidence |
|---|---:|---|
| Prefix and text | 45 | Unicode round trips, grouping ties, malformed prefixes, Huffman weighted length, Shannon length rule and prefix-freeness |
| Frame | 24 | Layout, CRC, metadata, padding and size limits |
| Hamming | 15 | All 16 data words and all single-bit error positions, plus miscorrection |
| AWGN | 19 | Mapping, decision boundary, seeded replay, Gaussian variance and uncoded BER |
| Image codec | 16 | DCT inversion, quantization ties, RLE and 1,152-run boundary |
| Pipeline and preview | 49 | Correction outcomes, CRC independence, source reconstruction, diagnostics, damaged-frame preview |
| Dashboard | 16 | Actual Streamlit forms and uploads, EXIF, transparency, failure and truncation display |

### 11.2 Limitations and future work

The frame assumes known burst boundaries. Hamming (7,4) corrects at most one bit per seven-bit block and cannot reliably identify all multi-bit errors. Frame metadata may outweigh the encoded source payload for small inputs. The dashboard uses a 16 MiB input limit, a two-million-pixel decoded image limit and a 2 MiB packed-frame limit. Waveform and position storage are bounded, while counts cover the complete run. Future evaluations could measure memory and runtime near the limits, sweep multiple seeds across Eᵦ/N₀ values, and examine burst noise or stronger error correction. Standard JPEG interchange would require a separate compatible bitstream implementation.

### 11.3 Items requiring instructor confirmation

1. **Text coding terminology.** Page 1 requests “Shannon coding.” The coder selector offers Shannon coding proper, Shannon-Fano and Huffman, so the requirement is covered directly. Shannon assigns each length ⌈−log₂(pᵢ)⌉ and takes the codeword from the symbol's cumulative probability; Shannon-Fano recursively partitions symbol counts and remains the default. On the demonstration message Shannon-Fano and Huffman both produce a 289-bit payload and Shannon produces 295; the Section 3 example shows a case where the first two differ. No confirmation is needed for the terminology; the choice of default is the team's.
2. **Comparison topology.** The flowchart on page 3 branches after a common “Received Bits” node. This implementation compares independent uncoded and Hamming-coded transmissions of the same logical frame at equal target Eᵦ/N₀. Instructor confirmation is required that this controlled comparison satisfies the diagram's intended treatment of the same received bits.

<!-- page -->

## 12. Installation and execution

Use Python 3.13 and install the pinned runtime dependencies in a virtual environment. On Windows PowerShell, run the following from the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m streamlit run app.py
```

Reuse the existing virtual environment if it is already available. Open the local address printed by Streamlit. The checkpoint pins NumPy 2.5.5, Pillow 13.0.0 and Streamlit 1.68.0. The companion installation notes provide the local health check. The demonstration guide contains the exact sample inputs and settings, including a script to generate the image.

## 13. Conclusion

The project demonstrates the distinct effects of lossless text coding, lossy image coding, channel noise and error correction in a single interactive system. The measured examples show a payload-size difference between Shannon-Fano and Huffman, a quality-versus-size trade-off for images, and a reproducible run where Hamming corrected the one character the direct decode got wrong. The 184 passing tests support the implemented conventions. The instructor confirmation requested in Section 11.3 governs how the implementation should be assessed against the assignment's diagram.

## References

[1] Course project assignment. “End-to-End Source Coding, AWGN Channel Simulation, and Hamming Error Correction with an Interactive Web Interface.” `references/Project.pdf`, pp. 1–3.

[2] Information Theory Project. `PROJECT_BRIEF.md`. Project scope and recorded interpretation of the assignment.

[3] Information Theory Project. `ARCHITECTURE.md`. Protocol, algorithms, acceptance criteria and simulation conventions.

[4] Information Theory course material, Group B. `references/Lecture 6-7_final_version_Info.pdf`. Huffman worked example used by the prefix-code tests.

[5] Information Theory Project. Source code, test suite and dependency manifest at code checkpoint `35628ccf26700c724e8d8b9638717e8c586a4c5d`.
