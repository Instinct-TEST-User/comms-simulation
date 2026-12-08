# Technical architecture

## 1. Scope and system flow

[Project.pdf](references/Project.pdf) defines the assignment. [PROJECT_BRIEF.md](PROJECT_BRIEF.md) records the agreed interpretation, including Shannon-Fano and Huffman for text. The implementation uses Python 3.13, Streamlit, an educational JPEG-style image codec, and Hamming (7,4) or extended Hamming (8,4) with BPSK over AWGN. The image codec codes DC differences and (run, size) AC pairs, the way JPEG does, and the channel offers either Hamming code. [docs/CHANGES_V1.1.md](docs/CHANGES_V1.1.md) records what changed since the delivered version and the numbers behind it.

```text
Typed text / UTF-8 file -> Shannon-Fano or Huffman -> encoded bitstream --+
PNG / JPG -> educational JPEG-style image codec -> encoded bitstream -----+

encoded bitstream -> frame bytes -> Hamming (7,4) or (8,4) encode -> BPSK -> AWGN
                                                                     |
                                                              received bits
                                                                     |
                    +------------------------------------------------+
                    |                                                |
   Hamming decoder & error correction                  direct decoding, no correction
   (syndrome flip, then frame parse)                  (data positions as received)
                    |                                                |
            corrected decoding                              corrupted decoding
                    |                                                |
                    +------------------> Dashboard <-----------------+
```

This is the flow drawn in Project.pdf page 3, with one extra engineering step: the
encoded bitstream is wrapped in a frame (magic, metadata, CRC-32) before Hamming
encoding, so the receiver is self-contained. The frame is not part of the required
diagram; it is why a damaged header can make the strict receiver report a failure.

**One transmission.** The frame is Hamming-encoded once, it crosses the AWGN
channel once, and the same received bit stream feeds both receivers. The Hamming
receiver corrects by syndrome and then parses the frame. The direct receiver reads
the data positions of the same codewords and corrects nothing, so a parity error is
invisible to it and a data error passes straight through. Both BranchResult objects
share one AWGNResult, so their raw error counts, BER and positions are identical by
construction; only what each one recovers differs.

**Damage preview.** When the magic, the format or the CRC fails, the strict receiver
reports the failure and produces no trusted output. The dashboard still shows what
arrived: parse_frame_lenient recovers the metadata where it can,
decode_text_lenient and decode_image_frame_lenient decode as far as the damage
allows, and the result is marked unverified with a warning. The strict source
decoder is never run on bytes that failed their checks. When the header itself is
unrecoverable, the preview falls back to the sender's frame layout and codebook
(assisted=True) so the damage stays visible; that fallback is an evaluator-side
illustration and is labelled as such.

**Clean loopback** is a third, extra column: the same frame parsed and decoded with
no channel at all. It is not in the assignment diagram; it isolates source-coding
distortion from channel damage.

**UI boundary.** app.py is the only presentation file. It imports the simulation
from infotheory/ and never the other way round: infotheory/ knows nothing about
Streamlit. The look lives in theme.py: the stylesheet and the masthead, and
nothing else. A different layout or a different look is made in app.py and
theme.py without touching transmit_text, transmit_image, PipelineResult or the
diagnostics dataclasses.

## 2. Text source coding

- Accept typed Unicode and strict UTF-8 file uploads, with an optional UTF-8 BOM. Preserve whitespace, line endings, and Unicode code points without normalization. Count code points and derive their probabilities.
- **Shannon-Fano.** Sort by decreasing frequency, then increasing Unicode code point. Recursively split each ordered group into two nonempty groups whose **total frequencies** are as close as possible. Use cumulative counts to find the boundary and choose the earliest boundary on a tie. The number of distinct symbols on either side does not determine the split. Assign 0 to the first group and 1 to the second.
- **Huffman.** Repeatedly merge the two lowest-frequency nodes. Break ties by the smallest symbol in each subtree, then creation order. The first popped child gets 0. Share the Huffman builder and prefix reader with the image codec.
- Concatenate codewords to encode. Decode with the transmitted prefix codebook and original code-point count. Reject invalid prefixes, incomplete codewords, extra bits, or the wrong count. Use an empty codebook and payload for empty text. A singleton alphabet uses codeword `0`.
- Display counts, probabilities, codewords, entropy `H = −Σ p log₂ p`, average length `L = Σ pℓ`, and efficiency `H/L`. Use bits per code point for H and L, and N/A for empty-input coding metrics. A singleton has H=0 and L=1. Report UTF-8 size, source payload size, frame size, and transmitted size separately.

## 3. Educational JPEG-style image coding

1. **Input and color.** Read PNG/JPG with Pillow. Apply EXIF orientation, convert grayscale to RGB, and composite transparency over white. Use this 8-bit RGB image as the quality reference. Convert to full-resolution YCbCr (4:4:4) using `Y=.299R+.587G+.114B`, `Cb=128−.168736R−.331264G+.5B`, and `Cr=128+.5R−.418688G−.081312B`. Use the matching inverse for reconstruction.
2. **Blocks and DCT.** Replicate right and bottom edges to multiples of eight. Process components in Y, Cb, Cr order and 8×8 blocks in raster order. Subtract 128, then apply the orthonormal DCT-II `D=B C Bᵀ`, with `B[k,n]=α(k)cos(π(2n+1)k/16)`, `α(0)=1/√8`, and `α(k>0)=√(2/8)`. The inverse is `Bᵀ D B`.
3. **Quantization.** Divide by the effective table and round to nearest, ties to even. For quality Q=1–100 (default 50), scale the base tables below with S=5000/Q for Q<50 and S=200−2Q otherwise. Use `clamp(floor((base×S+50)/100),1,255)`. Inverse quantization multiplies by the same table. Transmit the effective tables.

   ```text
   Y                                 Cb and Cr
   16 11 10 16  24  40  51  61       17 18 24 47 99 99 99 99
   12 12 14 19  26  58  60  55       18 21 26 66 99 99 99 99
   14 13 16 24  40  57  69  56       24 26 56 99 99 99 99 99
   14 17 22 29  51  87  80  62       47 66 99 99 99 99 99 99
   18 22 37 56  68 109 103  77       99 99 99 99 99 99 99 99
   24 35 55 64  81 104 113  92       99 99 99 99 99 99 99 99
   49 64 78 87 103 121 120 101       99 99 99 99 99 99 99 99
   72 92 95 98 112 100 103  99       99 99 99 99 99 99 99 99
   ```

4. **Zigzag, RLE, Huffman.** Scan each block in alternating diagonal order, starting `(0,0),(0,1),(1,0),(2,0),(1,1),(0,2)`. Replace each maximal run of equal values by a pair `(count, signed_value)`, with counts 1–64 and no runs crossing block boundaries. A zero block is simply `(64, 0)`. Count pair frequencies across the image and Huffman-code the pairs using one transmitted codebook. Use lexicographic pair order for deterministic Huffman ties. Each decoded block must expand to exactly 64 values. Validate counts and coefficient ranges, and reject overflow, truncation, or trailing bits.
5. **Reconstruction.** Derive the expected block count from the received dimensions. Decode Huffman pairs, expand the runs, and undo zigzag to recover the **exact quantized integer matrices** on a clean round trip. Then inverse-quantize, apply inverse DCT, add 128, reassemble and crop, and convert to rounded, clipped RGB. This is an educational JPEG-style codec. Its stream uses a single run-pair alphabet and does not implement JPEG file compatibility, separate DC/AC categories, amplitude bits, EOB, or ZRL. The codec writes that form as frame version 2: one DC difference per block, `(run, size)` AC symbols with amplitude bits, EOB and ZRL, and separate DC and AC Huffman tables. The version 1 run-pair form is kept only so frames already written by the delivered version still decode.
6. **Distortion and visualization.** Show a selected component/block's input, DCT, quantization table, quantized coefficients, zigzag, runs, Huffman codes, and inverse stages. Report RGB MSE and `PSNR = 10 log₁₀(255²/MSE)`, with infinite PSNR for identical images. Compare original vs clean for source distortion, clean vs received for additional channel damage, and original vs received for total distortion. Mark comparisons unavailable if decoding fails.

## 4. Byte-oriented frame

Use one packet format for both codecs and branches. Write multi-byte integers in big-endian order and expand bytes into bits MSB first.

| Field | Contents |
|---|---|
| Fixed header (16 bytes) | Magic `ITF1` or `ITF2` (4), version (1 or 2), codec ID (1: Shannon-Fano=1, Huffman=2, image=3), flags (1: bit 0 enables CRC), reserved zero byte (1), metadata byte length M (4), exact source payload bit length P (4) |
| Metadata (M bytes) | UTF-8 JSON. Text carries the original code-point count and code-point/codeword pairs. Image carries the original dimensions, effective quantization tables, and either run-pair/codeword entries (version 1) or `dc_predictor`, `dc_codebook` and `ac_codebook` (version 2). |
| Packed payload | `ceil(P/8)` bytes. Pad the low bits of the last byte with zeros (0–7 bits). The receiver validates the padding and gives exactly P bits to the source decoder. |
| Optional CRC-32 (4 bytes) | When flagged, append standard-library `zlib.crc32` over the header, metadata, and packed payload, including its byte padding. Enable it by default for both branches. |

The receiver knows the branch mode and the boundaries of a synchronized burst. Everything needed for source decoding comes from the received bytes and this format. There is no separate clean copy of the codebook, dimensions, or length. Whole bytes contain an even number of four-bit Hamming inputs, so the frame needs no additional Hamming fill.

Image frames are written as version 2, which carries the same header, payload and CRC layout and differs only in the metadata and payload coding: the DC coefficient of each block is coded as a difference from the previous block in the same component, the 63 AC coefficients as `(run, size)` symbols followed by amplitude bits, with `(0, 0)` for end-of-block and `(15, 0)` for a run of sixteen zeros. The parser accepts `ITF1` with version 1 and `ITF2` with version 2 and rejects any other pairing, so frames already written in the delivered version keep decoding. Version 1 caps coefficients at −1024..1020; a DC difference reaches ±2040 on the project's own extreme test image, so version 2 validates against the physical ±2047 range and the decoder bounds its DC running sum so a corrupt stream cannot drift the predictor.

Check magic, version, flags, exact packet size, bounds, padding, and metadata schema before source decoding. Validate codebooks, dimensions, and counts before allocating large buffers. Report framing, CRC (passed, failed, or absent), and source decoding separately. If framing and metadata are valid but CRC fails, a bounded best-effort decode may be shown as **unverified**. If structure or decoding fails, show the reason. A passing CRC is an integrity check, not proof that no corruption occurred.

## 5. Channel and error correction

**BPSK/AWGN.** Map 0 to +1 and 1 to −1. For each transmitted symbol add independent real Gaussian noise `n ~ N(0,σ²)` to x, and decide 0 for `y=x+n ≥ 0`, 1 otherwise. Compare both branches at the same target **Eb/N0 per logical frame bit**, including transmitted headers, metadata, padding and any CRC in the logical frame count. For F frame bits and N transmitted symbols, use effective rate `R=F/N`, `γ=10^(dB/10)`, and `σ²=1/(2Rγ)` with unit symbol energy. The uncoded branch has N=F and R=1. Hamming (7,4) sends N=7F/4 and R=4/7; extended Hamming (8,4) sends N=2F and R=1/2, and each mode is compared at its own rate. The branches have different transmission lengths and effective rates. With equal symbol duration, airtime differs. Provide a separate zero-noise mode. Derive a seeded NumPy generator per branch from a recorded run seed and support deterministic injected samples or flips in tests.

**Hamming (7,4).** Use even parity with one-based positions `[p1,p2,d1,p4,d2,d3,d4]`. XOR positions (1,3,5,7), (2,3,6,7), and (4,5,6,7). At encode time, choose each parity bit to make its XOR zero. At decode time these checks yield `s1,s2,s4`. Compute `s=s1+2s2+4s4`, flip position s if nonzero, and extract data positions 3,5,6,7. Reject malformed block lengths. A nonzero syndrome indicates a suspected position. One error per block is correctable. Multiple errors can cause a wrong flip or a zero syndrome, and a zero post-correction syndrome only indicates a valid codeword.

**Extended Hamming (8,4).** Append one overall even-parity bit, `[p1,p2,d1,p4,d2,d3,d4,p8]`, with `p8` the XOR of the other seven, so four data bits cost eight transmitted bits. The extra bit changes what the decoder can tell: a zero syndrome with odd weight means only `p8` flipped and is corrected; a nonzero syndrome with odd weight is a single error and is corrected at the syndrome position; a nonzero syndrome with even weight is a double error that the code detects but deliberately refuses to guess at, so the block is passed through unchanged and counted.

**Measurements.** Raw BER is hard-decision mismatches divided by transmitted symbols, per branch. Post-Hamming frame BER is residual mismatches divided by F, after stripping parity. Compare it with the uncoded frame BER on the same F positions. Optionally show source-payload BER separately over P bits (N/A for P=0). Mark actual flip and residual positions as simulator ground truth. Hamming status is **no channel errors** when there were none, **succeeded** when channel errors occurred but no wrong frame bits remain, **detected but not corrected** when the extended code refused at least one block it proved damaged and errors remain, **partially succeeded** when some previously wrong data positions were fixed and some frame errors remain, and **failed** when errors remain and no previously wrong data positions were fixed. Show parity flips and newly wrong data positions separately. Parity flips are counted at the parity positions of the transmitted stream itself, not derived by subtracting data errors from the channel total, because that subtraction also picks up noise hits in the padding bits of the final codeword. The receiver reports evidence from the syndrome, CRC, and parser, independently of ground-truth status.

## 6. Modules, dashboard, and resource limits

| Module | Responsibility |
|---|---|
| `infotheory/prefix.py` | Shared Huffman tree, prefix validation and decoding |
| `infotheory/text_codec.py` | Character counts, Shannon-Fano, text encode/decode and metrics |
| `infotheory/image_codec.py` | Image stages, DC differences and (run, size) Huffman coding, version 1 read support, and reconstruction |
| `infotheory/frame.py` | Byte layout, JSON, payload packing, CRC |
| `infotheory/hamming.py` | Hamming (7,4) and (8,4) block encoding, correction attempts and syndromes |
| `infotheory/awgn.py` | BPSK, seeded noise and hard decisions |
| `infotheory/pipeline.py` | Run the three paths and measure results |
| `app.py`, `tests/` | Streamlit presentation and independent acceptance tests |

The dashboard offers typed text, text upload, and image upload, with controls for text algorithm, Hamming code (7,4) or (8,4), quality, Eb/N0, seed, and no-noise mode. Show the intermediate source tables, selected image block and component, BPSK sample/threshold plot, raw and residual error positions, and a Hamming block table with syndrome and attempted flip. Compare the original, clean, uncoded, and Hamming-decoded outputs side by side. Explain failures and visibly label unverified previews. Capture methodology, quantization tables, run parameters, sample outputs, and actual test results for the hard-copy report.

Accept user-supplied text and PNG/JPG without preset samples or fixed dimensions. Apply configurable local resource limits to upload or typed UTF-8 size, decoded pixels, and packed frame bytes. Start with **16 MiB input, 2 megapixels decoded, and 2 MiB per packed frame**, then tune using runtime measurements. Display active limits and explain which one a rejected run exceeded. Process large channel streams in batches, keep full counts, and display only bounded diagnostic windows. These are deployment settings, not format requirements.

## 7. Implementation and acceptance

Implement one row at a time and test it before integration. Use the existing Python 3.13 `.venv`. Propose **NumPy**, **Pillow**, and **Streamlit** as the only direct runtime dependencies. Use the standard library for the first modules, packet utilities and `unittest`. Approve and pin compatible versions before installation.

| Order | Inputs → outputs and dependency | Acceptance tests |
|---|---|---|
| 1. Prefix and text | Unicode and algorithm choice → codebook, bits, metrics and decoded text. Standard library only. | Prefix-free codes, deterministic ties, cumulative-frequency splits, and exact round trips for empty, singleton, whitespace and Unicode text. Reject invalid UTF-8 and malformed codes. |
| 2. Frame | Codec ID, metadata and bits → bytes → checked source input. Uses the codec contract. | P=0, byte-aligned and nonaligned payloads, all padding counts, CRC on/off, corruption, truncated or oversized lengths, invalid metadata and exact received-only round trip. |
| 3. Hamming | Four-bit data groups → seven-bit blocks → data and syndrome. Uses frame bit order. | All 16 words without noise and with each of seven single-bit flips. Include a two-flip miscorrection and a multi-flip zero-syndrome case. |
| 4. AWGN | Bits, rate, Eb/N0 and seed → samples and hard decisions. NumPy after approval. | Mapping and threshold tie, zero noise, seed repeatability, injected samples, measured variance for each rate, and uncoded BER near `Q(√(2γ))` over a long seeded run. |
| 5. Text pipeline | Text → clean, uncoded and coded outputs. Combines steps 1–4. | Exact recovery in both no-noise branches, controlled single- and multi-error cases, honest partial/failed status, and isolated receiver handling of corrupt header and payload. |
| 6. Image codec and pipeline | PNG/JPG → quantized coefficients and frame → reconstructed RGB. Reuses prefix, frame and channel modules. | Color and DCT inverse checks, odd dimensions, grayscale/RGBA, zigzag reversal, zero/singleton/mixed signed runs, malformed runs and exact coefficient recovery. No-noise branches match clean reconstruction, and quality tests distinguish source distortion from channel damage. |
| 7. Dashboard and evidence | Pipeline results → interactive views and report evidence. Streamlit after approval. | Smoke-test both input types, matrix selection, BER labels, separate quality comparisons, and clear decode-failure states. |

Use [the lecture guide](references/README.md) to locate Group B's Shannon-Fano and Huffman examples and Group A's supplementary handwritten explanations. For Shannon-Fano, use independently worked test cases and avoid lecture-specific numeric fixtures without verifying the original page. Keep the verified Group B Lectures 6–7 Huffman fixture: probabilities 0.50, 0.30, 0.15, 0.05 give an average length of **1.7 bits per symbol**.

**Remaining risks.** Variable-length codes and damaged metadata can prevent any usable output. Run-pair codebooks can add overhead, and high-quality or large images can exceed resource limits. Hamming can miscorrect multi-error blocks. Synchronized bursts are a simulation assumption, and BER from short inputs varies by seed. None of these cases should be hidden by a clean fallback.

**First implementation.** Begin with the shared prefix routines and text codec. They need no new packages and establish the codec contract before framing or channel integration.
