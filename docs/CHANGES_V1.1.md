# What changed since code-freeze-v1

This tag, `code-freeze-v1.1`, changes the image codec and adds a second Hamming code. The delivered version stays usable: tag `code-freeze-v1` is untouched, and image frames written by it still decode to the same pixels.

## 1. Image coding is now DC differential, with no switch

The delivered image codec scans each block in zigzag order and Huffman-codes maximal runs of equal coefficients as `(count, value)` pairs from one table. That is a legal educational JPEG-style stream, but it differs from JPEG in four ways that cost size: the DC coefficient is coded like any other run, every AC coefficient carries its full magnitude in the codebook instead of a small size category plus amplitude bits, and the stream has no end-of-block or zero-run-16 symbol.

The image path now always writes that JPEG form, as a **version 2 frame** (`ITF2`, version byte 2):

- The DC coefficient of each block is coded as the difference from the previous block in the same component (`dc_predictor: prev`, reset at the start of each component) as a size category from the **DC table** plus that many amplitude bits.
- The 63 AC coefficients are coded as `(run, size)` symbols from a separate **AC table**, each followed by its amplitude bits, with `(0, 0)` for end-of-block and `(15, 0)` for a run of sixteen zeros.
- Metadata carries `dc_predictor`, `dc_codebook` and `ac_codebook` in place of `codebook`.

Two traps the prototype had to clear:

- The delivered frame validator caps coefficients at −1024..1020. A DC difference reaches 2040 on the project's own extreme test image, so version 2 validates the symbol against the physical ±2047 range instead, and the decoder bounds the running DC sum itself so a corrupt stream cannot drift the predictor without limit.
- A block whose last coefficient is nonzero emits no end-of-block symbol, so the AC table is seeded with one EOB count. Without it the version 2 validator rejects a frame the encoder has just produced.

Measured at quality 50, Hamming (7,4), against the delivered version on the same inputs. Reconstructions are byte-identical to the version 1 ones, so PSNR does not move:

| Input | Frame, v1 | Frame now | Change | Metadata | Table entries |
|---|---|---|---|---|---|
| Demo gradient 65×97 | 3,381 B (6,114 payload bits) | 1,401 B (4,256 bits) | −58.6% | 3,032 → 1,042 B | 101 → 21 |
| Photo 300×400, PSNR 33.11 dB | 26,824 B (177,253 bits) | 17,816 B (131,128 bits) | −33.6% | 5,341 → 1,677 B | 187 → 48 |
| Photo 512×512, PSNR 34.17 dB | 48,324 B (346,701 bits) | 31,789 B (242,234 bits) | −34.2% | 5,693 → 1,767 B | 198 → 50 |

The demo image gains most because its frame is mostly metadata, and the version 1 run-pair alphabet is far larger than the JPEG-style pair of tables. On real photos the saving is about a third of the frame. The demo frame also drops from 47,334 to 19,614 transmitted Hamming symbols, because there are fewer frame bits to protect.

## 2. Hamming (8,4) is a second option

The **Hamming code** selector offers (7,4) or (8,4). Each four-bit group gains one overall even-parity bit, `[p1,p2,d1,p4,d2,d3,d4,p8]`, so four data bits cost eight transmitted bits. The extra bit changes what the decoder can tell:

- Zero syndrome, even weight: no error.
- Zero syndrome, odd weight: only `p8` flipped, corrected.
- Nonzero syndrome, odd weight: one error, corrected at the syndrome position.
- Nonzero syndrome, even weight: a double error. The code detects it and refuses to guess, so the block passes through unchanged and is counted.

The correction panel reports the refused-block count under the correction metrics, and the status becomes **detected but not corrected** when errors remain and at least one block was refused.

Cost on the demo frame (27,048 frame bits in the delivered version, 11,208 now that the image frame is smaller):

| Mode | Transmitted bits | Rate |
|---|---|---|
| Hamming (7,4) | 47,334 → 19,614 | 4/7 ≈ 0.5714 |
| Hamming (8,4) | 54,096 → 22,416 | 1/2 |

(8,4) costs 14.3% more channel symbols than (7,4) for the same logical frame. What it buys, measured on the demo image at quality 50 over 20 seeds per point:

| Eb/N0 | New errors from miscorrection, 7,4 → 8,4 | Data errors remaining, 7,4 → 8,4 |
|---|---|---|
| 0 dB | 940.3 → 320.5 | 3,215.2 → 3,302.5 |
| 2 dB | 454.9 → 122.5 | 1,473.2 → 1,614.1 |
| 4 dB | 138.5 → 25.6 | 429.9 → 536.2 |
| 6 dB | 20.8 → 2.45 | 62.5 → 92.3 |

The extended code stops turning double errors into new wrong bits, which cuts newly introduced errors by roughly three to five times. The price is honest: it leaves more positions uncorrected because it refuses the ones it can prove are double errors, and it needs more symbols on the air.

## 3. Noisy runs

At 4 dB AWGN, quality 50, Hamming (8,4): the demo frame ends with 216 data errors remaining and 182 refused blocks, the 300×400 photo with 2,867 remaining and 2,302 refused. The coded branch reaches a frame BER of 0.0201 against 0.0563 for direct decoding on that photo, and both frames fail CRC at that noise level, which the dashboard reports instead of hiding.

## 4. Compatibility and tests

- Text frames, payloads and both receivers' outputs are byte-identical to the delivered version.
- A captured version 1 image frame from the delivered code is kept in the test suite and must decode to the same pixels, so a later change cannot quietly break frames already handed in.
- Every image run writes a version 2 frame; a test pins that, and pins that the frame does not depend on any switch.
- `python -m pytest -q` reports 191 passed, 1,107 subtests passed.

## 5. Limits

- The version 2 path uses `prev` as its predictor. The decoder also reads `above`, but the dashboard does not offer it.
- Version 2 is an extension of this project's own frame format, not a JPEG file. It still does not read or write `.jpg` streams.
- Chroma subsampling was studied and is not implemented here.
- The extended Hamming code detects, but cannot correct, two errors in one eight-bit block, and it cannot see a triple error that happens to keep the parity checks consistent.
