# Demonstration guide

Use the dashboard at commit `d9cb66a31b86059d056dfb414bb18199adb9b55e`. Follow the [installation guide](INSTALLATION.md) to start it. Select **Run transmission** after changing any input or setting.

## 1. Compare the two text codes

Enter the exact text below without a trailing newline. Enable **Zero-noise mode** and run once with Shannon-Fano and once with Huffman.

```text
AABBCCDDEEEEE
```

Open **Text source coding**. Both runs reconstruct the text exactly and report entropy about 2.192006 bits per code point. Shannon-Fano uses 30 payload bits and a 113-byte frame. Huffman uses 29 payload bits and a 114-byte frame. The transmitted codebook and byte packing explain the full-frame result.

## 2. Show noisy text and Hamming recovery

Enter this mixed-language text without a trailing newline.

```text
Information Theory | رسالة اختبار
```

Select **Huffman**, set **Eb/N0** to **8 dB** and **Random seed** to **0**, leave **Zero-noise mode** unchecked, and keep the diagnostic limit at **128**. The direct branch has one raw error in 3,152 bits and fails CRC. The coded branch has 33 raw errors in 5,516 transmitted bits, including 22 data-bit errors before correction and 11 parity errors. Its final frame BER is zero, CRC passes and the original text is recovered exactly.

Point out the different BER denominators. Open the AWGN and Hamming panels to show the retained samples, decision threshold and attempted flips. Some error positions fall outside the first 128 waveform or block samples. The full counts and bounded position lists are separate from those sample windows.

## 3. Show the image transform and the quality trade-off

Generate the exact 65×97 RGB sample used in the report by running this in the project root. The command writes a demonstration input under `docs/` when run.

```powershell
@"
import numpy as np
from PIL import Image
y, x = np.indices((65, 97))
rgb = np.stack((2*x, 3*y, (2*x + 2*y) % 256), axis=-1).astype(np.uint8)
Image.fromarray(rgb).save("docs/demo-gradient.png")
"@ | .\.venv\Scripts\python.exe -B -
```

Upload `docs/demo-gradient.png`. Select **Image quality 50**, enable **Zero-noise mode**, and submit. Original versus clean should show MSE about **11.352683** and PSNR about **37.579818 dB**. Clean versus direct and clean versus coded give MSE 0 and infinite PSNR. The reconstructed dimensions remain 65×97.

Open the JPEG inspection panel and select the last row and column in the Y component to show edge completion. Inspect the DCT, quantization, zigzag, RLE/Huffman and reconstructed block. Repeat at Q=35 and Q=85. The source payload grows from 5,491 to 9,073 bits, while PSNR improves from 33.29 to 44.09 dB for this sample.

## 4. Explain the limits and the two open points

Demonstrate how a failed CRC produces an error message and withholds decoded output. Explain that Hamming can miscorrect multi-bit errors and CRC is a separate integrity check. Describe the image bitstream as educational JPEG-style coding. The text coder selector offers Shannon-Fano and Huffman; instructor confirmation is required that Shannon-Fano satisfies the requirement's “Shannon coding” wording. The independent coded-versus-uncoded comparison also requires instructor confirmation. The assignment and the implementation comparison are documented in [the final report](FINAL_REPORT.md).
