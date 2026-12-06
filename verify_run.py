import numpy as np
from PIL import Image
from infotheory import pipeline
from infotheory.image_codec import encode_image

text = "هندسة الاتصالات Information Theory 2026 - Hamming (7,4) demo."
print("TEXT:", text)
for snr in (8.0, 6.0, 4.0, 2.0, 0.0):
    r = pipeline.transmit_text(text, "shannon-fano", eb_n0_db=snr, seed=7)
    d, c = r.direct.reception, r.coded.reception
    print(f"Eb/N0={snr:4.1f} dB | one channel: {r.coded.channel.error_count} bit errors, "
          f"BER={r.coded.channel.ber:.4f}")
    print(f"   direct : crc={d.crc_status:9s} framing={d.framing_status:6s} status={d.source_status:12s} "
          f"exact={d.output == text} preview={'' if d.output is None else (d.output[:40] + ('…' if len(d.output) > 40 else ''))!r}")
    print(f"   hamming: crc={c.crc_status:9s} framing={c.framing_status:6s} status={c.source_status:12s} "
          f"exact={c.output == text} correction={r.correction.status}")
    if d.warning: print(f"   warning: {d.warning[:110]}")
    assert r.direct.channel is r.coded.channel, "branches must share one channel"
    assert d.source_status != "decoded" or d.output == text

rgb = np.zeros((64, 64, 3), np.uint8)
yy, xx = np.mgrid[0:64, 0:64]
rgb[..., 0] = (xx * 4) % 256
rgb[..., 1] = (yy * 4) % 256
rgb[..., 2] = 128
print("\nIMAGE 64x64 gradient")
for snr in (8.0, 6.0, 4.0, 2.0):
    r = pipeline.transmit_image(rgb, eb_n0_db=snr, seed=3)
    d, c = r.direct.reception, r.coded.reception
    print(f"Eb/N0={snr:4.1f} dB | channel errors={r.coded.channel.error_count} | "
          f"direct crc={d.crc_status} status={d.source_status} shape={None if d.output is None else d.output.shape} | "
          f"coded crc={c.crc_status} status={c.source_status} | correction={r.correction.status}")
    if d.output is not None:
        Image.fromarray(d.output).save(f"/downloads/demo_direct_{int(snr)}dB.png")
    if c.output is not None:
        Image.fromarray(c.output).save(f"/downloads/demo_coded_{int(snr)}dB.png")
Image.fromarray(rgb).save("/downloads/demo_original.png")
print("\nOK: single channel per run, previews labelled unverified.")
