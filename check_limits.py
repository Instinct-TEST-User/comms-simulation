import io, time
import numpy as np
from PIL import Image
import app
from infotheory import pipeline

def photo(w, h, path):
    rng = np.random.default_rng(1)
    base = (np.mgrid[0:h, 0:w][1] * 255 // w).astype(np.uint8)
    arr = np.dstack([base, base[::-1], (base // 2 + 40)]).astype(np.uint8)
    noise = rng.integers(-12, 12, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=88)
    return open(path, "rb").read()

for w, h in ((4032, 3024), (6000, 4000)):
    data = photo(w, h, f"/tmp/photo_{w}x{h}.jpg")
    t0 = time.time()
    rgb, note = app.load_image_with_note(data)
    load_s = time.time() - t0
    print(f"{w}x{h} JPEG {len(data)/1e6:.1f} MB -> accepted, {rgb.shape}, load {load_s:.2f}s")
    print("   note:", note)
    t0 = time.time()
    r = pipeline.transmit_image(rgb, quality=50, eb_n0_db=6.0, seed=4)
    sim_s = time.time() - t0
    print(f"   simulation {sim_s:.1f}s | frame {r.frame_bit_count/8/1024:.0f} KiB | "
          f"direct crc={r.direct.reception.crc_status} status={r.direct.reception.source_status} | "
          f"coded crc={r.coded.reception.crc_status} status={r.coded.reception.source_status}")
    if r.image_quality and r.image_quality.original_vs_corrected:
        print(f"   PSNR original vs coded {r.image_quality.original_vs_corrected[1]:.1f} dB")

print("\nARABIC vs ENGLISH (same number of characters)")
ar = "هندسة الاتصالات والمعلومات في كلية الهندسة بجامعة بني سويف هذا العام"
en = "Communication and information engineering at the faculty this year 2026"
print("chars:", len(ar), len(en))
for label, text in (("arabic", ar), ("english", en)):
    for snr in (8.0, 6.0, 4.0):
        r = pipeline.transmit_text(text, "huffman", eb_n0_db=snr, seed=21)
        c = r.coded.reception
        stats = r.source.statistics
        print(f"  {label:8s} {snr:4.1f} dB | bits/symbol {stats.average_code_length:.2f} | "
              f"frame {r.frame_bit_count} bits | channel errors {r.coded.channel.error_count:4d} | "
              f"coded exact={c.output == text} crc={c.crc_status} | direct exact={r.direct.reception.output == text}")
