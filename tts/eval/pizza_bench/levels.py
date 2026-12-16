"""Gain-match the comparison clips without recompression; FFmpeg MPEG-2 mono only."""
import array
import math
import subprocess
from pathlib import Path


def decode(data):
    return array.array('f', subprocess.check_output([
        'ffmpeg', '-loglevel', 'error', '-i', 'pipe:0', '-f', 'f32le', '-'], input=data))


def levels(samples):
    rms = math.sqrt(sum(x*x for x in samples) / len(samples))
    return 20*math.log10(rms), 20*math.log10(max(map(abs, samples)))


def adjust(data, steps):
    # MPEG-2 Layer III, 24 kHz mono, no CRC; skip ID3 and the Info frame.
    buf = bytearray(data)
    i = buf.index(b'\xff\xf3\x84\xc0')
    assert buf[i+13:i+17] == b'Info'
    i += 192
    while i < len(buf):
        assert buf[i:i+3] == b'\xff\xf3\x64' and buf[i+3] >> 6 == 3
        # The 8-bit global_gain field starts 30 bits into the side information.
        word = int.from_bytes(buf[i+7:i+9], 'big')
        gain = (word >> 2) & 255
        if gain:
            assert 0 <= gain + steps <= 255
            buf[i+7:i+9] = (word + (steps << 2)).to_bytes(2, 'big')
        i += 144
    assert i == len(buf)
    return bytes(buf)


if __name__ == '__main__':
    Path('leveled').mkdir(exist_ok=True)
    for path in sorted(Path('clips').glob('*.mp3')):
        data = path.read_bytes()
        samples = decode(data)
        rms, peak = levels(samples)
        step_db = 20*math.log10(2)/4
        steps = min(round((-20-rms)/step_db), math.floor((-0.3-peak)/step_db))
        new = adjust(data, steps)
        output = decode(new)
        factor = 2**(steps/4)
        assert len(output) == len(samples) and max(abs(a*factor-b) for a, b in zip(samples, output)) < 1e-4
        level, top = levels(output)
        assert top < 0
        (Path('leveled') / path.name).write_bytes(new)
        print(f'{path.stem:16} {rms:5.1f} -> {level:5.1f} dBFS, peak {top:5.1f} dBFS')
