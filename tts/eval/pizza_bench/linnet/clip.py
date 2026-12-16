from pathlib import Path
import subprocess
from adapter import synth

text = "Unfortunately the universe doesn't agree with me. We'll see which one of us is still standing when this is over."
audio, sr = synth(text)
assert sr == 24000
out = Path('../clips/linnet.mp3')
out.parent.mkdir(exist_ok=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-',
                '-c:a', 'libmp3lame', '-b:a', '48k', str(out)], input=audio.astype('<f4').tobytes(), check=True)
