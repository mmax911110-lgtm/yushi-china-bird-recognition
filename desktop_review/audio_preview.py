"""Bounded audio decoding, true FFT spectrograms and local WAV playback."""
from pathlib import Path
import hashlib
import json
import math
import sys


def dependencies(root):
    vendor=str(Path(root)/'vendor/audio')
    if vendor not in sys.path:sys.path.append(vendor)


def prepare_preview(root,path,view='overview',start=0.0):
    """Run in a worker. Cache by actual bytes, view, time and transform version."""
    dependencies(root)
    from .local_library import sha256
    import soundfile as sf
    import numpy as np
    from PIL import Image
    path=Path(path)
    digest=sha256(path)
    limit=3.0 if view=='evidence' else 20.0 if view=='guide' else 12.0
    with sf.SoundFile(str(path)) as f:
        duration=f.frames/f.samplerate
        if duration<=0:raise ValueError('录音为空')
        first=min(max(0,round(start*f.samplerate)),f.frames-1)
        frames=min(f.frames-first,round(limit*f.samplerate))
        # Limit channels/rate before allocating a preview; normal input remains fully supported.
        if f.channels>32 or f.samplerate>384000:raise ValueError('录音声道数或采样率异常')
        f.seek(first);samples=f.read(frames,dtype='float32',always_2d=True).mean(axis=1)
        rate=f.samplerate
    np.nan_to_num(samples,copy=False,nan=0,posinf=0,neginf=0)
    if rate>48000:
        import soxr
        samples=soxr.resample(samples,rate,48000);plot_rate=48000
    else:plot_rate=rate
    nfft=2**max(5,round(math.log2(plot_rate*.024)))
    hop=max(nfft//4,math.ceil(len(samples)/1000))
    padded=np.pad(samples,(nfft//2,nfft//2))
    windows=np.lib.stride_tricks.sliding_window_view(padded,nfft)[::hop]
    hz=plot_rate/nfft;bins=int(min(10000,plot_rate/2)/hz)+1
    magnitude=np.abs(np.fft.rfft(windows*np.hanning(nfft),axis=1)[:,:bins])
    peak=magnitude.max()
    levels=np.zeros_like(magnitude) if peak<=0 else np.clip(1+20*np.log10(np.maximum(magnitude/peak,1e-3))/60,0,1)
    stops=np.array([[20,38,45],[46,79,101],[53,133,143],[208,175,111],[255,234,162]])
    palette=np.stack([np.interp(np.arange(256),np.linspace(0,255,len(stops)),c) for c in stops.T],axis=1).astype('uint8')
    image=Image.fromarray(palette[(levels.T[::-1]*255).astype('uint8')]).resize((720,190))
    key=hashlib.sha256(json.dumps([digest,view,first,frames,'hann-fft-v1']).encode()).hexdigest()
    cache=Path(root)/'cache/spectrograms';cache.mkdir(parents=True,exist_ok=True)
    image_path=cache/(key+'.png');wav=cache/(key+'.wav')
    if not image_path.exists():image.save(image_path)
    if not wav.exists():sf.write(str(wav),samples,plot_rate,subtype='PCM_16')
    # A bounded cache; original files and archived recordings are never removed.
    files=[]
    for candidate in cache.glob('*'):
        try:files.append((candidate.stat().st_mtime,candidate))
        except FileNotFoundError:continue
    files.sort(key=lambda entry:entry[0],reverse=True)
    for _,old in files[128:]:
        if old.suffix in ('.png','.wav'):
            try:old.unlink()
            except OSError:pass
    return {'image':image,'image_path':str(image_path),'wav':str(wav),
            'start':first/rate,'end':(first+frames)/rate,'max_khz':(bins-1)*hz/1000,'source_sha256':digest}


class Player:
    def __init__(self):
        self.opened=False

    def play(self,path):
        path=Path(path).resolve()
        if not path.is_file() or path.suffix!='.wav' or any(c in str(path) for c in ('"','\n','\r')):raise ValueError('播放文件无效')
        self.stop()
        import winsound
        winsound.PlaySound(str(path),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
        self.opened=True

    def stop(self):
        if self.opened:
            import winsound
            try:winsound.PlaySound(None,0)
            finally:self.opened=False
