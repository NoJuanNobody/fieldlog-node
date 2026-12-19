"""Local recorded speech. Use a shared time origin for mic and system audio."""
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import sherpa_onnx as so

RATE = 16000
WINDOW = 1800


def detector(models, count):
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(models / 'segment.onnx'))),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(models / 'embed.onnx')),
        clustering=so.FastClusteringConfig(num_clusters=count, threshold=0.78),
        min_duration_on=0.22, min_duration_off=0.35)
    if not config.validate():
        raise RuntimeError('Missing speaker models')
    return so.OfflineSpeakerDiarization(config)


def regions(engine, samples):
    if len(samples) < RATE // 4 or np.max(np.abs(samples)) < 0.001:
        return []
    found = engine.process(samples).sort_by_start_time()
    spans = []
    for part in found:
        start, end = part.start, part.end
        if spans and spans[-1][2] == part.speaker and start - spans[-1][1] < 1.3:
            spans[-1][1] = max(end, spans[-1][1])
        else:
            spans.append([start, end, part.speaker])
    return spans


def decode(files, whisper, model, language):
    cmd = [whisper, '-m', model, '-l', language, '-oj', '-np', '-nth', '0.65', '-et', '2.4']
    for path in files:
        cmd.extend(['-f', str(path)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=1800)
    for path in files:
        output = Path(str(path)+'.json')
        result = json.loads(output.read_text())
        words = [x['text'].strip() for x in result['transcription']
                 if not x['text'].strip().startswith(('[', '('))]
        yield ' '.join(' '.join(words).split())
        output.unlink()
        path.unlink()


def transcribe(source, models, dual, ffmpeg, whisper, model, language, count="-1"):
    engine = detector(models, int(count))
    turns = []
    for channel in (['Mic', 'System'] if dual else ['']):
        raw = source.parent / 'speaker-audio.pcm'
        cmd = [ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(source), '-vn']
        if dual:
            cmd += ['-af', 'pan=mono|c0='+('FL' if channel == 'Mic' else 'FR')]
        subprocess.run(cmd+['-ar', str(RATE), '-ac', '1', '-f', 's16le', str(raw)],
                       check=True, timeout=1800)
        if not raw.stat().st_size:
            continue
        pcm = np.memmap(raw, dtype='<i2', mode='r')
        for offset in range(0,len(pcm),WINDOW*RATE):
            window = pcm[offset:offset+WINDOW*RATE]
            spans = regions(engine,window.astype('float32') / 32768)
            labels = {}
            for first in range(0,len(spans),32):
                batch = spans[first:first+32]
                files = []
                for n,(start,end,speaker) in enumerate(batch):
                    pos = first+n
                    left = max(0,start-.16,spans[pos-1][1] if pos else 0)
                    right = min(end+.2, max(end, spans[pos+1][0])) if pos+1<len(spans) else end+.2
                    # Keep overlap in the earlier turn, without repeating the same audio.
                    if right-left < .15:
                        continue
                    path = source.parent / f'turn-{pos}.wav'
                    with wave.open(str(path),'wb') as f:
                        f.setparams((1,2,RATE,0,'NONE','NONE'))
                        f.writeframes(window[int(left*RATE):int(right*RATE)].tobytes())
                    files.append((path,start,speaker))
                if not files:
                    continue
                texts = decode([x[0] for x in files],whisper,model,language)
                for text,(_,start,speaker) in zip(texts,files):
                    if not text:
                        continue
                    number = labels.setdefault(speaker,len(labels)+1)
                    label = f'Speaker {number}'
                    if channel:
                        label = f'{channel} · {label}'
                    if len(pcm)>WINDOW*RATE:
                        label = f'Part {offset//(WINDOW*RATE)+1} · {label}'
                    turns.append((offset/RATE+start,label,text))
        del window,pcm
        raw.unlink()
    return sorted(turns,key=lambda turn:turn[0])


if __name__ == '__main__':
    src,models,dual,*args=sys.argv[1:]
    print(json.dumps(transcribe(Path(src),Path(models),dual=='1',*args)))
