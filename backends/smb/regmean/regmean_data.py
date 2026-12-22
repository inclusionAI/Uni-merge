"""Frozen calibration sampling and answer-free Qwen multimodal calibration inputs."""
import hashlib,json,random,re
from pathlib import Path
import sys

_repo = str(Path(__file__).resolve().parents[3])
if _repo not in sys.path:
    sys.path.append(_repo)
from core.calibration_inputs import first_prompt

# Example paths for the standalone sampling utility. The unified launcher
# supplies calibration sources explicitly.
ROOT=Path('/data/calibration')
TRAIN=[
 [ROOT/'perception/train-1.jsonl',ROOT/'perception/train-2.jsonl'],
 [ROOT/'ocr/train.jsonl'],
 [ROOT/'video/train-1.jsonl',ROOT/'video/train-2.jsonl']]
TEST_ROOT=Path('/data/evaluation')
TEST=[[TEST_ROOT/'perception/test.jsonl'],
 [TEST_ROOT/'ocr/test.jsonl'],
 [TEST_ROOT/'video/test.jsonl']]

def sample(mode, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    for expert,files in enumerate(TRAIN if mode=='train' else TEST):
        target=destination/f'expert_{expert}.jsonl'
        if target.exists():raise FileExistsError(target)
        selected=[]
        for source in files:
            raw=source.read_bytes();lines=raw.splitlines()
            if any(not l.strip() for l in lines):raise ValueError(f'Blank line in {source}')
            count=256//len(files)
            indices=sorted(random.Random(42).sample(range(len(lines)),count)) if mode=='train' else list(range(256))
            digest=hashlib.sha256(raw).hexdigest()
            for i in indices:
                selected.append(dict(source=str(source),line_number=i,source_sha256=digest,
                                     row=json.loads(lines[i])))
        assert len(selected)==256
        target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')

def load_sample_records(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]

def messages(row):
    system, question = first_prompt(row)
    turns = []
    if system is not None:
        turns.append({'role': 'system', 'content': system})
    turns.append({'role': 'user', 'content': question})
    # question+images records may omit textual media placeholders.
    for kind in ('image','video'):
        marker='<'+kind+'>'
        if row.get(kind+'s') and not any(marker in t['content'] for t in turns):
            turns[-1]['content']=(marker+'\n')*len(row[kind+'s'])+turns[-1]['content']
    media={'image':iter(row.get('images',[])), 'video':iter(row.get('videos',[]))}
    output=[]
    for turn in turns:
        if not isinstance(turn['content'],str):raise ValueError('Expected text with media placeholders')
        content=[]
        for piece in re.split(r'(<image>|<video>)',turn['content']):
            if piece in ('<image>','<video>'):
                kind=piece[1:-1]
                try:value=next(media[kind])
                except StopIteration:raise ValueError('Missing media for placeholder')
                entry={'type':kind}
                if kind=='video' and isinstance(value,dict):
                    frames=value.get('frames')
                    if frames is None:raise ValueError('Unknown video dictionary')
                    entry['video']=frames
                    entry['fps']=value.get('fps',row.get('frame_fps',2.0))
                else:entry[kind]=value
                if kind=='video' and 'fps' not in entry:entry['fps']=row.get('frame_fps',2.0)
                content.append(entry)
            elif piece:content.append({'type':'text','text':piece})
        output.append(dict(role=turn['role'],content=content))
    for stream in media.values():
        if next(stream,None) is not None:raise ValueError('Unused media without placeholder')
    return output

def inputs(processor,row):
    from qwen_vl_utils import process_vision_info
    msg=messages(row)
    text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    images,videos,kwargs=process_vision_info(msg,return_video_kwargs=True,return_video_metadata=True,
        image_patch_size=processor.image_processor.patch_size)
    if videos:
        videos,metadata=zip(*videos)
        kwargs['video_metadata']=list(metadata)
    result=processor(text=[text],images=images,videos=list(videos) if videos else None,
                     return_tensors='pt',padding=False,**kwargs)
    if 'attention_mask' in result and not bool(result['attention_mask'].all()):
        raise ValueError('Unexpected padding in single-example calibration')
    return result
