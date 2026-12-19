# @title 1. Install dependencies and download VisDrone2019-DET
import sys, subprocess, zipfile, os, json, time, random, shutil, hashlib, pathlib
from pathlib import Path
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.3.161', 'pycocotools', 'python-docx'], check=True)
import torch, ultralytics, cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from PIL import Image
from tqdm.auto import tqdm
from ultralytics import YOLO
from IPython.display import display
assert torch.cuda.is_available(), 'Select Runtime > Change runtime type > T4 GPU, then run again.'
print('GPU:', torch.cuda.get_device_name(0), '| YOLO:', ultralytics.__version__)
WORK = Path('/content/visdrone_assignment'); WORK.mkdir(exist_ok=True)
RAW = WORK / 'raw'; RAW.mkdir(exist_ok=True)
OUT = WORK / 'submission'; OUT.mkdir(exist_ok=True)
for split in ['train','val','test-dev']:
    folder = 'VisDrone2019-DET-' + split
    if not (RAW / folder / 'annotations').is_dir():
        archive = RAW / (folder + '.zip')
        url = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/' + archive.name
        if not archive.exists():
            print('Downloading', folder, flush=True)
            subprocess.run(['curl','-fL','--retry','3','--retry-delay','2','-o',str(archive)+'.part',url],check=True)
            Path(str(archive)+'.part').rename(archive)
        print('Extracting', folder, flush=True)
        with zipfile.ZipFile(archive) as z: z.extractall(RAW)
        assert (RAW / folder / 'annotations').is_dir(), f'Missing annotations for {folder}'
    print(folder, len(list((RAW / folder / 'images').glob('*.jpg'))), 'images')
print('Dataset ready.')

# @title 2. Preprocess a fixed, six-class VisDrone subset
# The original COCO and VisDrone taxonomies differ. Use their shared object classes.
SEED, IMGSZ, BATCH, EPOCHS, LR = 42, 640, 16, 15, 0.001
LIMITS = {'train':600, 'val':150, 'test':200}  # set to None for full official splits
NAMES = ['person','bicycle','car','motorcycle','bus','truck']
VIS_MAP = {1:0,2:0,3:1,4:2,10:3,9:4,6:5}  # merge VisDrone pedestrian + people
COCO_MAP = {0:0,1:1,2:2,3:3,5:4,7:5}
CONF, IOU, NMS_IOU, MAXDET, MINCONF = .25,.50,.70,1000,.001
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
CONFIG = dict(seed=SEED, imgsz=IMGSZ, batch=BATCH, epochs=EPOCHS, lr0=LR, optimizer='AdamW', conf=CONF, match_iou=IOU, nms_iou=NMS_IOU, max_det=MAXDET, min_conf=MINCONF, limits=LIMITS, shared_classes=NAMES, visdrone_map=VIS_MAP, coco_map=COCO_MAP, architecture='YOLOv8n')
DATA = WORK / ('shared6_' + hashlib.md5(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()[:10]); DATA.mkdir(exist_ok=True)
records, manifests, hashes = {}, [], set()
for k, (split, raw_split) in enumerate([('train','train'),('val','val'),('test','test-dev')]):
    source = RAW / ('VisDrone2019-DET-' + raw_split)
    pool = sorted((source/'images').glob('*.jpg'))
    assert pool, f'Empty official {split} split'
    chosen = sorted(random.Random(SEED+k).sample(pool,min(LIMITS[split] or len(pool),len(pool))))
    image_dir, label_dir = DATA/'images'/split, DATA/'labels'/split
    image_dir.mkdir(parents=True,exist_ok=True); label_dir.mkdir(parents=True,exist_ok=True)
    records[split] = []
    for p in tqdm(chosen,desc='Converting '+split):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest not in hashes, 'Identical image found in selected splits: '+p.name
        hashes.add(digest)
        target = image_dir/p.name
        if not target.exists(): os.link(p,target)
        with Image.open(p) as im: w,h = im.size
        labels, gt, ignore = [],[],[]
        ann = source/'annotations'/(p.stem+'.txt')
        assert ann.exists(), f'Missing annotation: {p.name}'
        for line in ann.read_text().splitlines():
            fields = line.strip().split(',')
            if len(fields)<6: continue
            x,y,bw,bh,score,cat = map(int,fields[:6])
            x1,y1,x2,y2 = max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
            if x2<=x1 or y2<=y1: continue
            box = [float(x1),float(y1),float(x2),float(y2)]
            if score==0 or cat not in VIS_MAP:
                ignore.append(box); continue
            c = VIS_MAP[cat]
            gt.append((c,box))
            labels.append(f'{c} {(x1+x2)/(2*w):.7f} {(y1+y2)/(2*h):.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}')
        (label_dir/(p.stem+'.txt')).write_text('\n'.join(labels)+ ('\n' if labels else ''))
        records[split].append(dict(path=str(target),name=p.name,w=w,h=h,gt=gt,ignore=ignore))
        counts = np.bincount([c for c,b in gt],minlength=len(NAMES))
        manifests.append(dict(split=split, filename=p.name,sha256=digest,objects=len(gt),ignored=len(ignore),**{n:int(v) for n,v in zip(NAMES,counts)}))
    assert len(list(image_dir.glob('*.jpg')))==len(chosen), 'Unexpected stale files'
    print(f'{split}: {len(chosen)} of {len(pool)} official images')
manifest = pd.DataFrame(manifests); manifest.to_csv(OUT/'dataset_manifest.csv',index=False)
summary = manifest.groupby('split')[['objects','ignored']+NAMES].sum(); summary.insert(0,'images',manifest.groupby('split').size())
assert (summary[NAMES] > 0).all().all(), 'A shared class is absent from a split; increase subset sizes.'
summary.to_csv(OUT/'dataset_summary.csv'); display(summary)
DATA_YAML = DATA/'visdrone_shared6.yaml'
DATA_YAML.write_text(yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/val',test='images/test',names=dict(enumerate(NAMES))),sort_keys=False))
shutil.copy2(DATA_YAML,OUT/'visdrone_shared6.yaml')
(OUT/'experiment_config.json').write_text(json.dumps(CONFIG,indent=2))
print('No duplicate image hashes across selected splits. Ready for training.')

# @title 3. Fine-tune YOLOv8n on training images (validate on val only)
# Check all label formatting before starting training.
for split in ('train','val','test'):
    for rec in records[split]:
        lines = (DATA/'labels'/split/(Path(rec['name']).stem+'.txt')).read_text().splitlines()
        assert len(lines)==len(rec['gt']) and all(len(row.split())==5 for row in lines), 'Invalid YOLO labels'
print('All selected labels validated.')
BASE_WEIGHTS = 'yolov8n.pt'
base = YOLO(BASE_WEIGHTS)
assert all(base.names[c]==NAMES[v] for c,v in COCO_MAP.items()), 'Unexpected pretrained taxonomy'
RUN_NAME = 'yolov8n_shared6_seed42_' + DATA.name.split('_')[-1]
trainer = YOLO(BASE_WEIGHTS)
train_result = trainer.train(data=str(DATA_YAML),epochs=EPOCHS,imgsz=IMGSZ,batch=BATCH,
    optimizer='AdamW',lr0=LR,seed=SEED,deterministic=True,device=0,workers=2,
    project=str(WORK/'runs'),name=RUN_NAME,exist_ok=True,patience=0,close_mosaic=5,
    max_det=MAXDET,plots=True,pretrained=True,verbose=True,amp=True,cache=False)
TRAIN_DIR = Path(trainer.trainer.save_dir)
BEST = TRAIN_DIR/'weights'/'best.pt'
assert BEST.is_file(), 'Training must finish and select validation best.pt'
for name in ['args.yaml','results.csv','results.png','confusion_matrix.png','confusion_matrix_normalized.png']:
    if (TRAIN_DIR/name).exists(): shutil.copy2(TRAIN_DIR/name,OUT/name)
shutil.copy2(BEST,OUT/'best.pt')
print('Best checkpoint saved:', BEST)
print('Training config:', TRAIN_DIR/'args.yaml')
del trainer
import gc; gc.collect(); torch.cuda.empty_cache()

# @title 4. Evaluate both models on exactly the same 200 test images
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from collections import defaultdict
TEST = records['test']; assert len(TEST)==len(set(r['name'] for r in TEST))
assert BEST.is_file()
finetuned = YOLO(str(BEST)); assert [finetuned.names[i] for i in range(6)]==NAMES
# COCO-style GT: excluded classes and ignored VisDrone regions are crowd/ignore boxes
# for each shared class. Both models receive identical evaluation treatment.
images, anns = [],[]; ann_id = 1
for i,rec in enumerate(TEST,1):
    rec['id']=i; images.append(dict(id=i,file_name=rec['name'],width=rec['w'],height=rec['h']))
    for c,box in rec['gt']:
        x,y,X,Y = box; bw,bh=X-x,Y-y
        anns.append(dict(id=ann_id,image_id=i,category_id=c+1,bbox=[x,y,bw,bh],area=bw*bh,iscrowd=0)); ann_id+=1
    for box in rec['ignore']:
        x,y,X,Y=box; bw,bh=X-x,Y-y
        for c in range(6):
            anns.append(dict(id=ann_id,image_id=i,category_id=c+1,bbox=[x,y,bw,bh],area=bw*bh,iscrowd=1)); ann_id+=1
coco_gt = COCO(); coco_gt.dataset = dict(info={},licenses=[],images=images,annotations=anns,categories=[dict(id=i+1,name=n) for i,n in enumerate(NAMES)]); coco_gt.createIndex()
(OUT/'test_ground_truth.json').write_text(json.dumps(coco_gt.dataset))
ids = {r['name']:r['id'] for r in TEST}; by_id = {r['id']:r for r in TEST}
paths = [r['path'] for r in TEST]

def predict_test(model,mapping):
    params = dict(imgsz=IMGSZ,conf=MINCONF,iou=NMS_IOU,max_det=MAXDET,classes=list(mapping),batch=1,device=0,verbose=False,half=False)
    # 3 warm-up images excluded from timing; final measurements use all test images.
    model.predict(paths[:3],**params)
    dets, speed, found = [],[],[]
    for result in tqdm(model.predict(paths,stream=True,**params),total=len(paths),desc='Test inference'):
        i=ids[Path(result.path).name]; found.append(i); speed.append(result.speed)
        for x,y,X,Y,conf,cls in result.boxes.data.detach().cpu().numpy():
            if X>x and Y>y and int(cls) in mapping:
                dets.append(dict(image_id=i,category_id=mapping[int(cls)]+1,bbox=[float(x),float(y),float(X-x),float(Y-y)],score=float(conf)))
    assert sorted(found)==sorted(ids.values()),'Missing or repeated test images'
    return dets,pd.DataFrame(speed)

def score_model(dets,speeds,label):
    if dets: dt=coco_gt.loadRes(dets)
    else:
        dt=COCO();dt.dataset=dict(images=images,categories=coco_gt.dataset['categories'],annotations=[]);dt.createIndex()
    ev=COCOeval(coco_gt,dt,'bbox');ev.params.imgIds=sorted(ids.values());ev.params.maxDets=[1,10,MAXDET]
    ev.evaluate();ev.accumulate()
    prec=ev.eval['precision']; avg=lambda a: float(np.mean(a[a>=0])) if np.any(a>=0) else float('nan')
    i50=int(np.where(np.isclose(ev.params.iouThrs,.5))[0][0]); small_idx=ev.params.areaRngLbl.index('small')
    ap50=avg(prec[i50,:,:,0,-1]); ap=avg(prec[:,:,:,0,-1]); ap_small=avg(prec[:,:,:,small_idx,-1])
    class_rows=[]
    for j,name in enumerate(NAMES):
        class_rows.append(dict(model=label,class_name=name,mAP50=avg(prec[i50,:,j,0,-1]),mAP50_95=avg(prec[:,:,j,0,-1])))
    tp=fp=0; scores=[];tp_scores=[]; matched=set(); valid_gt=set()
    for e in ev.evalImgs:
        if e is None or list(e['aRng'])!=list(ev.params.areaRng[0]):continue
        dscore=np.asarray(e['dtScores']); keep=(dscore>=CONF) & ~e['dtIgnore'][i50].astype(bool)
        m=np.asarray(e['dtMatches'][i50]); good=keep & (m>0)
        tp+=int(good.sum()); fp+=int((keep & (m==0)).sum()); scores+=dscore[keep].tolist();tp_scores+=dscore[good].tolist();matched.update(m[good].astype(int))
        valid_gt.update(int(gid) for gid,ignored in zip(e['gtIds'],e['gtIgnore']) if not ignored)
    fn=len(valid_gt-matched); assert tp==len(matched)
    small={gid for gid in valid_gt if coco_gt.anns[gid]['area']<32**2}
    crowded={gid for gid in valid_gt if len(by_id[coco_gt.anns[gid]['image_id']]['gt'])>=25}
    avg_ms=float(speeds['inference'].mean()); pipeline_ms=float(speeds[['preprocess','inference','postprocess']].sum(axis=1).mean())
    metrics=dict(Model=label,Precision=tp/max(tp+fp,1),Recall=tp/max(tp+fn,1),mAP50=ap50,mAP50_95=ap,AP_small=ap_small,Small_recall=len(small&matched)/max(len(small),1),Crowded_recall=len(crowded&matched)/max(len(crowded),1),TP=tp,FP=fp,FN=fn,Mean_confidence=float(np.mean(scores)) if scores else 0,TP_mean_confidence=float(np.mean(tp_scores)) if tp_scores else 0,Inference_ms=avg_ms,Pipeline_ms=pipeline_ms,FPS=1000/pipeline_ms,Test_images=len(TEST),Small_GT=len(small),Crowded_GT=len(crowded))
    return metrics,class_rows

predictions, speed_data, rows, classes = {},{},[],[]
for label,model,mapping in [('Baseline',base,COCO_MAP),('Fine-tuned',finetuned,dict(enumerate(range(6))))]:
    print('Evaluating:',label)
    det,speed=predict_test(model,mapping)
    predictions[label]=det;speed_data[label]=speed
    (OUT/(label.lower().replace('-','_')+'_predictions.json')).write_text(json.dumps(det))
    speed.to_csv(OUT/(label.lower().replace('-','_')+'_inference_times.csv'),index=False)
    metric,perclass=score_model(det,speed,label);rows.append(metric);classes+=perclass
metrics=pd.DataFrame(rows).set_index('Model'); per_class=pd.DataFrame(classes)
metrics.to_csv(OUT/'performance_comparison.csv');per_class.to_csv(OUT/'per_class_AP.csv',index=False)
display(metrics.T.round(4));display(per_class.round(4))
print('Precision and recall: confidence >= 0.25, IoU >= 0.50; AP uses confidence >= 0.001, IoU 0.50:0.95, max 1000 detections per image. FPS excludes disk I/O and display.')

# @title 5. Create graphs, confidence comparison, and five matched visual examples
plt.style.use('seaborn-v0_8-whitegrid')
COLORS=['#4772AB','#24A18D']
fig,axes=plt.subplots(1,2,figsize=(14,5),gridspec_kw={'width_ratios':[2.3,1]})
keys=['Precision','Recall','mAP50','mAP50_95','AP_small','Crowded_recall']
metrics[keys].T.plot.bar(ax=axes[0],color=COLORS,rot=25,width=.75);axes[0].set_ylim(0,1);axes[0].set_ylabel('Score (0–1)');axes[0].set_title('Held-out detection accuracy')
for c in axes[0].containers: axes[0].bar_label(c,fmt='%.2f',fontsize=8,padding=2)
metrics[['Inference_ms','Pipeline_ms']].T.plot.bar(ax=axes[1],color=COLORS,rot=0);axes[1].set_ylabel('Milliseconds / image');axes[1].set_title('Timing (lower is better)')
for c in axes[1].containers: axes[1].bar_label(c,fmt='%.1f',fontsize=9,padding=2)
axes[1].legend().remove();fig.tight_layout();fig.savefig(OUT/'performance_graph.png',dpi=200,bbox_inches='tight');plt.show()
fig,axes=plt.subplots(1,2,figsize=(12,4));metrics[['Mean_confidence','TP_mean_confidence']].T.plot.bar(ax=axes[0],color=COLORS,rot=0);axes[0].set_ylim(0,1);axes[0].set_title('Mean confidence at threshold 0.25');axes[0].set_ylabel('Mean confidence')
for c in axes[0].containers: axes[0].bar_label(c,fmt='%.3f',fontsize=9)
per_class.pivot(index='class_name',columns='model',values='mAP50').reindex(NAMES).plot.bar(ax=axes[1],color=COLORS,rot=25);axes[1].set_ylim(0,1);axes[1].set_ylabel('AP@0.5');axes[1].set_title('AP by shared class');fig.tight_layout();fig.savefig(OUT/'confidence_and_class_AP.png',dpi=200,bbox_inches='tight');plt.show()
log=pd.read_csv(TRAIN_DIR/'results.csv');log.columns=log.columns.str.strip()
fig,axes=plt.subplots(2,2,figsize=(11,7)); ep=log['epoch']
for ax,loss in zip(axes.flat,['box_loss','cls_loss','dfl_loss']):
    ax.plot(ep,log['train/'+loss],marker='o',label='Train');ax.plot(ep,log['val/'+loss],marker='s',label='Validation');ax.set_title(loss.replace('_',' ').title());ax.set_xlabel('Epoch');ax.legend()
axes[1,1].plot(ep,log['metrics/mAP50(B)'],marker='o',label='mAP50');axes[1,1].plot(ep,log['metrics/mAP50-95(B)'],marker='s',label='mAP50:95');axes[1,1].set_title('Validation AP');axes[1,1].set_xlabel('Epoch');axes[1,1].set_ylim(0,1);axes[1,1].legend();fig.tight_layout();fig.savefig(OUT/'training_validation_curves.png',dpi=200,bbox_inches='tight');plt.show()
# Fixed random sample chosen independently of detection quality.
examples=random.Random(SEED+99).sample(TEST,5);sample_dir=OUT/'detections';sample_dir.mkdir(exist_ok=True)
(OUT/'visual_sample_ids.txt').write_text('\n'.join(r['name'] for r in examples))
palette=[(255,100,60),(60,220,190),(50,190,255),(220,95,240),(110,255,90),(255,210,70)]
lookup={label:defaultdict(list) for label in predictions}
for label,pred in predictions.items():
    for d in pred:
        if d['score']>=CONF: lookup[label][d['image_id']].append(d)

def annotate(bgr, boxes, prediction=False):
    canvas=bgr.copy(); scale=max(.33,min(.65,canvas.shape[1]/2200));thick=max(1,round(canvas.shape[1]/1400))
    for c,xyxy,score in boxes:
        x,y,X,Y=map(int,xyxy);color=palette[c];cv2.rectangle(canvas,(x,y),(X,Y),color,thick)
        if prediction:
            text=f'{NAMES[c]} {score:.2f}';sz=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0];yy=max(sz[1]+2,y)
            cv2.rectangle(canvas,(x,yy-sz[1]-3),(x+sz[0]+2,yy+1),color,-1);cv2.putText(canvas,text,(x+1,yy-1),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),1,cv2.LINE_AA)
    return canvas

example_files=[]
for num,rec in enumerate(examples,1):
    bgr=cv2.imread(rec['path']);assert bgr is not None
    panels=[annotate(bgr,[(c,b,1.) for c,b in rec['gt']])]
    for label in ('Baseline','Fine-tuned'):
        pred=[]
        for d in lookup[label][rec['id']]:
            x,y,w,h=d['bbox'];pred.append((d['category_id']-1,[x,y,x+w,y+h],d['score']))
        panels.append(annotate(bgr,pred,True))
    fig,axes=plt.subplots(1,3,figsize=(17,5.5)); titles=[f'Ground truth ({len(rec["gt"])} boxes)',f'Baseline ({len(lookup["Baseline"][rec["id"]])} detections)',f'Fine-tuned ({len(lookup["Fine-tuned"][rec["id"]])} detections)']
    for ax,im,title,suffix in zip(axes,panels,titles,['ground_truth','baseline','fine_tuned']):
        cv2.imwrite(str(sample_dir/f'{num:02d}_{suffix}.jpg'),im);ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_title(title);ax.axis('off')
    fig.suptitle(rec['name']+' | same image; confidence threshold 0.25');fig.tight_layout();file=sample_dir/f'{num:02d}_comparison.png';fig.savefig(file,dpi=150,bbox_inches='tight');example_files.append(file);plt.show();plt.close(fig)
print('Saved 15 detection / GT images and 5 aligned comparisons.')

# @title 6. Record an actual 18-second detection video from a traffic-video stream
# Optional: set a local path or direct MP4 URL for your own 20+ second traffic/drone clip.
DEMO_SOURCE = '' # @param {type:'string'}
PUBLIC_SOURCES = ['https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4','https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4']
DEMO_SECONDS=18
from IPython.display import Video
source_used=None
for src in ([DEMO_SOURCE] if DEMO_SOURCE else PUBLIC_SOURCES):
    path=Path(src) if not src.startswith('http') else WORK/Path(src).name
    try:
        if src.startswith('http') and not path.exists(): subprocess.run(['curl','-fL','--retry','2','-o',str(path),src],check=True)
        cap=cv2.VideoCapture(str(path));fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if cap.isOpened() and fps>0 and n/fps>=15: source_used=src;break
        cap.release()
    except Exception as exc: print('Source unavailable:',exc)
assert source_used, 'Supply a valid traffic/drone clip >=15 seconds in DEMO_SOURCE.'
num_frames=min(round(DEMO_SECONDS*fps), n)
width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));factor=min(1.,1280/max(width,height));wout=max(2,int(width*factor)//2*2);hout=max(2,int(height*factor)//2*2)
raw_out=WORK/'demo_uncompressed.mp4';writer=cv2.VideoWriter(str(raw_out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(wout,hout));assert writer.isOpened()
frame_times=[];det_counts=[];demo_counts=np.zeros(6,dtype=int);preview=None;start=time.perf_counter()
for j in tqdm(range(num_frames),desc='Live sequential video inference'):
    tick=time.perf_counter();ok,bgr=cap.read()
    if not ok:break
    bgr=cv2.resize(bgr,(wout,hout)) if (wout,hout)!=(width,height) else bgr
    result=finetuned.predict(bgr,imgsz=IMGSZ,conf=CONF,iou=NMS_IOU,max_det=MAXDET,device=0,verbose=False)[0]
    rendered=result.plot(line_width=2,labels=True,conf=True)
    count=len(result.boxes);det_counts.append(count)
    demo_counts+=np.bincount(result.boxes.cls.cpu().numpy().astype(int),minlength=6)
    elapsed=time.perf_counter()-tick;frame_times.append(elapsed);rolling=1/np.mean(frame_times[-30:])
    cv2.rectangle(rendered,(0,0),(min(wout,500),64),(15,15,15),-1);cv2.putText(rendered,f'YOLOv8n fine-tuned | {rolling:.1f} FPS',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.66,(255,255,255),2,cv2.LINE_AA);cv2.putText(rendered,f'Detections: {count} | conf >= {CONF:.2f}',(10,49),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    writer.write(rendered)
    if preview is None and count>0: preview=rendered.copy()
    # Pace the prerecorded stream to the source frame rate; this is not webcam footage.
    time.sleep(max(0.,start+(j+1)/fps-time.perf_counter()))
cap.release();writer.release();duration=len(frame_times)/fps
assert 15<=duration<=20 and sum(det_counts)>0, 'Demo must have 15–20 seconds and visible detections; use a different clip.'
DEMO=OUT/'demo_detection.mp4';subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw_out),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(DEMO)],check=True)
check=cv2.VideoCapture(str(DEMO));assert check.isOpened() and int(check.get(cv2.CAP_PROP_FRAME_COUNT))==len(frame_times);check.release()
demo_info=dict(source=source_used,source_type='prerecorded video streamed sequentially at source frame rate',duration_seconds=duration,frames=len(frame_times),source_fps=fps,mean_processing_fps=1/float(np.mean(frame_times)),mean_detections_per_frame=float(np.mean(det_counts)),class_detections={name:int(n) for name,n in zip(NAMES,demo_counts)},license='Intel IoT DevKit sample-videos, CC BY 4.0' if not DEMO_SOURCE else 'User-supplied video')
(OUT/'demo_info.json').write_text(json.dumps(demo_info,indent=2));print(json.dumps(demo_info,indent=2));cv2.imwrite(str(OUT/'demo_preview.jpg'),preview)
display(Video(str(DEMO),embed=True,width=640))

# @title 7. Generate a five-page technical report, README and submission ZIP
# Enter GitHub repository URL here after creating/uploading the repository.
GITHUB_URL = '' # @param {type:'string'}
subprocess.run([sys.executable,'-m','pip','install','-q','reportlab','pymupdf','nbformat'],check=True)
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_LEFT
from xml.sax.saxutils import escape
import fitz, nbformat, re, importlib.metadata as md
assert len(metrics)==2 and len(example_files)==5 and DEMO.exists(), 'Complete all previous cells first.'
b,f=metrics.loc['Baseline'],metrics.loc['Fine-tuned']
def pct(v):return f'{100*v:.1f}%'
def pp(key):return f'{100*(f[key]-b[key]):+.1f} percentage points'
def higher(key):return 'fine-tuned model' if f[key]>b[key] else ('baseline' if b[key]>f[key] else 'both models equally')
def change(key):return 'increased' if f[key]>b[key] else ('decreased' if f[key]<b[key] else 'was unchanged')
repo_text=GITHUB_URL or 'Pending repository upload; add the final GitHub URL before submission.'
colab_url='https://colab.research.google.com/drive/1kEbHn6jxsdhhqSI_ZpBV-3yiqzppY04A'
style=getSampleStyleSheet(); NAVY=colors.HexColor('#16344B'); TEAL=colors.HexColor('#087E85'); LIGHT=colors.HexColor('#EAF2F5')
style.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=22,leading=26,textColor=NAVY,spaceAfter=10))
style.add(ParagraphStyle(name='ReportHeading',fontName='Helvetica-Bold',fontSize=16,leading=20,textColor=NAVY,spaceAfter=9))
style.add(ParagraphStyle(name='ReportSub',fontName='Helvetica-Bold',fontSize=11.5,leading=14,textColor=TEAL,spaceBefore=8,spaceAfter=4))
style.add(ParagraphStyle(name='ReportBody',fontName='Helvetica',fontSize=10.2,leading=14,spaceAfter=7,textColor=colors.HexColor('#273845')))
style.add(ParagraphStyle(name='ReportSmall',fontName='Helvetica',fontSize=8.8,leading=11.5,spaceAfter=5,textColor=colors.HexColor('#425666')))
story=[]
def para(t,kind='ReportBody'):story.append(Paragraph(escape(str(t)),style[kind]))
def header(t):para(t,'ReportHeading')
def sub(t):para(t,'ReportSub')
def table(rows,widths):
    data=[[Paragraph(escape(str(v)),ParagraphStyle('cell',fontName='Helvetica-Bold' if i==0 else 'Helvetica',fontSize=9,leading=11,textColor=colors.white if i==0 else NAVY)) for v in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.5,NAVY)]));story.append(t);story.append(Spacer(1,8))
def pic(path,maxw=490,maxh=220):
    with Image.open(path) as im: w,h=im.size
    scale=min(maxw/w,maxh/h);story.append(RLImage(str(path),width=w*scale,height=h*scale,hAlign='CENTER'));story.append(Spacer(1,4))
def page():story.append(PageBreak())
# Page 1: dataset and research design
para('AI 375 Computer Vision  |  Assignment 2','ReportSmall')
para('Small Object Detection Using YOLOv8','ReportTitle');para('Baseline versus fine-tuned model on VisDrone2019-DET','ReportHeading')
sub('Abstract')
para(f'This experiment compares an unchanged COCO-pretrained YOLOv8n with the same YOLOv8n variant fine-tuned on a subset of VisDrone. Both models were evaluated on {len(TEST)} identical held-out test-dev images, with six shared object classes. Test mAP@0.5 was {pct(b.mAP50)} for the baseline and {pct(f.mAP50)} after fine-tuning ({pp("mAP50")}); COCO-style small-object AP was {pct(b.AP_small)} and {pct(f.AP_small)}, respectively. The comparison tests whether adaptation to aerial imagery improves detection rather than assuming an improvement.')
sub('Dataset and experimental scope')
para('VisDrone2019-DET contains urban aerial scenes with crowded vehicles and pedestrians, many of which occupy only a few pixels after resizing. Official train, validation and labeled test-dev splits were preserved; fixed-seed random subsets were used to meet the Colab compute budget. Test images were never used for optimization or checkpoint selection.')
table([['Split','Official images','Selected images','Shared-class boxes']]+[[s,str(total),str(int(summary.loc[s,'images'])),str(int(summary.loc[s,'objects']))] for s,total in [('train',6471),('val',548),('test',1610)]],[115,122,122,130])
sub('Common-class taxonomy')
para('VisDrone separates pedestrian and people, whereas COCO uses person. These were merged. The other shared labels were bicycle, car, motorcycle (VisDrone motor), bus, and truck. Van, tricycle, awning-tricycle and ignored/other regions were excluded from the six-class training target and marked as ignored regions during test scoring. This avoids penalizing an original model for classes absent from its label vocabulary.')
para('Research question: Does fine-tuning improve small-object AP, overall accuracy and crowded-scene recall while retaining practical inference throughput?','ReportSmall')
# Page 2: training details
page();header('2. Preprocessing and methodology')
sub('Data pipeline')
para('Raw annotation rectangles were clipped to valid image bounds and normalized into YOLO center-x, center-y, width and height. Invalid boxes were removed. Each selected image was hashed; no exact duplicate images appeared across selections. The CSV manifest stores the selected filenames, hashes and per-class object counts. The six-class train and validation labels contain no test annotations. Ultralytics removed duplicate training labels during its validation scan.')
sub('Model training configuration')
table([['Parameter','Setting'],['Architecture / initialization','YOLOv8n; yolov8n.pt weights'],['Epochs / batch size',f'{EPOCHS} / {BATCH}'],['Input resolution',f'{IMGSZ} x {IMGSZ} nominal'],['Optimizer / initial LR',f'AdamW / {LR}'],['Seed / determinism',f'{SEED} / enabled'],['Checkpoint selection','Best validation fitness; no test selection'],['Hardware / library',f'{torch.cuda.get_device_name(0)} / Ultralytics {ultralytics.__version__}'],['Training augmentation','Ultralytics default detection augmentations; mosaic disabled for last 5 epochs']],[180,309])
para('The baseline used the unchanged pretrained model. The fine-tuned model retained the YOLOv8n backbone and neck and adapted the detection head from 80 to six classes; this is a necessary taxonomy change, so it has a slightly different head parameter count. Both models used the same input resolution and test prediction settings.')
sub('Evaluation protocol')
para('Precision and recall are micro-averaged at confidence >= 0.25 and IoU >= 0.50 from class-aware, one-to-one matching; TP, FP and FN exclude ignored detections. AP uses COCO-style 101-point interpolation across IoU thresholds 0.50 to 0.95, confidence >= 0.001 and a maximum of 1,000 detections per image to accommodate dense scenes. AP-small uses original bounding-box area below 32 x 32 pixels. FPS is 1,000 divided by mean preprocessing + model inference + postprocessing time; disk loading and display are not included. The protocol is COCO-style, not the official VisDrone leaderboard metric.')
# Page 3: numerical results
page();header('3. Test results and performance comparison')
para(f'Each model was evaluated on the same {len(TEST)} images and {int(b.TP+b.FN):,} shared-class ground-truth boxes, including {int(b.Small_GT):,} small boxes. Three warm-up images were processed before timing. Results below are measured, not illustrative.')
rows=[['Metric','Baseline','Fine-tuned','Difference']]
for label,key,fmt in [('Precision','Precision','p'),('Recall','Recall','p'),('mAP@0.5','mAP50','p'),('mAP@0.5:0.95','mAP50_95','p'),('AP-small','AP_small','p'),('Small-object recall','Small_recall','p'),('Crowded-scene recall','Crowded_recall','p'),('False positives','FP','i'),('Inference time (ms)','Inference_ms','n'),('Pipeline time (ms)','Pipeline_ms','n'),('Pipeline FPS','FPS','n')]:
    fmtv=lambda v: pct(v) if fmt=='p' else (str(int(v)) if fmt=='i' else f'{v:.2f}')
    diff=f'{100*(f[key]-b[key]):+.1f} pp' if fmt=='p' else (f'{int(f[key]-b[key]):+d}' if fmt=='i' else f'{f[key]-b[key]:+.2f}')
    rows.append([label,fmtv(b[key]),fmtv(f[key]),diff])
table(rows,[182,100,104,103]);pic(OUT/'performance_graph.png',489,175)
para('Figure 1. Held-out accuracy and latency comparison. Lower latency is better; higher AP, precision and recall are better. The per-image timing CSVs support the reported means.','ReportSmall')
# Page 4: training and qualitative evidence
page();header('4. Training and visual comparisons')
pic(OUT/'training_validation_curves.png',489,236)
para('Figure 2. Training and validation box, classification and distribution focal losses; validation AP across epochs. Checkpoint selection used validation only.','ReportSmall')
pic(example_files[0],489,155);para(f'Figure 3. The same held-out image ({examples[0]["name"]}) with ground truth, baseline and fine-tuned detections. All five random examples and all individual panels are included in the detections folder. Predictions use confidence >= 0.25.','ReportSmall')
pic(OUT/'confidence_and_class_AP.png',489,150);para(f'Figure 4. Mean confidence and class-wise AP. Mean scored detection confidence was {b.Mean_confidence:.3f} vs {f.Mean_confidence:.3f}. Confidence is not a measure of correctness by itself.','ReportSmall')
# Page 5: answers, limitations, demonstration and sources
page();header('5. Discussion and conclusion')
sub('Does fine-tuning improve small-object detection?')
para(f'Small-object AP {change("AP_small")} from {pct(b.AP_small)} to {pct(f.AP_small)} ({pp("AP_small")}); small-object recall at 0.25 confidence changed from {pct(b.Small_recall)} to {pct(f.Small_recall)}. This is direct evidence for the tested subset, not a claim about every aerial scene.')
sub('Precision, recall and false positives')
para(f'Precision favored the {higher("Precision")}; recall favored the {higher("Recall")}. False positives changed from {int(b.FP):,} to {int(f.FP):,}; false negatives from {int(b.FN):,} to {int(f.FN):,}. Detecting more objects can also introduce incorrect boxes; the fixed threshold and AP curves make that trade-off visible.')
sub('Crowded scenes and remaining limitations')
para(f'Crowded scenes were defined before scoring as images containing at least 25 shared-class objects. Recall on these objects changed from {pct(b.Crowded_recall)} to {pct(f.Crowded_recall)}. Tiny objects, occlusion, visual similarity, imbalance, and 640-pixel resizing limit recall. Results are restricted to a single random subset and seed. Unmapped categories are not evaluated; full-split training, higher resolution/tiling and multi-seed tests are future work.')
sub('Real-time video demonstration')
para(f'The best model processed a {demo_info["duration_seconds"]:.2f}-second prerecorded video stream frame by frame with actual boxes, labels and confidence scores, plus measured processing FPS. Source FPS: {demo_info["source_fps"]:.1f}; mean processing FPS: {demo_info["mean_processing_fps"]:.1f}. The MP4 is provided separately. This is a sequential prerecorded stream, not a live webcam recording.')
sub('Conclusion')
para(f'Test mAP@0.5 {change("mAP50")} by {pp("mAP50")}; small-object AP {change("AP_small")} by {pp("AP_small")}. The measured changes support a cautious, reproducible comparison of domain adaptation under the chosen resolution and compute budget.')
sub('Sources and reproducibility')
para('VisDrone Dataset: https://github.com/VisDrone/VisDrone-Dataset | Ultralytics dataset: https://docs.ultralytics.com/datasets/detect/visdrone/ | COCO evaluation: https://github.com/cocodataset/cocoapi','ReportSmall')
para('Video source: '+demo_info['source']+'; '+demo_info['license'],'ReportSmall')
para('Colab: '+colab_url+' | GitHub: '+repo_text,'ReportSmall')
PDF=OUT/'technical_report.pdf'
def foot(c,d):
    W,H=A4;c.setStrokeColor(TEAL);c.setLineWidth(.7);c.line(48,39,W-48,39);c.setFont('Helvetica',8);c.setFillColor(NAVY);c.drawString(48,25,'AI 375  |  VisDrone / YOLOv8n');c.drawRightString(W-48,25,f'{d.page}')
SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=40,bottomMargin=52,title='Small Object Detection Using YOLOv8').build(story,onFirstPage=foot,onLaterPages=foot)
pdf=fitz.open(PDF);assert 4<=len(pdf)<=6,f'Unexpected report page count: {len(pdf)}';print('Technical report pages:',len(pdf))
# Render all PDF pages for visual QA.
thumbs=[]
for p in pdf:
    pm=p.get_pixmap(matrix=fitz.Matrix(1.1,1.1),alpha=False);im=Image.frombytes('RGB',(pm.width,pm.height),pm.samples);im.thumbnail((365,520));thumbs.append(im)
atlas=Image.new('RGB',(365*len(thumbs),525),'#D8E0E4')
for i,im in enumerate(thumbs):atlas.paste(im,(i*365,0))
display(atlas);pdf.close()
# Package a reproducible notebook source + script. The live shared notebook retains executed outputs.
sections={}
for src in globals().get('In',[]):
    m=re.match(r'^# @title (\d+)\.',src)
    if m:sections[int(m.group(1))]=src
if not sections and '__file__' in globals():
    script_text=Path(__file__).read_text();pieces=re.split(r'(?m)(?=^# @title \d+\.)',script_text)
    for piece in pieces:
        m=re.match(r'^# @title (\d+)\.',piece)
        if m:sections[int(m.group(1))]=piece
assert len(sections)>=7, f'Expected 7 code sections, got {list(sections)}'
ordered=[sections[i] for i in sorted(sections)]
nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# AI 375 Assignment 2: YOLOv8n baseline vs fine-tuned on VisDrone\nSelect a GPU runtime and run cells in order.')]+[nbformat.v4.new_code_cell(src) for src in ordered],metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'accelerator':'GPU'})
nbformat.write(nb,OUT/'visdrone_experiment_source.ipynb');(OUT/'experiment.py').write_text('\n\n'.join(ordered))
requirements=['ultralytics','pycocotools','numpy','pandas','matplotlib','opencv-python','Pillow','PyYAML','tqdm','reportlab','PyMuPDF','nbformat']
req=[]
for name in requirements:
    try:req.append(name+'=='+md.version(name))
    except md.PackageNotFoundError: req.append(name)
(OUT/'requirements.txt').write_text('\n'.join(req)+'\n')
readme=f'''AI 375 COMPUTER VISION — ASSIGNMENT 2
Small Object Detection Using YOLOv8n | Baseline vs fine-tuned

REPRODUCE
1. Open the original executed Colab notebook: {colab_url}
2. Alternatively upload visdrone_experiment_source.ipynb to Colab. Choose T4 GPU and Run all.
3. The setup downloads the official train, val and labeled test-dev archives. Requires internet, FFmpeg and about 5 GB runtime disk.
4. The seeded subset sizes are {LIMITS}; full split sizes 6471/548/1610. A manifest gives selected names, SHA256 hashes and object counts. Six shared classes: {NAMES}. Pedestrian and people are merged; official ignore and unmatched categories are excluded from training and ignored at test scoring. Raw xywh boxes are clipped and converted to YOLO-normalized cxcywh.
5. Fine-tuning: {EPOCHS} epochs, batch {BATCH}, {IMGSZ}x{IMGSZ}, AdamW, LR={LR}, seed={SEED}, deterministic=True. Best.pt selected on val only. Prediction settings and paths are in experiment_config.json and args.yaml.
6. Run the evaluation, plots, video and report cells. For your own MP4, set DEMO_SOURCE to a local path or direct link. The default video is credited in demo_info.json. It is prerecorded, sequentially processed and paced to source FPS; not an actual webcam.
7. Before final submission, publish the notebook/source in your GitHub repository, copy its URL into GITHUB_URL in cell 7, rerun that cell, and download the ZIP. Current repository: {repo_text}

ENVIRONMENT
Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Ultralytics {ultralytics.__version__}, GPU {torch.cuda.get_device_name(0)}. Colab provides CUDA-enabled PyTorch. Exact library versions in requirements.txt.

RESULTS
{metrics.T.round(4).to_string()}

INTERPRETATION
P/R: micro-averaged at score >= 0.25, IoU >= 0.50. AP: COCO-style interpolated AP using score >= 0.001, IoU 0.50:0.95 and max 1000 detections/image. AP-small area < 32^2 original pixels. Crowded scenes >=25 shared GT boxes/image. FPS uses mean pre/inference/postprocessing times excluding file reading/display. This is not official VisDrone leaderboard evaluation.

FILES
performance_comparison.csv, per_class_AP.csv; predictions and ground_truth JSON; inference time CSVs; dataset_manifest.csv and summary; visdrone_shared6.yaml, experiment_config.json, args.yaml, best.pt and results.csv; performance/confidence/loss graphs; detections/ includes five identical test images shown as GT/baseline/fine-tuned; demo_detection.mp4, demo_info.json; technical_report.pdf; complete source notebook and experiment.py.

DATA AND VIDEO ATTRIBUTION
https://github.com/VisDrone/VisDrone-Dataset
https://docs.ultralytics.com/datasets/detect/visdrone/
{demo_info['source']} ({demo_info['license']})
''';(OUT/'README.txt').write_text(readme)
required=['best.pt','args.yaml','results.csv','performance_comparison.csv','performance_graph.png','training_validation_curves.png','confidence_and_class_AP.png','README.txt','technical_report.pdf','demo_detection.mp4','visdrone_experiment_source.ipynb','experiment.py','dataset_manifest.csv']
assert all((OUT/name).is_file() and (OUT/name).stat().st_size>0 for name in required)
assert len(list((OUT/'detections').glob('*_comparison.png')))==5
ZIP=Path(shutil.make_archive('/content/AI375_YOLOv8_VisDrone_Submission','zip',OUT));assert zipfile.ZipFile(ZIP).testzip() is None
print('Submission archive:',ZIP,'size:',round(ZIP.stat().st_size/1048576,1),'MB');print('All required generated files verified. GitHub publishing and adding the final link remain if GITHUB_URL is empty.')