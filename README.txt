AI 375 COMPUTER VISION — ASSIGNMENT 2
Small Object Detection Using YOLOv8n | Baseline vs fine-tuned

REPRODUCE
1. Open the original executed Colab notebook: https://colab.research.google.com/drive/1kEbHn6jxsdhhqSI_ZpBV-3yiqzppY04A
2. Alternatively upload visdrone_experiment_source.ipynb to Colab. Choose T4 GPU and Run all.
3. The setup downloads the official train, val and labeled test-dev archives. Requires internet, FFmpeg and about 5 GB runtime disk.
4. The seeded subset sizes are {'train': 600, 'val': 150, 'test': 200}; full split sizes 6471/548/1610. A manifest gives selected names, SHA256 hashes and object counts. Six shared classes: ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck']. Pedestrian and people are merged; official ignore and unmatched categories are excluded from training and ignored at test scoring. Raw xywh boxes are clipped and converted to YOLO-normalized cxcywh.
5. Fine-tuning: 15 epochs, batch 16, 640x640, AdamW, LR=0.001, seed=42, deterministic=True. Best.pt selected on val only. Prediction settings and paths are in experiment_config.json and args.yaml.
6. Run the evaluation, plots, video and report cells. For your own MP4, set DEMO_SOURCE to a local path or direct link. The default video is credited in demo_info.json. It is prerecorded, sequentially processed and paced to source FPS; not an actual webcam.
7. Before final submission, publish the notebook/source in your GitHub repository, copy its URL into GITHUB_URL in cell 7, rerun that cell, and download the ZIP. Current repository: Pending repository upload; add the final GitHub URL before submission.

ENVIRONMENT
Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Ultralytics 8.3.161, GPU Tesla T4. Colab provides CUDA-enabled PyTorch. Exact library versions in requirements.txt.

RESULTS
Model                Baseline  Fine-tuned
Precision              0.6913      0.6342
Recall                 0.0703      0.2449
mAP50                  0.0578      0.1863
mAP50_95               0.0296      0.0999
AP_small               0.0074      0.0276
Small_recall           0.0132      0.1138
Crowded_recall         0.0683      0.2201
TP                   598.0000   2084.0000
FP                   267.0000   1202.0000
FN                  7912.0000   6426.0000
Mean_confidence        0.4532      0.4986
TP_mean_confidence     0.4847      0.5713
Inference_ms           3.9631      3.5360
Pipeline_ms           10.1474     11.6922
FPS                   98.5470     85.5274
Test_images          200.0000    200.0000
Small_GT            6045.0000   6045.0000
Crowded_GT          7368.0000   7368.0000

INTERPRETATION
P/R: micro-averaged at score >= 0.25, IoU >= 0.50. AP: COCO-style interpolated AP using score >= 0.001, IoU 0.50:0.95 and max 1000 detections/image. AP-small area < 32^2 original pixels. Crowded scenes >=25 shared GT boxes/image. FPS uses mean pre/inference/postprocessing times excluding file reading/display. This is not official VisDrone leaderboard evaluation.

FILES
performance_comparison.csv, per_class_AP.csv; predictions and ground_truth JSON; inference time CSVs; dataset_manifest.csv and summary; visdrone_shared6.yaml, experiment_config.json, args.yaml, best.pt and results.csv; performance/confidence/loss graphs; detections/ includes five identical test images shown as GT/baseline/fine-tuned; demo_detection.mp4, demo_info.json; technical_report.pdf; complete source notebook and experiment.py.

DATA AND VIDEO ATTRIBUTION
https://github.com/VisDrone/VisDrone-Dataset
https://docs.ultralytics.com/datasets/detect/visdrone/
https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4 (Intel IoT DevKit sample-videos, CC BY 4.0)
