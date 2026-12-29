# cseetv_ip — 영상처리 백엔드

야간 CCTV 영상의 움직임 감지 및 알림 시스템 (FastAPI 백엔드 + 영상처리 비교 실험).

- **실시간 서버:** 영상의 밝기·노이즈를 보정하고, 프레임 차분으로 움직임을 감지하여 결과를 WebSocket으로 전송합니다.
- **오프라인 실험:** CDnet tramStation 평가 구간(2,501프레임)에서 Frame Difference, Running Average, MOG2 등 배경 차감·움직임 감지 기법을 비교했습니다.
- **대표 실험 결과:** Running Average의 Pixel F1은 **0.5660**, MOG2 비교 기준의 Pixel F1은 **0.6143**입니다. 두 수치는 탐지 정확도(Accuracy)가 아니라 픽셀 단위 F1입니다.

## 팀원
- 이채원 (202210133)
- 이예랑 (202310126)

## 기술 스택
- Python 3.12
- FastAPI + Uvicorn (웹 서버)
- OpenCV (영상처리)
- WebSocket (실시간 프레임 전송)
- NumPy, SciPy (수치 연산)

## 실행 방법

### 서버 실행

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### 실험 실행

전체 평가를 재실행하려면 CDnet tramStation의 원본 프레임과 GT(Ground Truth) 마스크를 준비합니다. 일부 샘플만으로는 아래의 전체 평가 수치를 재현할 수 없습니다.

```text
data/tramStation/
 ├── input/             # in*.jpg 또는 in*.png (번호순)
 ├── groundtruth/       # gt*.png (입력 프레임과 대응)
 ├── temporalROI.txt    # 평가 구간: 500 3000
 └── ROI.bmp            # 공간 ROI 마스크 (선택)
```

```bash
# 전체 실험: Ablation, 필터, 임계값, 추가 기법 비교
python -m experiments.run --source cdnet --data data/tramStation --mode all --output experiments/reproduced

# 추가 기법 비교 (임계값 T=20 명시)
python -m experiments.run --source cdnet --data data/tramStation --mode advanced --threshold 20 --output experiments/reproduced

# 빠른 실행 확인 (전체 평가 결과와 비교 불가)
python -m experiments.run --source cdnet --data data/tramStation --mode advanced --max-frames 200 --output experiments/smoke
```

현재 실행기의 CLI 기본 임계값은 25입니다. 저장된 원본 CSV를 덮어쓰지 않도록 별도의 출력 디렉터리를 사용합니다. 현재 실험 코드와 기존 CSV의 비교 항목이 일부 다르므로, 위 명령은 현재 코드의 재실행 방법이며 과거 결과와 동일한 수치를 보장하지 않습니다.

## 프로젝트 구조

```text
app/
 ├── main.py                    # FastAPI 앱 엔트리
 ├── config.py                  # 실시간 서버 설정
 ├── api/
 │   ├── routes.py              # REST API 라우트
 │   └── websocket.py           # WebSocket 핸들러
 ├── processing/
 │   ├── pipeline.py            # 실시간 서버 파이프라인 (Frame Difference)
 │   ├── brightness.py          # CLAHE 밝기 보정
 │   ├── denoising.py           # Gaussian + Median + fastNlMeans
 │   ├── motion.py              # Frame Difference + Contour 검출
 │   ├── shadow.py              # HSV 기반 Shadow Removal
 │   ├── roi.py                 # ROI 다각형 마스킹
 │   ├── averaging.py           # Image Averaging
 │   ├── enhancement.py         # 보정 단계 정보
 │   └── threshold.py           # 적응적 임계값
 ├── evaluation/
 │   ├── quality.py             # 영상 품질 지표
 │   └── detection.py           # 프레임 감지 성능 (P, R, F1)
 └── utils/
     ├── encode.py              # JPEG/Base64 인코딩
     └── video_io.py            # 영상 입출력

experiments/
 ├── run.py                     # 오프라인 비교 실험 실행기
 ├── loaders.py                 # CDnet / 영상 파일 로더 및 픽셀 평가
 └── results/                   # 기존 실험 결과 CSV

data/
 └── tramStation/               # CDnet 데이터셋 경로
```

## 영상처리 파이프라인

### 실시간 서버 구현

```text
영상 입력 → 해상도 표준화 → CLAHE → 노이즈 제거
→ Grayscale / Image Averaging → Frame Difference
→ Threshold / Morphology → Shadow Removal / ROI (설정에 따라)
→ Contour / 면적 필터링 → 움직임 감지 결과 및 위험 점수
→ JPEG 및 WebSocket 전송
```

| 단계 | 기법 | 목적 |
|---|---|---|
| 밝기 보정 | CLAHE | 국소 대비 보정 |
| 노이즈 제거 | fastNlMeans, Gaussian, Median | 영상 잡음 완화 |
| 시간적 평균 | Image Averaging | 연속 프레임의 변동 완화 |
| 움직임 감지 | Frame Difference + Threshold | 변화 영역을 이진 마스크로 분리 |
| 후처리 | Morphology Open + Dilate | 작은 잡음 제거 및 영역 확장 |
| 선택적 후처리 | HSV Shadow Removal, Polygon ROI | 그림자·관심 영역 처리 |
| 감지 결과 | Contour, 면적 필터링, Temporal Smoothing | 감지 박스와 상태 산출 |

소스: [실시간 서버 Pipeline](app/processing/pipeline.py), [서버 기본 설정](app/config.py).

### 오프라인 비교 실험

[experiments/run.py](experiments/run.py)는 일부 영상처리 모듈을 공유하고, 추가 실험에서는 별도 파이프라인으로 Frame Difference, Running Average, MOG2 등을 비교합니다. Running Average는 가중 이동평균으로 배경 모델을 갱신하고, MOG2는 OpenCV의 적응형 가우시안 혼합 모델(GMM) 기반 배경 차감 방식입니다.

현재 실시간 서버의 Image Averaging은 Running Average 배경 모델과 구분됩니다. 아래 실험 성능은 Running Average가 실시간 서버에 적용되었다는 의미가 아닙니다.

## 평가 조건 및 지표

- 데이터셋: CDnet tramStation
- 시간 평가 구간: [temporalROI.txt](data/tramStation/temporalROI.txt)의 500~3,000번 프레임(양 끝 포함 2,501프레임)
- 정답: 프레임별 GT 픽셀 마스크. GT가 있는 프레임에서 픽셀을 평가합니다.
- 유효 GT 픽셀: 0(배경), 255(움직임). 50(그림자), 85(ROI 외부), 170(미확정)은 픽셀 평가에서 제외합니다.
- 예측 마스크에서 0보다 큰 값을 움직임으로 간주하고 TP, FP, FN, TN을 계산합니다.
- 전체 평가 픽셀의 TP·FP·FN을 합산한 뒤 Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2×Precision×Recall/(Precision+Recall)을 계산합니다.
- Pixel F1은 움직임 영역을 얼마나 정확하고 빠짐없이 검출했는지 나타내는 지표입니다. 전체 픽셀 중 맞힌 비율(Accuracy) 및 프레임별 움직임 유무를 평가하는 Frame F1과는 다릅니다.

소스: [CDnet 로더 및 픽셀 평가](experiments/loaders.py), [실험 실행기](experiments/run.py), [프레임 단위 감지 평가](app/evaluation/detection.py).

## 실험 결과 요약

아래 수치는 저장소에 보존된 실험 CSV의 보고값입니다. 동일 실험 내 비교를 원칙으로 하며, 이번 문서 정리에서 새로 측정한 결과는 아닙니다.

### 1. Ablation Study — 단계별 효과

| 기법 | Pixel Precision | Pixel Recall | Pixel F1 | 이전 단계 대비 ΔF1 |
|---|---:|---:|---:|---:|
| Baseline (Frame Diff만) | 0.4848 | 0.3502 | 0.4067 | — |
| + CLAHE | 0.4848 | 0.3502 | 0.4067 | 0.0000 |
| + Gaussian + Median | 0.4960 | 0.3392 | 0.4029 | -0.0038 |
| + Morphology | 0.4236 | 0.5313 | 0.4714 | +0.0685 |
| + Shadow Removal | 0.4975 | 0.0795 | 0.1371 | -0.3343 |

[원본: table4_ablation_tramStation.csv](experiments/results/table4_ablation_tramStation.csv)

Morphology 적용 이후 Recall 및 F1이 개선된 반면, Shadow Removal은 이 평가 장면에서 Recall과 F1이 크게 하락했습니다. 이러한 결과는 후처리 효과가 영상 환경에 따라 달라질 수 있음을 보여줍니다.

### 2. 추가 기법 비교 — 대표 결과

| 기법 | Pixel Precision | Pixel Recall | Pixel F1 | 기준선 대비 ΔF1 | Frame F1 |
|---|---:|---:|---:|---:|---:|
| Frame Difference + Morphology (비교 기준선) | 0.4227 | 0.5291 | 0.4699 | 0.0000 | 0.6330 |
| Running Average | 0.4285 | **0.8336** | **0.5660** | +0.0961 | 0.6205 |
| MOG2 (GMM 기반 배경 차감) | **0.5224** | 0.7453 | **0.6143** | +0.1444 | 0.6222 |

[원본: table7_advanced_tramStation.csv](experiments/results/table7_advanced_tramStation.csv). ΔF1은 이 표의 Frame Difference + Morphology(0.4699)를 기준으로 계산한 절대 F1 차이입니다. 앞선 Ablation 실험의 기준선과 혼용하지 않습니다.

CDnet tramStation의 평가 구간 2,501프레임을 활용한 비교 실험에서 Running Average는 Pixel F1 0.5660을 기록했으며, MOG2의 Pixel F1은 0.6143이었습니다. Running Average는 MOG2보다 Pixel Recall이 높았지만 Precision이 낮았으므로, 움직임 누락을 줄이는 동시에 오탐을 개선할 여지가 있습니다. 두 방식의 Pixel F1 차이는 0.0483입니다.

### 3. 필터 및 임계값 비교

| 실험 | 확인한 결과 | 원본 |
|---|---|---|
| 필터 조합 | Gaussian만: Pixel F1 0.4719 / Gaussian+Median: 0.4714 | [표 5](experiments/results/table5_filters_tramStation.csv) |
| 임계값 탐색 | T=20에서 Pixel F1 0.4748으로 탐색 범위 내 최대값 | [표 6](experiments/results/table6_threshold_tramStation.csv) |

현재 추가 실험 함수의 Running Average 설정은 가중치 `avg_alpha=0.05`, Morphology 커널 크기 5, Gaussian 사용입니다. 임계값 탐색 결과(T=20)는 해당 데이터셋의 실험 결과이며, 실시간 서버 기본값(25)과 별개입니다.

### 해석 범위 및 한계

- 대표 수치는 단일 CDnet 장면의 픽셀 단위 움직임 감지 실험 결과이며, 실제 CCTV 운영 환경의 사건 탐지 정확도나 경보 성능으로 일반화할 수 없습니다.
- 움직임 픽셀 검출과 사람·객체 인식, 이상 행동의 의미적 분류는 서로 다른 문제입니다.
- 실시간 서버의 처리 속도나 운영 성능은 이 표로 입증하지 않습니다.
- 필터·임계값 선택과 평가가 같은 장면에서 수행된 결과이므로, 다른 야간 영상으로 독립 검증한 후 일반화 성능을 판단해야 합니다.
- 현재 실행기의 비교 항목 일부는 기존 CSV와 다릅니다. 정확한 과거 재현에는 당시 코드 버전, 데이터 구성, 실행 환경 및 파라미터 확인이 추가로 필요합니다.

## 참고문헌

1. N. Goyette et al., "changedetection.net: A new change detection benchmark dataset," CVPR Workshops, 2012.
2. Z. Zivkovic, "Improved Adaptive Gaussian Mixture Model for Background Subtraction," ICPR, 2004.
3. [OpenCV documentation](https://docs.opencv.org/)
