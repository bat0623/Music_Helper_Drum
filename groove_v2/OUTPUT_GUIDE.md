# Groove V2 - 각 단계별 출력 결과 가이드

## 📊 전체 워크플로우와 출력물

```
1단계 → 2단계 → 3단계 → 4단계 → 5단계 → 6단계 → 7단계
(다운로드) (탐색)  (전처리) (모델)  (학습)  (평가)  (추론)
```

---

## 1️⃣ 1_1_download_groove.py (데이터 다운로드)

### 🎯 목적
Groove MIDI Dataset을 다운로드하고 압축 해제

### 📤 출력 결과

#### 파일 출력
```
groove_v2/data/
├── groove_dataset.zip          # 다운로드된 압축 파일 (약 5GB)
└── groove/                     # 압축 해제된 데이터
    ├── drummer1/
    │   ├── session1/
    │   │   ├── 1_funk_120_beat_4-4.wav    # 오디오 파일
    │   │   └── 1_funk_120_beat_4-4.mid    # MIDI 파일
    │   └── session2/
    ├── drummer2/
    ├── ...
    └── info.csv                # 메타데이터
```

#### 콘솔 출력
```
✓ 다운로드 완료: groove_v2\data\groove_dataset.zip
  파일 크기: 4874.80 MB

✓ 압축 해제 완료: groove_v2\data
  - 성공: 2310개
  - 건너뜀: 5개

[파일 통계]
  - 오디오 파일: 1150개
  - MIDI 파일: 1150개
  - CSV 파일: 3개
```

### ✅ 확인 방법
```bash
ls groove_v2/data/groove/
```

---

## 2️⃣ 2_1_data_exploration.py (데이터 탐색)

### 🎯 목적
데이터셋 구조 분석 및 통계 확인

### 📤 출력 결과

#### 파일 출력
```
groove_v2/output/
├── data_exploration.png                    # 📊 통계 시각화 그래프
└── data_exploration_report.txt             # 📄 분석 리포트
```

#### PNG 파일 내용 (6개 그래프)
1. **스타일 분포** - Rock, Jazz, Funk 등 장르별 샘플 수
2. **BPM 분포** - 템포 분포 히스토그램
3. **음원 길이 분포** - 평균 30초
4. **드럼 노트 분포** - MIDI 노트 번호별 개수
5. **파일당 노트 수** - 평균 200-300개
6. **박자 분포** - 4/4, 3/4 등

#### TXT 파일 내용
```
[페어 매칭]
  - 매칭된 페어: 1,150개

[스타일 분포]
  funk: 250개 (21.7%)
  rock: 180개 (15.7%)
  ...

[드럼 노트 분포]
  36 (Kick): 15,234개 (25.3%)
  38 (Snare): 12,456개 (20.7%)
  42 (Hi-Hat): 18,789개 (31.2%)
  ...

[9가지 타겟 클래스 매핑]
  bass_drum: 15,234개 (25.3%)
  snare_drum: 12,456개 (20.7%)
  ...
```

#### 콘솔 출력
```
✓ 분석 완료: 100개 파일
총 노트 수: 60,234개
파일당 평균 노트 수: 602.3개
평균 길이: 30.5초
```

### ✅ 확인 방법
```bash
# 이미지 확인
start groove_v2/output/data_exploration.png

# 리포트 확인
cat groove_v2/output/data_exploration_report.txt
```

---

## 3️⃣ 3_1_preprocessing.py (전처리)

### 🎯 목적
오디오 → 스펙트로그램, MIDI → 레이블 변환

### 📤 출력 결과

#### 파일 출력 (가장 중요!)
```
groove_v2/processed/
├── config.json                 # ⚙️ 전처리 설정
├── train/                      # 학습 데이터 (70%)
│   ├── file001.npz            # 멜 스펙트로그램 + 레이블
│   ├── file002.npz
│   └── ... (약 800개)
├── val/                        # 검증 데이터 (15%)
│   ├── file001.npz
│   └── ... (약 170개)
└── test/                       # 테스트 데이터 (15%)
    ├── file001.npz
    └── ... (약 180개)
```

#### NPZ 파일 구조
```python
data = np.load('file001.npz')
data['melspec']  # (128, time) - 멜 스펙트로그램
data['labels']   # (time, 9) - 9개 드럼 클래스 레이블
```

#### config.json 내용
```json
{
  "sr": 22050,
  "n_mels": 128,
  "n_fft": 2048,
  "hop_length": 512,
  "frame_rate": 43.07,
  "target_classes": [
    "bass_drum", "snare_drum", "hihat_closed", 
    "hihat_open", "low_tom", "mid_tom", 
    "high_tom", "crash_cymbal", "ride_cymbal"
  ],
  "num_classes": 9,
  "train_size": 805,
  "val_size": 172,
  "test_size": 173
}
```

#### 콘솔 출력
```
✓ 전처리 완료: 1,150개
  - 실패: 0개

[데이터 분할]
  - Train: 805개 (70%)
  - Val: 172개 (15%)
  - Test: 173개 (15%)

✓ TRAIN 저장: 805개 파일
✓ VAL 저장: 172개 파일
✓ TEST 저장: 173개 파일
```

### ✅ 확인 방법
```bash
# 파일 개수 확인
ls groove_v2/processed/train/ | wc -l
ls groove_v2/processed/val/ | wc -l
ls groove_v2/processed/test/ | wc -l

# 설정 확인
cat groove_v2/processed/config.json
```

---

## 4️⃣ 4_1_model_architecture.py (모델 설계)

### 🎯 목적
드럼 Transcription 모델 아키텍처 설계 및 테스트

### 📤 출력 결과

#### 파일 출력
```
groove_v2/models/
└── architecture.json           # 모델 구조 JSON
```

#### 콘솔 출력 (모델 구조)
```
[CNN Layers]
  Conv2D-1: 32 filters
  Conv2D-2: 64 filters
  Conv2D-3: 128 filters

[Reshape]
  Reshape: (batch, time, 2048)

[BiLSTM Layers]
  BiLSTM-1: 128 units
  BiLSTM-2: 64 units

[Output Layer]
  Dense: 9 classes (sigmoid)

✓ 모델 생성 완료

Model: "DrumTranscription"
_________________________________________________________________
Layer (type)                Output Shape              Param #   
=================================================================
melspectrogram (InputLayer) [(None, 128, None, 1)]    0         
conv2d_1 (Conv2D)           (None, 128, None, 32)     320       
...
Total params: 1,234,567
Trainable params: 1,234,567
Non-trainable params: 0

[모델 입출력 테스트]
입력 형상: (4, 128, 100, 1)
출력 형상: (4, 12, 9)      # 12개 프레임, 9개 클래스
출력 범위: [0.0023, 0.9876]

✓ 모델 입출력 테스트 통과
```

### ✅ 확인 방법
```bash
cat groove_v2/models/architecture.json
```

---

## 5️⃣ 5_1_train_model.py (학습) ⭐ 가장 중요!

### 🎯 목적
모델 학습 및 최고 성능 모델 저장

### 📤 출력 결과

#### 파일 출력
```
groove_v2/models/
├── checkpoints/
│   └── best_model.h5           # 🏆 최고 성능 모델
├── final/
│   └── drum_transcription_model.h5  # 최종 모델
├── training_history.png        # 📊 학습 과정 그래프
└── training_log.csv            # 📄 에폭별 로그
```

#### PNG 파일 내용 (4개 그래프)
1. **Loss** - Train/Val Loss 변화
2. **Accuracy** - Train/Val Accuracy 변화
3. **Precision** - Train/Val Precision 변화
4. **Recall** - Train/Val Recall 변화

#### CSV 파일 내용
```csv
epoch,loss,accuracy,precision,recall,val_loss,val_accuracy,val_precision,val_recall
1,0.3456,0.7812,0.7234,0.6891,0.3123,0.8012,0.7456,0.7123
2,0.2987,0.8234,0.7891,0.7456,0.2789,0.8345,0.7890,0.7567
...
50,0.1234,0.9123,0.8876,0.8567,0.1456,0.8890,0.8567,0.8234
```

#### 콘솔 출력 (학습 진행)
```
Epoch 1/50
101/101 [==============================] - 45s 450ms/step
loss: 0.3456 - accuracy: 0.7812 - precision: 0.7234 - recall: 0.6891
val_loss: 0.3123 - val_accuracy: 0.8012 - val_precision: 0.7456 - val_recall: 0.7123

Epoch 2/50
101/101 [==============================] - 43s 430ms/step
...

Epoch 50/50
101/101 [==============================] - 42s 420ms/step
loss: 0.1234 - accuracy: 0.9123 - precision: 0.8876 - recall: 0.8567
val_loss: 0.1456 - val_accuracy: 0.8890 - val_precision: 0.8567 - val_recall: 0.8234

✓ 학습 완료!
✓ 최종 모델 저장: groove_v2/models/final/drum_transcription_model.h5
✓ 학습 과정 시각화 저장: groove_v2/models/training_history.png
```

### ✅ 확인 방법
```bash
# 모델 파일 확인
ls -lh groove_v2/models/checkpoints/best_model.h5
ls -lh groove_v2/models/final/drum_transcription_model.h5

# 학습 과정 확인
start groove_v2/models/training_history.png

# 로그 확인
cat groove_v2/models/training_log.csv
```

---

## 6️⃣ 6_1_evaluation.py (평가)

### 🎯 목적
Test 데이터로 모델 성능 평가

### 📤 출력 결과

#### 파일 출력
```
groove_v2/output/evaluation/
├── confusion_matrices.png          # 📊 9개 클래스별 Confusion Matrix
├── performance_summary.png         # 📊 Precision/Recall/F1 막대 그래프
└── evaluation_report.txt           # 📄 평가 리포트
```

#### confusion_matrices.png (3x3 그리드)
```
[Bass Drum]  [Snare]      [Hi-Hat Closed]
[Hi-Hat Open][Low Tom]    [Mid Tom]
[High Tom]   [Crash]      [Ride]

각 클래스별로 2x2 Confusion Matrix 표시
```

#### performance_summary.png (3개 막대 그래프)
```
[Precision per Class]  [Recall per Class]  [F1-score per Class]
bass_drum:    ████████ 0.89
snare_drum:   ███████  0.86
hihat_closed: █████    0.73
...
```

#### evaluation_report.txt 내용
```
[전체 성능]
  Accuracy:  0.8734
  Precision: 0.7856
  Recall:    0.7623
  F1-score:  0.7738

[클래스별 성능]
bass_drum        0.8912       0.8734       0.8822       12,345
snare_drum       0.8567       0.8456       0.8511       10,234
hihat_closed     0.7345       0.7123       0.7233       18,567
hihat_open       0.6891       0.6567       0.6726       5,678
low_tom          0.7234       0.7012       0.7122       3,456
mid_tom          0.7123       0.6890       0.7004       4,567
high_tom         0.7012       0.6789       0.6899       3,890
crash_cymbal     0.7456       0.7234       0.7344       6,789
ride_cymbal      0.7345       0.7123       0.7233       8,901
```

#### 콘솔 출력
```
✓ 예측 완료: 100개 샘플
총 프레임 수: 234,567

[전체 성능]
  Accuracy:  0.8734
  Precision: 0.7856
  Recall:    0.7623
  F1-score:  0.7738

[클래스별 성능]
bass_drum        0.8912       0.8734       0.8822       12345
snare_drum       0.8567       0.8456       0.8511       10234
...
```

### ✅ 확인 방법
```bash
# 시각화 확인
start groove_v2/output/evaluation/confusion_matrices.png
start groove_v2/output/evaluation/performance_summary.png

# 리포트 확인
cat groove_v2/output/evaluation/evaluation_report.txt
```

---

## 7️⃣ 7_1_inference.py (추론) 🎵 최종 결과!

### 🎯 목적
실제 음원 → 드럼 악보 자동 생성

### 📤 출력 결과

#### 파일 출력
```
groove_v2/output/inference/
├── your_audio_transcription.png    # 📊 드럼 악보 타임라인
└── your_audio_transcription.mid    # 🎵 MIDI 파일
```

#### PNG 파일 내용 (타임라인 그래프)
```
[드럼 악보: your_audio.wav]

ride_cymbal    ●     ●     ●     ●
crash_cymbal   ●
high_tom           ●
mid_tom
low_tom                    ●
hihat_open         ●           ●
hihat_closed   ● ● ● ● ● ● ● ● ●
snare_drum         ●       ●       ●
bass_drum      ●       ●       ●
─────────────────────────────────────
               0   1   2   3   4   5 (초)

● 크기 = 신뢰도
```

#### MIDI 파일
- 실제 DAW(Logic Pro, Cubase 등)에서 열 수 있음
- 9개 드럼 트랙 포함
- 각 노트의 정확한 타이밍 정보

#### 콘솔 출력
```
오디오 파일 로딩: TestSound/your_audio.wav
  길이: 5.23초
  샘플레이트: 22050 Hz

예측 중...
✓ 예측 완료
  출력 형상: (1, 226, 9)

✓ 총 43개의 드럼 이벤트 감지

[클래스별 분포]
  bass_drum       :    8개
  snare_drum      :    7개
  hihat_closed    :   18개
  hihat_open      :    3개
  crash_cymbal    :    2개
  ride_cymbal     :    5개

[타임라인]
시간(초)   드럼 종류             신뢰도    
------------------------------------------------
 0.000     bass_drum            85.3%     
 0.116     hihat_closed         92.1%     
 0.232     snare_drum           88.7%     
 0.348     hihat_closed         91.5%     
 0.464     bass_drum            87.2%     
...

✓ 시각화 저장: groove_v2/output/inference/your_audio_transcription.png
✓ MIDI 파일 저장: groove_v2/output/inference/your_audio_transcription.mid
```

### ✅ 확인 방법
```bash
# 타임라인 확인
start groove_v2/output/inference/your_audio_transcription.png

# MIDI 파일 확인 (DAW에서)
start groove_v2/output/inference/your_audio_transcription.mid

# 또는 VSCode 확장으로 MIDI 미리보기
```

---

## 📊 전체 출력 요약

### 디렉토리 구조 (최종)
```
groove_v2/
├── data/
│   └── groove/                    # 1단계: 원본 데이터
│
├── processed/
│   ├── config.json               # 3단계: 전처리 설정
│   ├── train/*.npz               # 3단계: 학습 데이터
│   ├── val/*.npz                 # 3단계: 검증 데이터
│   └── test/*.npz                # 3단계: 테스트 데이터
│
├── models/
│   ├── architecture.json         # 4단계: 모델 구조
│   ├── checkpoints/
│   │   └── best_model.h5        # 5단계: 최고 성능 모델 ⭐
│   ├── final/
│   │   └── drum_transcription_model.h5  # 5단계: 최종 모델
│   ├── training_history.png     # 5단계: 학습 과정
│   └── training_log.csv         # 5단계: 학습 로그
│
└── output/
    ├── data_exploration.png          # 2단계: 데이터 분석
    ├── data_exploration_report.txt   # 2단계: 리포트
    ├── evaluation/
    │   ├── confusion_matrices.png    # 6단계: 성능 평가
    │   ├── performance_summary.png   # 6단계: 성능 요약
    │   └── evaluation_report.txt     # 6단계: 평가 리포트
    └── inference/
        ├── [파일명]_transcription.png  # 7단계: 드럼 악보 ⭐
        └── [파일명]_transcription.mid  # 7단계: MIDI 파일 ⭐
```

---

## 🎯 핵심 결과물

### 학습 단계
1. **best_model.h5** - 최고 성능 모델 (추론에 사용)
2. **training_history.png** - 학습 과정 시각화

### 평가 단계
3. **evaluation_report.txt** - 성능 지표 (F1, Precision, Recall)

### 추론 단계 (최종 목표!)
4. **[파일명]_transcription.png** - 드럼 악보 타임라인 시각화
5. **[파일명]_transcription.mid** - MIDI 파일 (DAW에서 사용 가능)

---

**이제 각 단계가 무엇을 하는지 명확히 아시겠죠?** 🎵🥁

