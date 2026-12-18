# Music Helper Drum - Groove MIDI Dataset Version (V2)

## 🎯 프로젝트 개요

Groove MIDI Dataset을 활용한 End-to-End 드럼 자동 채보(Automatic Drum Transcription) 시스템

**V1과의 차이점:**
- V1: One-shot 샘플 분류 기반
- **V2: 실제 드럼 연주 혼합 음원 → MIDI 직접 변환**

---

## 📁 프로젝트 구조

```
groove_v2/
├── 1_1_download_groove.py        # Groove MIDI Dataset 다운로드
├── 2_1_data_exploration.py       # 데이터 탐색 및 통계 분석
├── 3_1_preprocessing.py          # 데이터 전처리 파이프라인
├── 4_1_model_architecture.py     # Transcription 모델 설계
├── 5_1_train_model.py            # 모델 학습
├── 6_1_evaluation.py             # 모델 평가
├── 7_1_inference.py              # 실시간 예측/악보 생성

├── data/                          # 원본 데이터
│   └── groove/                    # Groove MIDI Dataset
│       ├── audio/                 # 오디오 파일
│       └── midi/                  # MIDI 파일
│
├── processed/                     # 전처리된 데이터
│   ├── train/
│   ├── val/
│   └── test/
│
├── models/                        # 학습된 모델 저장
│   ├── checkpoints/
│   └── final/
│
├── output/                        # 결과 출력
│   ├── predictions/
│   └── visualizations/
│
└── utils/                         # 유틸리티 함수들
    ├── audio_utils.py
    ├── midi_utils.py
    └── visualization_utils.py
```

---

## 🔄 워크플로우 단계

### 1단계: 데이터 다운로드
```bash
python 1_1_download_groove.py
```
- Groove MIDI Dataset 자동 다운로드
- 압축 해제 및 구조 확인

### 2단계: 데이터 탐색
```bash
python 2_1_data_exploration.py
```
- 데이터셋 통계 분석
- 오디오-MIDI 페어 확인
- 드럼 클래스 분포 분석

### 3단계: 전처리
```bash
python 3_1_preprocessing.py
```
- 오디오 → 스펙트로그램 변환
- MIDI → 타겟 레이블 변환
- Train/Val/Test 분할

### 4단계: 모델 설계
```bash
python 4_1_model_architecture.py
```
- Transcription 모델 아키텍처
- 모델 테스트

### 5단계: 학습
```bash
python 5_1_train_model.py
```
- 모델 학습
- 체크포인트 저장

### 6단계: 평가
```bash
python 6_1_evaluation.py
```
- 성능 평가
- Precision, Recall, F1-score

### 7단계: 예측
```bash
python 7_1_inference.py
```
- 새로운 음원 → MIDI 변환
- 악보 생성

---

## 🎵 Groove MIDI Dataset 특징

### 데이터 구성
- **13,000+ 드럼 연주 패턴**
- **오디오-MIDI 페어** 제공
- 다양한 장르 (Rock, Jazz, Funk, Latin 등)
- 프로 드러머의 실제 연주

### 9가지 드럼 클래스
1. Kick (Bass Drum)
2. Snare
3. Closed Hi-Hat
4. Open Hi-Hat
5. Low Tom
6. Mid Tom
7. High Tom
8. Crash Cymbal
9. Ride Cymbal

---

## 🧠 모델 아키텍처 (예정)

**End-to-End Transcription Model:**
- Input: Mel-Spectrogram (혼합 음원)
- Output: Multi-label time series (9 drums × time)

**가능한 아키텍처:**
1. CNN + BiLSTM + CTC Loss
2. Transformer-based
3. U-Net style (onset detection + instrument classification)

---

## 📊 평가 지표

- **Frame-level F1-score**: 프레임 단위 정확도
- **Note-level Precision/Recall**: 노트 단위 정확도
- **Onset Detection F1**: Onset 검출 정확도

---

## 🔧 버전 관리 규칙

### 파일 명명 규칙
```
<단계>_<버전>_<기능>.py

예시:
1_1_download_groove.py    # 1단계, 버전 1
1_2_download_groove.py    # 1단계, 버전 2 (개선)
2_1_data_exploration.py   # 2단계, 버전 1
```

### 버전 업데이트 시점
- 기능 추가
- 버그 수정
- 성능 개선
- 구조 변경

---

## 📦 필수 패키지

```bash
pip install tensorflow
pip install librosa
pip install pretty-midi
pip install mido
pip install pandas
pip install matplotlib
pip install seaborn
pip install scikit-learn
pip install tqdm
```

---

## 🚀 시작하기

### 1. 가상환경 설정
```bash
conda activate MusicDrum
```

### 2. 필수 패키지 설치
```bash
pip install -r requirements_v2.txt
```

### 3. Groove Dataset 다운로드
```bash
python 1_1_download_groove.py
```

---

## 📝 참고 자료

### Groove MIDI Dataset
- **공식 링크**: https://magenta.tensorflow.org/datasets/groove
- **논문**: "The Groove MIDI Dataset" (Google Magenta)
- **GitHub**: https://github.com/magenta/magenta

### Drum Transcription 논문
1. "Automatic Drum Transcription Using BiLSTM-CRF" (ISMIR 2018)
2. "Drum Transcription via Joint Beat and Drum Modeling" (ISMIR 2019)
3. "A Multi-Model Approach to Beat Tracking and Drum Transcription" (2020)

---

## ⚠️ 주의사항

### 데이터셋 크기
- Groove MIDI Dataset: 약 **13GB**
- 충분한 디스크 공간 필요

### 학습 시간
- GPU 권장 (NVIDIA CUDA 지원)
- CPU만 사용 시 학습 시간 매우 길어짐

### 메모리
- 최소 16GB RAM 권장
- 배치 사이즈 조절 필요

---

## 📈 진행 상황

- [x] 프로젝트 구조 설계
- [ ] 1단계: 데이터 다운로드
- [ ] 2단계: 데이터 탐색
- [ ] 3단계: 전처리
- [ ] 4단계: 모델 설계
- [ ] 5단계: 학습
- [ ] 6단계: 평가
- [ ] 7단계: 추론

---

**Made for Advanced Drum Transcription Research**

