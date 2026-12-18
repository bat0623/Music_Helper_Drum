# Groove V2 워크플로우 가이드

## 🚀 전체 실행 순서

### 1단계: 데이터 다운로드
```bash
python 1_1_download_groove.py
```

**작업 내용:**
- Groove MIDI Dataset 다운로드
- 압축 해제
- 데이터 구조 확인

**예상 시간:** 30분 ~ 1시간 (네트워크 속도에 따라)

**주의사항:**
- 약 13GB의 디스크 공간 필요
- 안정적인 인터넷 연결 필요

---

### 2단계: 데이터 탐색
```bash
python 2_1_data_exploration.py
```

**작업 내용:**
- 오디오-MIDI 페어 확인
- 메타데이터 분석
- MIDI 내용 분석
- 드럼 노트 분포 확인
- 통계 시각화

**예상 시간:** 10 ~ 20분

**출력:**
- `output/data_exploration.png` - 통계 시각화
- `output/data_exploration_report.txt` - 분석 리포트

---

### 3단계: 데이터 전처리
```bash
python 3_1_preprocessing.py
```

**작업 내용:**
- 오디오 → 멜 스펙트로그램 변환
- MIDI → 프레임 단위 레이블 변환
- Train/Val/Test 분할
- 전처리된 데이터 저장

**예상 시간:** 2 ~ 4시간 (데이터 크기에 따라)

**출력:**
- `processed/train/*.npz` - 학습 데이터
- `processed/val/*.npz` - 검증 데이터
- `processed/test/*.npz` - 테스트 데이터
- `processed/config.json` - 전처리 설정

**주의사항:**
- 충분한 디스크 공간 필요 (약 20GB)
- CPU/GPU 리소스 많이 사용

---

### 4단계: 모델 아키텍처 설계
```bash
python 4_1_model_architecture.py
```

**작업 내용:**
- CRNN 또는 Transformer 모델 설계
- 모델 컴파일
- 모델 구조 확인
- 입출력 테스트

**예상 시간:** 1 ~ 2분

**출력:**
- `models/architecture.json` - 모델 아키텍처

---

### 5단계: 모델 학습
```bash
python 5_1_train_model.py
```

**작업 내용:**
- 데이터 제너레이터 생성
- 모델 학습
- 체크포인트 저장
- 학습 과정 시각화

**예상 시간:** 10 ~ 24시간 (GPU 사용 시 단축)

**출력:**
- `models/checkpoints/best_model.h5` - 최고 성능 모델
- `models/final/drum_transcription_model.h5` - 최종 모델
- `models/training_history.png` - 학습 과정 시각화
- `models/training_log.csv` - 학습 로그

**주의사항:**
- GPU 강력 권장 (CUDA 지원)
- 학습 중 중단되지 않도록 주의

---

### 6단계: 모델 평가
```bash
python 6_1_evaluation.py
```

**작업 내용:**
- Test 데이터셋 평가
- 성능 지표 계산 (Precision, Recall, F1)
- Confusion Matrix 생성
- 클래스별 성능 분석

**예상 시간:** 10 ~ 30분

**출력:**
- `output/evaluation/confusion_matrices.png`
- `output/evaluation/performance_summary.png`
- `output/evaluation/evaluation_report.txt`

---

### 7단계: 추론 (악보 생성)
```bash
python 7_1_inference.py
```

**작업 내용:**
- 새로운 오디오 파일 분석
- 드럼 이벤트 감지
- 타임라인 시각화
- MIDI 파일 생성

**예상 시간:** 1 ~ 5분 (파일 길이에 따라)

**출력:**
- `output/inference/[파일명]_transcription.png` - 시각화
- `output/inference/[파일명]_transcription.mid` - MIDI 파일

---

## 📊 전체 프로세스 요약

```
1. 다운로드 (1_1) → 2. 탐색 (2_1) → 3. 전처리 (3_1)
                            ↓
7. 추론 (7_1) ← 6. 평가 (6_1) ← 5. 학습 (5_1) ← 4. 모델 (4_1)
```

**총 소요 시간:** 약 15 ~ 30시간 (대부분 학습 시간)

---

## ⚠️ 주의사항

### 1. 시스템 요구사항
- **RAM:** 최소 16GB 권장
- **디스크:** 최소 50GB 여유 공간
- **GPU:** NVIDIA CUDA 지원 GPU 강력 권장

### 2. Python 패키지
```bash
pip install -r requirements_v2.txt
```

### 3. 가상환경
```bash
conda activate MusicDrum
```

### 4. 중간 저장
- 각 단계마다 결과가 저장되므로 중단 후 재시작 가능
- 학습 중 체크포인트 자동 저장

---

## 🔧 트러블슈팅

### 메모리 부족
```python
# 5_1_train_model.py에서 배치 크기 줄이기
batch_size = 4  # 기본값: 8
max_length = 300  # 기본값: 500
```

### GPU 메모리 부족
```python
# TensorFlow GPU 메모리 증가 제한
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(gpus[0], True)
```

### 학습 속도 느림
- GPU 사용 확인
- 배치 크기 증가
- 데이터 크기 줄이기 (샘플링)

---

## 📝 버전 관리

### 파일 명명 규칙
```
<단계>_<버전>_<기능>.py

예:
1_1_download_groove.py  # 1단계, 버전 1
1_2_download_groove.py  # 1단계, 버전 2 (개선)
```

### 새 버전 만들기
```bash
# 기존 파일 복사
cp 1_1_download_groove.py 1_2_download_groove.py

# 수정 후 버전 번호 업데이트
# Version: 1.2
```

---

## 🎯 빠른 테스트 (소규모)

데이터셋 전체를 처리하기 전에 소규모로 테스트:

```python
# 3_1_preprocessing.py에서
pairs = pairs[:100]  # 100개만 처리

# 5_1_train_model.py에서
epochs = 5  # 5 에폭만
batch_size = 4
```

---

## 📚 참고 자료

- [Groove MIDI Dataset 공식 문서](https://magenta.tensorflow.org/datasets/groove)
- [Drum Transcription 논문](https://arxiv.org/abs/1903.03227)
- [TensorFlow Keras 문서](https://www.tensorflow.org/api_docs/python/tf/keras)

---

**모든 단계 완료 시 → 실제 드럼 연주 음원에서 자동으로 악보를 생성할 수 있습니다!**

