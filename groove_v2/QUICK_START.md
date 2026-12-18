# Quick Start Guide - Groove V2

빠르게 시작하는 가이드입니다.

## 🚀 30초 요약

```bash
# 1. 가상환경 활성화
conda activate MusicDrum

# 2. 패키지 설치
pip install -r groove_v2/requirements_v2.txt

# 3. 데이터 다운로드
python groove_v2/1_1_download_groove.py

# 4. 전처리 (시간 소요)
python groove_v2/3_1_preprocessing.py

# 5. 학습 (시간 소요)
python groove_v2/5_1_train_model.py

# 6. 추론
python groove_v2/7_1_inference.py
```

---

## 📋 상세 단계

### 1단계: 환경 설정
```bash
# Conda 가상환경 (이미 있다면 생략)
conda create -n MusicDrum python=3.10 -y
conda activate MusicDrum

# 패키지 설치
cd groove_v2
pip install -r requirements_v2.txt
```

### 2단계: 데이터 다운로드
```bash
python 1_1_download_groove.py
```
- Full Version (Audio + MIDI) 선택 권장
- 약 13GB, 30분 ~ 1시간 소요

### 3단계: 데이터 탐색 (선택)
```bash
python 2_1_data_exploration.py
```
- 데이터 구조 확인
- 통계 분석

### 4단계: 전처리
```bash
python 3_1_preprocessing.py
```
- 2 ~ 4시간 소요
- 약 20GB 디스크 공간 필요

### 5단계: 모델 아키텍처 확인 (선택)
```bash
python 4_1_model_architecture.py
```
- CRNN 모델 선택 권장

### 6단계: 학습
```bash
python 5_1_train_model.py
```
- 입력 프롬프트:
  - Epochs: 50 (권장)
  - Batch size: 8 (GPU 메모리에 따라 조절)
  - Max length: 500
  
- 10 ~ 24시간 소요 (GPU 사용 시 단축)

### 7단계: 평가
```bash
python 6_1_evaluation.py
```
- 성능 지표 확인
- Confusion Matrix 생성

### 8단계: 추론
```bash
python 7_1_inference.py
```
- TestSound 폴더에 오디오 파일 추가
- 드럼 악보 자동 생성
- MIDI 파일 저장

---

## ⚡ 빠른 테스트 (소규모)

전체 데이터셋 대신 소규모로 테스트:

### 3_1_preprocessing.py 수정
```python
# Line ~250 (preprocess_dataset 함수)
pairs = pairs[:100]  # 100개만 처리
```

### 5_1_train_model.py 실행 시
```
Epochs: 5
Batch size: 4
Max length: 300
```

**소요 시간:** 약 2 ~ 3시간

---

## 🔥 GPU 설정

### NVIDIA GPU 확인
```bash
nvidia-smi
```

### TensorFlow GPU 확인
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### GPU 사용 설정
```python
# 자동으로 GPU 사용 (코드 불필요)
# TensorFlow가 자동으로 GPU 감지
```

---

## 📊 예상 결과

### 학습 후 성능 (예상)
- **Accuracy:** 85 ~ 95%
- **Precision:** 70 ~ 85%
- **Recall:** 70 ~ 85%
- **F1-score:** 70 ~ 85%

### 클래스별 성능
- Bass Drum, Snare: 높음 (90%+)
- Hi-Hat: 중간 (80%+)
- Tom, Cymbal: 중간 (70%+)

---

## ❓ FAQ

### Q: 메모리 부족 오류
**A:** `5_1_train_model.py`에서 `batch_size`를 4 또는 2로 줄이세요.

### Q: 학습 속도가 너무 느림
**A:** GPU를 사용하고 있는지 확인하세요. CPU만으로는 매우 오래 걸립니다.

### Q: Groove Dataset 다운로드 실패
**A:** 
1. 인터넷 연결 확인
2. 디스크 공간 확인 (최소 15GB)
3. 수동 다운로드: https://magenta.tensorflow.org/datasets/groove

### Q: MIDI 파일이 생성되지 않음
**A:** `pip install pretty-midi` 실행

---

## 📞 문제 해결

문제 발생 시:
1. 에러 메시지 전체 복사
2. 실행한 명령어 기록
3. Python 버전 확인: `python --version`
4. 패키지 버전 확인: `pip list`

---

## 🎯 다음 단계

모든 단계 완료 후:
1. 다양한 음원으로 테스트
2. 하이퍼파라미터 튜닝
3. 모델 아키텍처 개선
4. V1 모델과 성능 비교

---

**행운을 빕니다! 🎵🥁**

