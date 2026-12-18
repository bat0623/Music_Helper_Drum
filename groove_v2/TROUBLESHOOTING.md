# Troubleshooting Guide - Groove V2

## 🔧 문제 해결 가이드

---

## 1. 데이터 다운로드 및 압축 해제 문제

### ❌ 오류: `[Errno 22] Invalid argument: '...Icon\r'`

**원인:** Windows에서 유효하지 않은 파일명 (macOS 시스템 파일)

**해결 방법:**
```bash
# v1.2 사용 (자동 처리됨)
python 1_1_download_groove.py  # 이미 v1.2로 업데이트됨
```

**설명:**
- macOS에서 생성된 `Icon\r` 파일이 Windows에서 오류 발생
- v1.2에서 자동으로 해당 파일들을 건너뛰도록 개선
- 압축 해제 후 성공/실패 통계 출력

---

### ❌ 오류: `다운로드 실패: Connection timeout`

**원인:** 네트워크 연결 불안정 또는 느린 속도

**해결 방법:**
```bash
# 1. 네트워크 확인
ping google.com

# 2. 안정적인 인터넷 연결 사용
# 3. VPN 사용 시 비활성화
# 4. 다시 시도
python 1_1_download_groove.py
```

---

### ❌ 오류: `디스크 공간 부족`

**원인:** 13GB + 압축 해제 공간 필요

**해결 방법:**
```bash
# 디스크 여유 공간 확인 (최소 30GB 권장)
# 불필요한 파일 삭제 후 재시도
```

---

## 2. 전처리 문제

### ❌ 오류: `메모리 부족 (MemoryError)`

**원인:** RAM 부족

**해결 방법:**
```python
# 3_1_preprocessing.py 수정
# Line ~250 부근
pairs = pairs[:100]  # 전체 대신 100개만 처리
```

---

### ❌ 오류: `librosa 로드 실패`

**원인:** librosa 또는 의존성 문제

**해결 방법:**
```bash
# librosa 재설치
pip uninstall librosa -y
pip install librosa

# 또는 soundfile 설치
pip install soundfile
```

---

### ❌ 오류: `MIDI 파일 로드 실패`

**원인:** pretty_midi 문제

**해결 방법:**
```bash
pip install --upgrade pretty-midi
```

---

## 3. 모델 학습 문제

### ❌ 오류: `GPU out of memory`

**원인:** GPU 메모리 부족

**해결 방법:**
```python
# 5_1_train_model.py 실행 시
Epochs: 50
Batch size: 4  # 기본값 8 → 4로 줄이기
Max length: 300  # 기본값 500 → 300으로 줄이기
```

**또는 코드에서:**
```python
# TensorFlow GPU 메모리 증가 제한
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

---

### ❌ 오류: `학습 속도가 너무 느림`

**원인:** CPU만 사용 중

**해결 방법:**
```python
# GPU 사용 확인
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
# [] 출력 시 GPU 미사용

# CUDA 설치 확인
nvidia-smi

# TensorFlow GPU 버전 재설치
pip uninstall tensorflow
pip install tensorflow-gpu
```

---

### ❌ 오류: `모델 로드 실패`

**원인:** 학습 중단 또는 저장 실패

**해결 방법:**
```bash
# 체크포인트 확인
ls groove_v2/models/checkpoints/

# 체크포인트가 있으면 재학습 불필요
# 없으면 처음부터 재학습
python 5_1_train_model.py
```

---

## 4. 평가 및 추론 문제

### ❌ 오류: `모델을 찾을 수 없습니다`

**원인:** 학습이 완료되지 않음

**해결 방법:**
```bash
# 먼저 학습 완료 필요
python 5_1_train_model.py
```

---

### ❌ 오류: `TestSound 폴더가 없습니다`

**원인:** TestSound 폴더 미생성

**해결 방법:**
```bash
# 프로젝트 루트에 TestSound 폴더 생성
mkdir TestSound

# 테스트할 오디오 파일 복사
copy your_audio.wav TestSound/
```

---

### ❌ 오류: `MIDI 저장 실패`

**원인:** pretty_midi 미설치

**해결 방법:**
```bash
pip install pretty-midi
```

---

## 5. Windows 특정 문제

### ❌ 오류: `파일명이 너무 깁니다`

**원인:** Windows 경로 길이 제한 (260자)

**해결 방법:**
```bash
# 짧은 경로로 이동
cd C:\groove_v2

# 또는 레지스트리 수정 (관리자 권한)
# HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem
# LongPathsEnabled = 1
```

---

### ❌ 오류: `한글 경로 문제`

**원인:** 경로에 한글 포함

**해결 방법:**
```bash
# 영문 경로로 이동
cd C:\projects\groove_v2
```

---

## 6. 일반적인 Python 문제

### ❌ 오류: `ModuleNotFoundError: No module named 'xxx'`

**원인:** 패키지 미설치

**해결 방법:**
```bash
# 전체 패키지 재설치
pip install -r groove_v2/requirements_v2.txt

# 또는 개별 설치
pip install tensorflow librosa pretty-midi
```

---

### ❌ 오류: `가상환경이 활성화되지 않음`

**원인:** 가상환경 미활성화

**해결 방법:**
```bash
# Conda
conda activate MusicDrum

# 또는 venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

---

## 7. 데이터 관련 문제

### ❌ 오류: `매칭된 페어가 없습니다`

**원인:** 오디오-MIDI 파일 매칭 실패

**해결 방법:**
```bash
# 데이터 구조 확인
python 2_1_data_exploration.py

# 파일명이 일치하는지 확인
# audio: xxx.wav
# midi: xxx.mid
```

---

### ❌ 오류: `전처리된 데이터를 찾을 수 없습니다`

**원인:** 3_1_preprocessing.py 미실행

**해결 방법:**
```bash
# 전처리 먼저 실행
python 3_1_preprocessing.py
```

---

## 🆘 추가 도움이 필요한 경우

### 정보 수집
```bash
# Python 버전
python --version

# 패키지 버전
pip list

# TensorFlow 버전
python -c "import tensorflow as tf; print(tf.__version__)"

# GPU 확인
nvidia-smi
```

### 로그 확인
```bash
# 학습 로그
cat groove_v2/models/training_log.csv

# 오류 로그
# 터미널 출력 전체 복사
```

---

## 📞 문제가 해결되지 않는 경우

1. 에러 메시지 **전체** 복사
2. 실행한 **정확한 명령어** 기록
3. **시스템 정보** 수집
4. **스크린샷** 첨부

---

## ✅ 체크리스트

문제 발생 시 확인 사항:

- [ ] 가상환경이 활성화되어 있는가?
- [ ] 필요한 패키지가 모두 설치되어 있는가?
- [ ] 디스크 공간이 충분한가? (최소 30GB)
- [ ] RAM이 충분한가? (최소 16GB)
- [ ] GPU를 사용하는가? (학습 시)
- [ ] 데이터가 올바르게 다운로드되었는가?
- [ ] 전처리가 완료되었는가?
- [ ] 이전 단계가 성공적으로 완료되었는가?

---

**대부분의 문제는 위 가이드로 해결 가능합니다!** 🎯

