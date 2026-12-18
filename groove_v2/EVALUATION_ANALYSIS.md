# 평가 결과 분석 및 개선 방안

## 📊 현재 모델 성능 (v5.1)

### 전체 지표
```
✅ Accuracy:  98.19%  ← 겉보기는 좋지만 함정!
❌ Precision: 16.76%  ← 매우 낮음
❌ Recall:    0.06%   ← 거의 0% (치명적!)
❌ F1-score:  0.12%   ← 거의 0% (완전 실패!)
```

### 클래스별 성능
```
bass_drum:      Precision 75.86%, Recall 0.37%  → 거의 못 찾음
snare_drum:     Precision 75.00%, Recall 0.17%  → 거의 못 찾음
hihat_closed:   모두 0%  → 완전히 못 찾음
hihat_open:     모두 0%  → 완전히 못 찾음
low_tom:        모두 0%  → 완전히 못 찾음
mid_tom:        모두 0%  → 완전히 못 찾음
high_tom:       모두 0%  → 완전히 못 찾음
crash_cymbal:   모두 0%  → 완전히 못 찾음
ride_cymbal:    모두 0%  → 완전히 못 찾음
```

---

## 🔍 문제 진단

### ❌ "Accuracy Paradox" - 정확도의 함정

**왜 Accuracy 98%인데 모델이 실패했나요?**

```
전체 프레임 수: 156,842개

드럼 없음(Negative): 150,816개 (96.2%)
드럼 있음(Positive):    6,026개 (3.8%)
```

**모델이 학습한 것:**
```
"항상 '드럼 없음'이라고 하면 96.2% 맞는다!"
→ 모델이 게으르게 학습함 😴
```

### Confusion Matrix 분석

#### Bass Drum 예시
```
실제 Negative(없음): 150,809개
  → Negative 예측: 150,809개 ✅ (정답!)
  → Positive 예측:        0개

실제 Positive(있음):   6,026개
  → Negative 예측:   6,004개 ❌ (못 찾음!)
  → Positive 예측:      22개 ✅ (겨우 0.37%만 찾음!)
```

**결과:**
- Accuracy = (150,809 + 22) / 156,835 = **96.2%** ← 좋아 보임!
- 하지만 실제 드럼의 **99.6%를 못 찾음!** ← 치명적!

---

## 🚨 핵심 문제 3가지

### 1️⃣ 극심한 클래스 불균형 (Class Imbalance)

```
음원 구조:
- 드럼이 쳐지는 순간: 아주 짧음 (0.1초)
- 드럼이 없는 시간: 대부분 (나머지)

프레임당:
- Negative (드럼 없음): 95~96%
- Positive (드럼 있음):  4~5%

→ 모델은 "항상 없음"이라고 하면 95% 맞음!
```

### 2️⃣ 손실 함수 문제

**현재 사용: Binary Crossentropy**
```python
loss = BinaryCrossentropy()
# 모든 프레임을 동등하게 취급
# Negative 96% vs Positive 4%
# → Negative에 96% 집중, Positive는 무시
```

### 3️⃣ 임계값(Threshold) 문제

**현재 임계값: 0.5**
```python
if prediction > 0.5:
    return "드럼 있음"
else:
    return "드럼 없음"
```

하지만 모델 출력이 대부분 0.1~0.3이면?
→ 모두 "드럼 없음"으로 분류!

---

## ✅ 해결 방안

### 🔧 방법 1: Focal Loss 사용 (권장!) ⭐

**개념:**
- 쉬운 샘플(Negative)의 가중치를 줄임
- 어려운 샘플(Positive)에 집중
- Facebook AI Research에서 개발 (ICCV 2017)

**수식:**
```
FL(pt) = -α(1 - pt)^γ log(pt)

γ: focusing parameter (기본값 2.0)
α: class weight (기본값 0.25)
```

**효과:**
```
기존 BCE: Negative 96%, Positive 4% 집중
Focal Loss: Negative 50%, Positive 50% 집중 (균형!)
```

### 🔧 방법 2: Weighted BCE

**개념:**
- Positive 샘플에 더 큰 가중치
- 간단하지만 효과적

**구현:**
```python
pos_weight = 10.0  # Positive를 10배 중요하게
loss = weighted_binary_crossentropy(pos_weight=10.0)
```

### 🔧 방법 3: 임계값 조정

**현재: 0.5 → 너무 높음**
```python
threshold = 0.5  # 대부분 이하 → Negative
```

**개선: 0.2 ~ 0.3**
```python
threshold = 0.3  # 더 많은 Positive 감지
```

### 🔧 방법 4: 평가 지표 변경

**현재: Accuracy 기준 ❌**
```python
ModelCheckpoint(monitor='val_loss')  # 잘못된 지표!
```

**개선: Recall 기준 ✅**
```python
ModelCheckpoint(monitor='val_recall', mode='max')
# Recall: 실제 드럼을 얼마나 찾았는가?
```

---

## 🎯 개선 버전 (v5.2) 사용법

### 1. 새 모델 학습
```bash
python groove_v2/5_2_train_model_improved.py
```

**선택 사항:**
```
Epochs: 50
Batch size: 8
Max length: 500

손실 함수 선택:
1. Focal Loss (권장) ← 선택!
2. Weighted BCE
3. 기본 BCE
```

### 2. 예상 개선 효과

**Before (v5.1):**
```
Accuracy:  98.19%
Recall:    0.06%  ← 거의 못 찾음!
F1-score:  0.12%
```

**After (v5.2 예상):**
```
Accuracy:  85-90%  ← 낮아지지만 정상!
Recall:    60-80%  ← 크게 개선!
F1-score:  65-75%  ← 실제로 잘 작동!
```

### 3. 왜 Accuracy가 낮아지나요?

**이전:**
```
모델: "모든 프레임을 '드럼 없음'이라고 하자!"
Accuracy: 96% (대부분 Negative니까)
Recall: 0% (드럼은 못 찾음)
```

**개선 후:**
```
모델: "드럼이 있는 것 같으면 '있음'이라고 하자!"
Accuracy: 85% (일부 False Positive 발생)
Recall: 70% (드럼의 70%를 찾음!)
```

**더 중요한 것:**
- Accuracy 98%이지만 아무것도 못 찾는 모델 ❌
- Accuracy 85%이지만 70% 찾는 모델 ✅

---

## 📈 평가 지표 이해

### Precision vs Recall

```
Confusion Matrix:
                  예측 Negative    예측 Positive
실제 Negative        TN (True-)      FP (False+)
실제 Positive        FN (False-)     TP (True+)

Precision = TP / (TP + FP)
  "Positive라고 예측한 것 중 실제 맞은 비율"
  "찾은 것 중 얼마나 정확한가?"

Recall = TP / (TP + FN)
  "실제 Positive 중 찾아낸 비율"
  "있는 것 중 얼마나 찾았는가?"
  → 드럼 Transcription에서 가장 중요!

F1-score = 2 × (Precision × Recall) / (Precision + Recall)
  "Precision과 Recall의 조화 평균"
```

### 우리 경우:

**Before (v5.1):**
```
Recall 0.06% = 드럼 1000개 중 0.6개만 찾음 ❌
```

**After (v5.2 목표):**
```
Recall 70% = 드럼 1000개 중 700개 찾음 ✅
Precision 75% = 찾은 700개 중 525개만 실제 드럼
```

---

## 🔄 다음 단계

### 1단계: 개선 모델 학습
```bash
python groove_v2/5_2_train_model_improved.py
```

### 2단계: 개선 모델 평가
```bash
# 6_2_evaluation_improved.py 필요 (곧 제공)
python groove_v2/6_2_evaluation_improved.py
```

### 3단계: 결과 비교
```
v5.1 (기존):
  Recall: 0.06%  → 거의 못 찾음

v5.2 (개선):
  Recall: 60-80% → 실제로 찾음!
```

### 4단계: 임계값 최적화
```python
# 다양한 임계값 테스트
thresholds = [0.2, 0.3, 0.4, 0.5]
# Recall/Precision trade-off 확인
```

---

## 📚 참고 자료

### Focal Loss 논문
- **"Focal Loss for Dense Object Detection"**
- Lin et al., ICCV 2017
- Facebook AI Research
- https://arxiv.org/abs/1708.02002

### Class Imbalance 문제
- **"Learning from Imbalanced Data"**
- He & Garcia, IEEE TKDE 2009

---

## 💡 핵심 요약

### ❌ 현재 문제
1. 모델이 거의 모든 프레임을 "드럼 없음"으로 예측
2. Accuracy는 높지만 실제로는 거의 못 찾음
3. Recall 0.06% = 1000개 중 0.6개만 찾음

### ✅ 해결 방법
1. **Focal Loss** 사용 - 어려운 샘플에 집중
2. **Recall 기준** 평가 - 실제로 찾은 비율
3. **임계값 조정** - 더 민감하게

### 🎯 기대 효과
- Recall: 0.06% → **60-80%** (100배 이상 개선!)
- 실제로 사용 가능한 드럼 Transcription 시스템

---

**v5.2로 재학습하시면 훨씬 좋은 결과를 얻으실 수 있습니다!** 🚀

