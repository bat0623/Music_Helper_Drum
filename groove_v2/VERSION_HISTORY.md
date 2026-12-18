# Version History

## Groove V2 - Drum Transcription System

---

## 1_1_download_groove.py / 1_2_download_groove.py
**최신 버전:** 1.2  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- Groove MIDI Dataset 자동 다운로드
- 압축 해제
- 데이터 구조 확인
- 기본 통계 출력

### 변경 이력
- [1.2] **Windows 호환성 개선 🔧**
  - Windows에서 유효하지 않은 파일명 처리 추가
  - 압축 해제 중 오류 파일 건너뛰기 기능 추가
  - macOS 시스템 파일 (Icon\r) 자동 제외
  - 추출 성공/실패 통계 출력
  
- [1.1] 초기 버전 생성

---

## 2_1_data_exploration.py
**버전:** 2.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- 데이터셋 구조 상세 분석
- 오디오-MIDI 페어 매칭 확인
- 드럼 노트 분포 분석
- 시각화 및 통계

### 변경 이력
- [2.1] 초기 버전 생성

---

## 3_1_preprocessing.py
**버전:** 3.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- 오디오 → 멜 스펙트로그램 변환
- MIDI → 타겟 레이블 변환 (프레임 단위)
- Train/Val/Test 분할
- 전처리된 데이터 저장

### 변경 이력
- [3.1] 초기 버전 생성

---

## 4_1_model_architecture.py
**버전:** 4.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- End-to-End Drum Transcription 모델 설계
- CNN + BiLSTM 아키텍처
- Transformer 아키텍처 (실험용)
- Multi-label 출력 (9 drums)

### 변경 이력
- [4.1] 초기 버전 생성 (CRNN + Transformer)

---

## 5_1_train_model.py
**버전:** 5.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- 전처리된 데이터 로딩
- 데이터 제너레이터
- 모델 학습
- 체크포인트 저장
- 학습 과정 시각화

### 변경 이력
- [5.1] 초기 버전 생성

---

## 6_1_evaluation.py
**버전:** 6.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- Test 데이터 평가
- 클래스별 성능 분석
- Confusion Matrix
- F1-score, Precision, Recall 계산
- 시각화

### 변경 이력
- [6.1] 초기 버전 생성

---

## 7_1_inference.py
**버전:** 7.1  
**작성일:** 2025-11-11  
**작성자:** AI Assistant

### 기능
- 새로운 오디오 파일 → MIDI 변환
- 드럼 악보 타임라인 생성
- 시각화
- MIDI 파일 저장

### 변경 이력
- [7.1] 초기 버전 생성

---

## 향후 개선 계획

### Version 2.x (다음 버전)
- [ ] Onset detection 정확도 개선
- [ ] Transformer 모델 성능 최적화
- [ ] 데이터 증강 추가
- [ ] 실시간 처리 지원

### Version 3.x (장기)
- [ ] 다른 악기 지원 (Bass, Guitar 등)
- [ ] 멀티 트랙 처리
- [ ] Web 인터페이스
- [ ] 모바일 앱 지원

---

## 버전 명명 규칙

```
<단계>_<버전>_<기능>.py

버전 번호:
- 첫 번째 숫자: 주요 변경 (알고리즘 변경, 구조 변경)
- 두 번째 숫자: 부분 변경 (기능 추가, 버그 수정)

예:
1_1 → 1_2: 버그 수정, 작은 기능 추가
1_2 → 2_1: 알고리즘 변경, 대규모 리팩토링
```

---

## 기여 방법

새로운 기능을 추가하거나 버그를 수정한 경우:

1. 파일 복사: `cp 1_1_xxx.py 1_2_xxx.py`
2. 코드 수정
3. 파일 상단 버전 정보 업데이트
4. 이 파일에 변경 이력 추가
5. 테스트 후 커밋

---

**Last Updated:** 2025-11-11

