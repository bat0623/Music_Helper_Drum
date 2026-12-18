# Music Helper Drum

드럼 음원을 분석하는 두 버전의 실험 코드입니다.

- [version1](version1/README.md): 단일 드럼 샘플 분류와 연속 음원 분석
- [groove_v2](groove_v2/README_GROOVE_V2.md): Groove MIDI Dataset 기반 드럼 자동 채보

## 실행 준비

버전별 디렉터리에서 해당 문서의 환경 설정과 데이터 준비 절차를 따르세요.

```powershell
# V1
cd version1
pip install -r requirements.txt

# V2 (저장소 루트 기준)
cd groove_v2
pip install -r requirements_v2.txt
```

[구버전 빠른 시작](version1/QUICK_START.md) · [V2 빠른 시작](groove_v2/QUICK_START.md)

학습 데이터, 모델 가중치, 전처리 캐시, 출력 이미지·리포트, 개인 테스트 음원과 중복 ZIP은 Git에서 제외합니다.
필요한 데이터와 모델은 각 버전 안내에 따라 별도로 준비하거나 학습하세요.
기존 루트의 `models/`, `scripts/`, `docs/` 소스·문서는 `version1/`로 이동했습니다.
