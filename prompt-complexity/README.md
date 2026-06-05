# Prompt Complexity Explorer

프롬프트(관측 가능) → **딥러닝 MLP** 분석 → 생성형 AI의 **숨겨진 연산 특성** 추론

> API 데이터 수집 없이 바로 시작할 수 있습니다.

## 구조

```
prompt-complexity/
├── backend/          # FastAPI + scikit-learn MLP (128→64→32)
├── frontend/         # React (Vite)
├── data/             # 자동 생성 학습 데이터 (JSONL)
└── backend/models/   # 학습된 MLP (첫 실행 시 자동 생성)
```

## 빠른 시작

### 1. 백엔드

```powershell
cd backend
.\run.ps1
```

첫 실행 시 자동으로:
1. 샘플 데이터 400건 생성 (`generate_sample_data.py`)
2. MLP 딥러닝 학습 (`train.py`, 약 5초)
3. API 서버 시작

### 2. 프론트엔드

```powershell
cd frontend
npm install
npm run dev
```

브라우저: http://localhost:5173

## 파이프라인

```
프롬프트 텍스트
  → tiktoken (입력 토큰 측정)
  → Feature 추출 (엔트로피, 압축률, 태스크 유형 등 19차원)
  → MLP 딥러닝 (128→64→32→4)
  → 출력 토큰 · 비용 · 난이도 · 연산 복잡도 예측
```

## 데이터 — 수집 불필요

학습 데이터는 `scripts/generate_sample_data.py`가 **자동 생성**합니다.
프롬프트 feature와 휴리스틱 공식으로 합성 라벨을 만들어 MLP가 학습합니다.

나중에 원하면 ChatGPT API 실측 데이터를 `data/sample_records.jsonl`에 추가하고
`python scripts/train.py`를 재실행하면 정확도가 올라갑니다 (선택 사항).

## API

| Method | Path | 설명 |
|--------|------|------|
| GET | `/api/health` | 서버·MLP 상태 |
| POST | `/api/reload-model` | MLP 재로드 |
| GET | `/api/models` | 지원 API 모델·단가 |
| POST | `/api/analyze` | 프롬프트 분석 |

## 탐구 포인트

- **정보 엔트로피·압축률** → 출력 토큰과의 상관관계
- **MLP (다층 퍼셉트론)** → 비선형 패턴 학습 (딥러닝)
- **인간 난이도 vs AI 난이도** 차이
- **프롬프트 최적화** → 예상 토큰 절감

## 한계

- 합성 학습 데이터 기반이므로, 실측 데이터 추가 시 정확도 향상 가능
- Transformer 임베딩 대신 feature 기반 MLP 사용 (가볍고 빠름)
