# Prompt Complexity Explorer



프롬프트(관측 가능) → **SBERT 의도 분석** → **MLP 예측** → 생성형 AI의 **토큰·비용·난이도** 추론



> API 데이터 수집 없이 바로 시작할 수 있습니다.



## 구조



```

prompt-complexity/

├── backend/          # FastAPI + SBERT + scikit-learn MLP (128→64→32)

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

1. SBERT 모델 다운로드 (`paraphrase-multilingual-MiniLM-L12-v2`)

2. 샘플 데이터 400건 생성 (`generate_sample_data.py`)

3. MLP 학습 (`train.py`)

4. API 서버 시작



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

  → SBERT (문장 임베딩 → 태스크 의도 점수, 의미 중복)

  → Feature 추출 (22차원: 구조 + SBERT 의도)

  → MLP (128→64→32→4)

  → 출력 토큰 · 비용 · AI 난이도 예측

```



## SBERT 역할



- 키워드 없이도 프롬프트 **의도**(설명/비교/코드/분석/요약/생성)를 코사인 유사도로 판별

- 문장 간 **의미 중복** 감지 (단어 반복보다 정확)

- **다중 태스크** 겹침 감지 (의도 엔트로피)



## 데이터 — 수집 불필요



학습 데이터는 `scripts/generate_sample_data.py`가 **자동 생성**합니다.

SBERT feature와 휴리스틱 공식으로 합성 라벨을 만들어 MLP가 학습합니다.



나중에 원하면 ChatGPT API 실측 데이터를 `data/sample_records.jsonl`에 추가하고

`python scripts/train.py`를 재실행하면 정확도가 올라갑니다 (선택 사항).



## API



| Method | Path | 설명 |

|--------|------|------|

| GET | `/api/health` | 서버·MLP·SBERT 상태 |

| POST | `/api/reload-model` | MLP 재로드 |

| GET | `/api/models` | 지원 API 모델·단가 |

| POST | `/api/analyze` | 프롬프트 분석 |



## 탐구 포인트



- **SBERT 문장 임베딩** → 키워드 없는 의도 이해

- **정보 엔트로피·압축률** → 출력 토큰과의 상관관계

- **MLP (다층 퍼셉트론)** → 비선형 패턴 학습

- **인간 난이도 vs AI 난이도** 차이

- **프롬프트 최적화** → 예상 토큰 절감



## 환경 변수



| 변수 | 기본값 | 설명 |

|------|--------|------|

| `PCX_USE_SBERT` | `true` | SBERT 사용 여부 |

| `PCX_SBERT_MODEL_NAME` | `paraphrase-multilingual-MiniLM-L12-v2` | 임베딩 모델 |



## 한계



- 합성 학습 데이터 기반이므로, 실측 데이터 추가 시 정확도 향상 가능

- SBERT 첫 로드 시 모델 다운로드에 시간이 걸릴 수 있음

