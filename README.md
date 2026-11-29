# Amazon Top-K Recommendation (Data Science, Fall 2026, SSU)

Kaggle "Amazon Top-K Recommendation" 대회(Recall@20) 제출 코드입니다. 최종 Public 리더보드 점수는 0.08221입니다.

> 대회 데이터와 데이터에서 만든 파일(임베딩, 특징, 점수, 제출 파일)은 재배포 금지 규정에 따라 포함하지 않았습니다.
> Kaggle 대회 페이지에서 `train.csv`, `test.csv`, `item_meta.jsonl`, `train_reviews.jsonl`을 받아 `data/` 폴더에 넣어 주세요.

## 파이프라인

1. **1단계 후보 생성**: IUF Item CF, MF+BPR, LightGCN, Mult-VAE, TF-IDF 콘텐츠, 브랜드·카테고리 점수를 유저별 z-score로 가중합하고 Seed 보완(Ordering Artifact)을 더해 유저마다 후보 150개를 뽑습니다.
2. **2단계 재정렬**: LightGBM(binary)이 후보마다 특징 68~69개(기본 53 + EASE 6 + 구매 순서 인접 3~4 + item2vec 6)로 정답 확률을 계산합니다. 학습에는 유저별 무작위 20%를 정답으로 숨긴 모의고사 3세트를 사용합니다.
3. **보정과 앙상블**: 모의고사(80% 데이터)와 실전(100% 데이터)의 특징 분포 차이를 평균·표준편차 맞춤으로 보정(z, zco, zall)하고, 1단계 학습 시드가 다른 독립 실행 5회에서 만든 재정렬 모델 12개의 점수를 logit 평균합니다.

## 파일

| 파일 | 역할 |
|---|---|
| `tfidf.py` | 상품명·카테고리·브랜드 TF-IDF (`T.npz`) |
| `clip_embed.py` | CLIP(openai/clip-vit-base-patch32)으로 상품 이미지·이름 임베딩 (`emb/`) |
| `prep.py` | 리뷰 파일 저장 순서 추출, 입력 파일 확인 |
| `lib.py` | 데이터 로드, 모의고사 분할, Item CF·MF·Seed 보완 등 공통 함수 |
| `gpu_all.py` | LightGCN, Mult-VAE 학습 |
| `rr3.py` | 1단계 가중합 → 후보 150개 + 기본 특징 32개 |
| `rr4_add.py`, `rr5_add.py`, `rr6_add.py` | 최대 유사도, 브랜드·카테고리, 같은 날 공동구매, 이웃 수 특징 |
| `combine.py` | 기본 특징 53개를 하나로 합치고 정답 라벨 생성 |
| `ease_feat.py`, `ease_feat2.py` | EASE 특징 6개 (λ = 500, 이웃 유저 EASE, 최대 가중치, λ = 3000) |
| `run_all.py` | `rr3.py` ~ `ease_feat2.py`를 분할마다 차례로 실행 |
| `seq_feat.py`, `seq_featn.py` | 구매 순서 인접 특징 (합계형 3개 / 정규화형 4개) |
| `i2v_feat.py`, `i2v8_feat.py` | item2vec 특징 (window 3 / 8) |
| `final_train.py` | 재정렬 LightGBM 학습과 전체 데이터 예측 |
| `pred_v.py` | 저장된 모델로 분포 보정 예측 (z, zco, zall) |
| `ens.py` | 여러 모델 점수의 logit 평균 → 제출 파일 |
| `cv2.py` | 모의고사 2세트 학습 → 다른 세트 평가 (특징 실험용) |

## 실행 순서

```
pip install -r requirements.txt
python tfidf.py
python clip_embed.py
python prep.py
```

독립 실행 1회 (Windows cmd 기준, 분할 `val,val7,val123` 예시)

```
set SEED_OFF=0
set GPUOUT=gpuout
set CACHE=cache
python gpu_all.py val,val7,val123,full
python run_all.py val,val7,val123,full
python seq_feat.py val,val7,val123,full
python seq_featn.py val,val7,val123,full
python i2v_feat.py val,val7,val123,full
python i2v8_feat.py val,val7,val123,full

set EX=ease,ease2,seq,i2v,i2v8
set SCALE=59:0.9,60:0.7
python final_train.py val,val7,val123 600 0,1 sub_c0i.csv
python pred_v.py sub_c0i val,val7,val123 ease,ease2,seq,i2v,i2v8 59:0.9,60:0.7 z,zco,zall

set EX=ease,ease2,seqn,i2v,i2v8
set SCALE=60:0.85
python final_train.py val,val7,val123 600 2,3 sub_c0n.csv
python pred_v.py sub_c0n val,val7,val123 ease,ease2,seqn,i2v,i2v8 60:0.85 z,zco,zall
```

최종 제출은 아래 독립 실행에서 만든 재정렬 모델 12개 × 보정 3종(z, zco, zall)의 점수 36개를 평균했습니다.

| 독립 실행 | SEED_OFF | 모의고사 분할 | 재정렬 모델 |
|---|---|---|---|
| 1 | 0 | 6개 분할 전체 | 순서 합계형 2개, 정규화형 2개 (서로 다른 분할·시드) |
| 2 | 0 | val, val7, val123 | 합계형 1개, 정규화형 1개 |
| 3 | 100 | val11, val2024, val77 | 합계형 1개, 정규화형 1개 |
| 4 | 400 | val, val7, val123 | 합계형 1개, 정규화형 1개 |
| 5 | 500 | val11, val2024, val77 | 합계형 1개, 정규화형 1개 |

```
python ens.py final.csv cache/ui_full.npy:sub_c0i_z_scores.npy cache/ui_full.npy:sub_c0i_zco_scores.npy ...
```

## 핵심 설정

| 구성 요소 | 설정 |
|---|---|
| IUF Item CF | sim = Σ_u x_ui x_uj / √\|I_u\|, d_i^0.2 · d_j^0.2로 정규화 |
| MF + BPR | 64차원, λ = 0.03, 40 epoch, 시드 3개 평균 |
| LightGCN | 128차원, 4층, λ = 3e-3, 45 epoch |
| Mult-VAE | 600-200-600, KL β ≤ 0.2, 200 epoch |
| Seed 보완 | 파일상 앞뒤 10명 중 ≥ 3명, 기대 대비 ≥ 3배 |
| LightGBM | binary, 31 leaves, lr 0.05, min_data_in_leaf 500, feature/bagging fraction 0.8, λ_L2 10, 600 rounds |
| 구매 순서 인접 | 거리 1~3, 가중치 1/d, 양방향, deg^-0.5 정규화 |
| item2vec | skip-gram, 64차원, window 3과 8, negative 10, 25 epoch |

## 규정 관련

- 대회 제공 데이터 외의 외부 데이터셋은 사용하지 않았습니다.
- CLIP은 제공된 메타데이터(상품명, 이미지 URL)에서 특징을 추출하는 데만 사용했습니다.
- Ordering Artifact(리뷰 파일 저장 순서)는 공지에 따라 이번 대회에 한해 허용된 방법으로 사용했습니다(Seed 보완, 이웃 수 특징, 이웃 유저 EASE).
- 코드 작성에 생성형 AI(Claude)를 사용했습니다. 자세한 내용은 보고서에 적었습니다.
