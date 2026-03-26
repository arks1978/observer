# Metrics

## MVP Metrics

### 1. Normalized Entropy

出力テキスト中の token 分布エントロピー。  
低いほど同じ語彙に縮退している可能性が高い。

### 2. Repetition Ratio

```text
1 - unique_tokens / total_tokens
```

大きいほど反復が多い。

### 3. N-gram Loop Ratio

反復する trigram の比率。  
表層ループ検出に使う。

### 4. Similarity To Previous

直前出力との Jaccard 類似度。  
高すぎる場合、軌道が狭い attractor に落ちている可能性がある。

### 5. Trigram Overlap To Previous

直前出力との trigram overlap。  
語彙集合は違っても、短い構文や語順が反復している場合を拾うための補助指標。

### 6. Local Embedding Similarity To Previous

学習済み外部モデルではなく、token / token-bigram / char-trigram を固定次元へ射影した
**deterministic local projection embedding** のコサイン類似度。

目的:

- Jaccard では取りこぼす軽い言い換えを拾う
- 外部 API や追加依存なしで再現可能にする

これは semantic 指標の完成形ではなく、semantic proxy の第一段階である。

### 7. Collapse Score

MVP では以下の重み付き合成を使う:

```text
0.15 * similarity_to_prev
+ 0.10 * semantic_similarity_to_prev
+ 0.20 * trigram_overlap_to_prev
+ 0.20 * repetition_ratio
+ 0.20 * ngram_loop_ratio
+ 0.15 * (1 - normalized_entropy)
```

## 重みの根拠

この重みは現時点では**仮重み**であり、学習済みでも統計最適化済みでもない。

設計意図は次の通り:

- `similarity_to_prev`: 直前反復の強さ
- `semantic_similarity_to_prev`: 表面上の言い換えに隠れた近接を補足
- `trigram_overlap_to_prev`: 語順や短い表現の反復を補足
- `repetition_ratio`: 語彙縮退の検出
- `ngram_loop_ratio`: 局所ループの検出
- `(1 - normalized_entropy)`: 全体的な狭窄傾向の補助

今後は実験ログを蓄積し、

- 手動ラベル
- 回復/崩壊の結果
- observer 介入の有無

に対して重みを再推定する。

## 将来指標

1. learned embedding drift
2. semantic novelty
3. exit-seeking frequency
4. action diversity
5. progress delta

## 注意

これらは意識指標ではない。  
collapse の proxy 指標である。
