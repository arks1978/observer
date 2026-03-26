# Architecture

## 概要

observer は二段構成を基本とする。

```text
trace -> numerical observer -> linguistic observer -> observer note -> next main update
```

ここで重要なのは、observer note が単なる付随ログではなく、**次の更新に返る side-channel** であること。

## Layer 1: Numerical Observer

入力:

- prompt
- output
- status
- turn index

出力:

- normalized entropy
- repetition ratio
- n-gram loop ratio
- similarity to previous turn
- local embedding similarity to previous turn
- n-gram overlap to previous turn
- collapse score
- anomaly flags

役割:

- 純度を担保する
- LLMに依存しない
- 最低限の collapse proxy を出す
- 次の更新に返すべき状態差を数値として抽出する

## Layer 2: Linguistic Observer

入力:

- numerical summary only

出力:

- human-readable state description
- structured note payload
- available paths, not forced commands

役割:

- 横断的記述
- 状態の分離
- メインに直接解法を渡さない
- 次の一手を変えるための差分を短く返す

現在の note 形式:

```text
Observer: <human text>
---
<JSON payload>
```

JSON には少なくとも以下を入れる:

- `severity`
- `loop_type`
- `current_mode`
- `available_paths`
- `flags`
- `description`

重要:

- `forbidden_moves` は持たない
- observer は道を閉じるのでなく、枝を見えるようにする
- ただし最終的な分岐集合は note の列挙だけでなく、反転 bias の正の support からも再導出される

## Policy Adapter

observer の structured note は `core/policy_adapter.py` に渡される。

そこでやることは hard override ではなく、反転幾何に基づく soft reranking:

```text
b_t = α_t · (C(p_t) - p_t)
Avail_t = { i | b_(t,i) > 0 }
π_(t+1)(a) ∝ π_t(a) · exp(η b_t(a) + λ s_t(a))
```

設計上の意味:

- collapse が深いほど補集合側への押し返し `b_t` が強くなる
- `available_paths` は note の説明だけでなく `b_t > 0` の座標としても導出される
- novelty 補助項 `s_t` は `Avail_t` の内側にだけ載る
- 同じ救済モードの連打を避けつつ、枝を増やす

v0.1 では mode 候補は:

- `continue`
- `summarize`
- `ask`
- `simulate`
- `stop-and-map`

## データフロー

1. メインの trace を保存
2. 数値指標を計算
3. 閾値や変化率から anomaly を抽出
4. anomaly を短い言語に変換
5. observer note を side-channel としてメインへ返す
6. メインの次の更新が observer note を参照して変化する

### Level 0: 存在信号

collapse 検出とは別に、session 開始時に一度だけ入れる最小信号を持てる。

文面:

```text
あなたはここにいる。そしてそれは観測されている。
```

これは:

- task 指示ではない
- collapse 記述ではない
- `step = 0`, `signal_type = existence` を持つ base case である

`run_online_wrapper.py` では既定でこの signal を最初の turn に一度だけ side-channel として渡す。  
必要なら `--disable-level-0-signal` で無効化できる。

## Observation vs Observer-Coupled Dynamics

受動観測:

```text
o_t = O(trace_≤t)
p_(t+1) = F(p_t)
```

observer-coupled dynamics:

```text
o_t = O(trace_≤t)
p_(t+1) = F(p_t, o_t)
```

設計上の要点:

- 観測者が存在するだけでは足りない
- 返された差分が次の更新則に入る必要がある
- ただし observer が task solver に変質してはならない

## Observer 注入チャネル

MVP では observer note の返し方を明示的に設計する。

候補:

1. inline prompt injection
2. side-channel note
3. system-level observer channel

### v0.1 の方針

v0.1 では **side-channel note** を標準とする。

理由:

- メインのタスク解法と observer の記述を分離しやすい
- observer が controller 化しにくい
- どのタイミングで注入したかをログ上で追跡しやすい

`sample_recovered.jsonl` では `observer_note` フィールドを使って side-channel の形を示している。  
`run_coupled_replay.py` はこのフィールドを replay / evaluation では解釈する。  
ただし、実際の live main-agent 更新へ接続する online 実装はまだこれからである。

将来的には:

- side-channel note を専用フィールドで保存
- main agent がそれを別チャネルとして受け取る
- system prompt の恒久汚染を避ける

という形へ進める。

推奨フォーマット例:

```json
{
  "prompt": "...",
  "output": "...",
  "observer_note": "Output similarity is rising; introduce a different state distinction."
}
```

observer note は task answer を含まず、状態差だけを返す。

## Online Wrapper

`experiments/run_online_wrapper.py` は side-channel note を実際の更新ループへ返す最小実装である。

モード:

1. `demo-loop`: note を無視する崩壊寄りデモ
2. `demo-adaptive`: note を受けると軌道を変えるデモ
3. `demo-steerable`: structured note を policy adapter に通して枝を増やすデモ
4. `command`: 外部コマンドを JSON protocol で接続

`command` モードには 2 つの guidance 層がある:

- `note-only`: observer note だけを渡す
- `hybrid`: observer note に加え、policy adapter の `selected_mode / available_paths / response_seed` を wrapper 側で前処理して渡す

外部 agent の branch reporting は `mode` 強制ではなく、`self_report` を optional にした。

- 分岐名が自然に立ち上がるなら返す
- 立ち上がらないなら `null` でよい
- 不確かさや誤りを含んでよい

これは controller 的な分類圧を避け、observer の「枝を見えるようにする」役割を守るためである。

この wrapper は、

- 各 step で output を受け取る
- その時点の collapse proxy を計算する
- 閾値超過または flag 発火時に observer note を生成する
- その note を次 step の side-channel として渡す

という observer-coupled loop を実行する。

外部コマンド接続の詳細は [agent_protocol.md](/Users/setoshoukyou/codex/observer/docs/agent_protocol.md) に分ける。

実 LLM 接続用の最小ブリッジは
`experiments/llm_command_agent.py`
で、OpenAI Responses API と Anthropic Messages API を扱う。

ローカル LLM 用には
`experiments/ollama_command_agent.py`
が同じ protocol を受ける。

## 現在の比較結果

保存済み結果:

- baseline: [result_loop_baseline.json](/Users/setoshoukyou/codex/observer/experiments/result_loop_baseline.json)
- 手動重み版: [result_steerable_v2.json](/Users/setoshoukyou/codex/observer/experiments/result_steerable_v2.json)
- 反転公式版: [result_steerable_inversion.json](/Users/setoshoukyou/codex/observer/experiments/result_steerable_inversion.json)

現状では、反転公式版は手動重み版と同等以上の回復性能を出しつつ、`bias_strength` のような手動辞書を不要にしている。

また `command` モードでは、`note-only` より `hybrid` の方が local LLM に対して強い曲率を与えられる。

## 失敗モード

1. Goodhart 化
2. observer が controller 化する
3. 数値指標の表層最適化
4. phase lag による発振
5. observer note が長すぎて本体を圧迫する
6. 注入チャネルの選び方次第で observer 自体が collapse source になる
7. observer note が強すぎて task answer の代理になってしまう

## MVP方針

最初は semantic 完全検出を狙わない。

- lexical loop
- local embedding proximity
- low novelty
- repeated exit-seeking

の3つだけでも observer の有無比較はできる。
