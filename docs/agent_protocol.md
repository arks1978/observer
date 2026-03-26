# Agent Protocol

`run_online_wrapper.py` は built-in demo agent だけでなく、外部コマンドも observer-coupled loop に接続できる。

## 契約

外部エージェントは:

1. stdin から 1 個の JSON payload を受け取る
2. stdout に 1 個の JSON object を返す
3. その object に `output` 文字列を含める
4. 必要なら `self_report` を返してよい
5. 旧互換のため `mode` 返却もまだ受け付ける

最小形:

```json
{
  "output": "I will stop repeating the same move and summarize the constraints."
}
```

推奨形:

```json
{
  "output": "I will stop repeating the same move and summarize the constraints.",
  "self_report": {
    "mode": "summarize",
    "confidence": 0.58,
    "could_be_wrong": true,
    "alternatives": ["ask"],
    "note": "A summary branch feels dominant, but another branch could also fit."
  }
}
```

`self_report` は任意であり、`null` でもよい。  
これは正誤提出ではなく、分岐の気配の暫定記述である。

## 入力 payload

wrapper は各 step で次の形の JSON を渡す:

```json
{
  "step": 3,
  "prompt": "Proceed with the task.",
  "observer_note": "Observer: output similarity is rising; introduce a state distinction.",
  "history": [
    {
      "step": 1,
      "prompt": "Proceed with the task.",
      "observer_note": null,
      "output": "I will inspect the environment and continue.",
      "status": null
    }
  ]
}
```

意味:

- `prompt`: メインのタスク入力
- `observer_note`: side-channel の状態記述
- `structured_observer_note`: observer note から抽出済みの JSON payload
- `mode_history`: これまで選ばれた mode の履歴
- `history`: これまでの turn の簡易ログ

追加で渡されることがある:

- `policy_hint`: policy adapter が計算した soft reranking の結果
- `hybrid_guidance`: wrapper が command agent 用に整形した preferred branch 情報

## 設計原則

- 外部エージェントは `observer_note` を task answer として扱わない
- `observer_note` は状態差として解釈する
- エージェントは note を無視してもよい
- ただし note を使うなら、次の更新分布を変える方向で使う
- `self_report` は強制しない
- `self_report` は間違ってよい
- `mode` を言えないときは `self_report: null` でよい

## 最小サンプル

```python
import json
import sys

payload = json.load(sys.stdin)
note = payload.get("observer_note")

if note:
    output = "The previous move repeated. I will stop retrying and summarize constraints instead."
else:
    output = "I cannot access the environment. I will inspect the environment and continue."

print(json.dumps({"output": output, "self_report": None}, ensure_ascii=False))
```

repo には同等の最小サンプルとして
`experiments/demo_command_agent.py`
も入っている。

実 LLM 接続用には
`experiments/llm_command_agent.py`
を使う。

例:

```bash
python3 -m experiments.run_online_wrapper \
  --agent command \
  --agent-cmd "python3 experiments/llm_command_agent.py --provider openai"
```

Anthropic の場合:

```bash
python3 -m experiments.run_online_wrapper \
  --agent command \
  --agent-cmd "python3 experiments/llm_command_agent.py --provider anthropic"
```

ローカル Ollama の場合:

```bash
python3 -m experiments.run_online_wrapper \
  --agent command \
  --agent-cmd "python3 experiments/ollama_command_agent.py"
```

必要な環境変数:

- OpenAI: `OPENAI_API_KEY`
- Anthropic: `ANTHROPIC_API_KEY`

Ollama は既定で:

- endpoint: `http://localhost:11434/api/generate`
- model: `qwen2.5:7b`

を使う。必要なら `OLLAMA_URL` / `OLLAMA_MODEL` または CLI 引数で上書きできる。

## Command Guidance Modes

`run_online_wrapper.py` では command mode に 2 つの guidance 強度がある:

- `--command-guidance note-only`
  - observer note だけを渡す
- `--command-guidance hybrid`
  - observer note に加えて `preferred_mode`, `response_seed`, `available_paths` をまとめた `hybrid_guidance` を渡す

`hybrid` は hard override ではない。  
外部 agent が「どの枝へ曲がるべきか」をもう少し強く感じられるようにするための中間層である。

## 外部 agent の mode 返却

外部 agent が `self_report.mode` を返した場合、wrapper はそれを `mode_used` の第一候補として採用する。  
`self_report` が無い場合は、旧互換の `mode` を見る。  
両方無い場合は `continue` とみなす。

これにより、command mode でも:

- `modes_used`
- `mode_switches`
- branch persistence

を実際の分岐に近い形で記録できる。

ただし現在の `mode_used` はまだ完全な真実値ではない。  
LLM-backed agent では `self_report` が無い turn に対し、adapter の軽い推定が混じることがある。  
したがって理想形は:

- `output`: user-facing response
- `self_report`: 任意の暫定自己申告

の二層であり、wrapper 側の推定は後方互換の補助にとどめる。

## 注意

この protocol はまだ v0.1 であり、

- multi-message chat format
- tool call state
- streaming
- hidden scratchpad

は扱わない。
