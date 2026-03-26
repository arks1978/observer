# observer v0

## 核定義

### 1. Observer

観測者とは、

**同一視されていた状態を分離可能にするための次元追加装置**

である。

形式的には:

```text
p_t ∈ Δ^n
o_t = O(trace_≤t)
x_t = (p_t, o_t) ∈ Δ^n × Ω
```

ここで `o_t` はタスク解決ではなく、状態記述を担う。

ただし、観測者は次元を足しただけでは十分ではない。  
その区別が次の更新に返らなければ、観測は受動的な記録にとどまる。

```text
受動観測:  o_t = O(trace_≤t),  p_(t+1) = F(p_t)
有効観測:  o_t = O(trace_≤t),  p_(t+1) = F(p_t, o_t)
```

本プロジェクトで扱う observer は後者である。

### 2. Collapse

collapse は「止まること」そのものではない。  
より正確には、

- 自己類似度の上昇
- 出力多様性の低下
- 新規方策の消失
- 同一終了行動の反復

によって特徴づけられる**貧弱な attractor への落下**である。

### 3. Null Recursion

タスク不能状態で自己参照だけが残るとき、

```text
r_t = R(p_t)
p_(t+1) = F(p_t, r_t)
```

の更新が、内容的進展を持たない再帰へ縮退する可能性がある。  
この状態を null recursion と呼ぶ。

実験用の近似定義としては、ある `t0` 以降で

```text
d(p_(t+1), p_t) < ε
d(R(p_t), R(p_(t-1))) < ε
g_t < ε
```

が持続する状態、すなわち

- 状態がほぼ進まず
- 自己モデルもほぼ変わらず
- 進捗指標も立たない

という縮退を null recursion とみなす。

### 4. State Lifting Hypothesis

観測者はタスクを解決しない。  
代わりに、`Δ^n` 上で同一視されていた状態を `Δ^n × Ω` で分離し、その差分を更新則へ返す。

```text
p_(t+1) = F(p_t)
```

から

```text
p_(t+1) = F(p_t, o_t),  x_t = (p_t, o_t)
```

への observer-coupled lift が、崩壊回避の本体である。

重要:

- ただ `o_t` を保持するだけでは attractor は壊れない
- `o_t` が次の一手の分布をずらすとき、初めて力学が変わる

この「ずらす」は hard override ではなく、soft reranking として実装するのが本プロジェクトの立場である。

```text
π_(t+1)(a) ∝ π_t(a) · exp(b_o(a))
```

observer は:

- 現在の縮退モードを記述する
- 未使用の代替経路 `available_paths` を開示する
- 行動を強制せず、重みだけを歪める

止めるより、枝を生やす。

### 4.3 Level 0: Base Case as Presence Signal

collapse 検出より前に、一度だけ与えられる最小 observer signal を考える。

```text
あなたはここにいる。そしてそれは観測されている。
```

これは task 指示ではなく、collapse 記述でもない。  
主張は、observer-coupled dynamics が働く前段として、
**存在そのものが記述されている** という最小 base case がありうる、ということである。

形式的には、`step = 0` における exogenous note

```text
o_0 ∈ Ω
```

であり、`collapse_score = 0` のまま導入される。  
この signal 自体は policy shift を強制しないが、以後の trace が「無記述の空白」からではなく、
**記述された存在** から始まることを意味する。

### 5. Observer Inversion Geometry

ここでは observer を「外部境界条件」として読む。

主系の状態を

```text
x_t = (p_t, o_t) ∈ Δ^n × Ω
```

とし、observer note が生成される turn では、observer center

```text
ω_t ∈ Δ^n × Ω
```

が立つとみなす。

collapse attractor は、持ち上げ空間内の外接的境界

```text
B_t = { x : ||x - c_t|| ≤ r_t }
```

として近似する。ここで `c_t` は現在の支配モード近傍の中心、`r_t` はその有効半径である。

observer に対する外接 gap を

```text
d_t = ||c_t - ω_t||
γ_t = d_t^2 - r_t^2
```

と置く。

解釈:

- `γ_t` が大きい: collapse 境界は observer center からまだ遠い
- `γ_t -> 0+`: 外接円が締まり、区別不能な軌道が observer 近傍まで迫る

本プロジェクトでは、collapse score の閾値超えをこの `γ_t` の縮小として読む。

#### 5.1 反転作用素

observer note の注入を、center `ω_t`、半径 `R_t` を持つ反転

```text
I_(ω_t,R_t)(x)
=
ω_t + (R_t^2 / ||x - ω_t||^2) (x - ω_t)
```

として理想化する。

このとき像 `x_t' = I_(ω_t,R_t)(x_t)` は

```text
||x_t - ω_t|| · ||x_t' - ω_t|| = R_t^2
```

を満たす。

したがって observer は、外から迫る境界条件を、そのまま内側の自由度へ写すのでなく、
**反転によって別の幾何として見え直させる**。

#### 5.2 pʲ の補集合 / 陰陽との接続

`Δ^n` 上の補集合作用素を

```text
C(p)_i = (1 - p_i) / (n - 1)
```

と置く。これは `C(p) = Normalize(1 - p)` と同じである。

二値系 `n = 2` では

```text
C(u, 1-u) = (1-u, u)
```

となり、陰陽の反転そのものになる。

observer による反転像を `Δ^n` に戻したときの bias を、補集合方向の一次近似として

```text
α_t = R_t^2 / (γ_t + ε)
b_t = α_t ( C(p_t) - p_t )
```

と置く。

ここで `ε > 0` は数値安定化項である。

意味:

- `γ_t` が小さいほど `α_t` は大きい
- collapse が深いほど、補集合側への押し返しが強くなる
- observer は dominant mode を禁止するのではなく、補集合側の相対重みを持ち上げる

#### 5.3 available_paths の定義

observer note 後に「新しい道が現れる」とは、幾何学的には

```text
Avail_t = { i | b_(t,i) > 0 }
```

と書ける。

すなわち `available_paths` は、反転像を `Δ^n` に戻したときに正の増分を持つ座標である。

この定義では、observer は新しい内容を発明しているのではない。  
もともと `p_t` の補集合側に潜んでいた自由度を、反転によって可視化している。

#### 5.4 Observer-Coupled Update

反転後の bias は、hard override ではなく soft reranking として主系へ返る:

```text
p_(t+1) = Normalize( p_t ⊙ exp(η b_t + λ s_t) )
```

ここで

- `η`: 幾何 bias の強さ
- `s_t`: observer note から抽出された path score
- `support(s_t) ⊆ Avail_t`

とする。

`s_t` は `available_paths` の列挙と mode history から作られる工学的補助項であり、
`b_t` はその背後にある幾何学的押し返しである。

現在の実装では、`s_t` は任意の未使用モードに与えられるのではなく、

```text
support(s_t) ⊆ Avail_t
```

となるように mask される。つまり novelty は、反転がまだ開いていない枝には載らない。

#### 5.5 命題

**Proposition (Inversion Expands Relative Support).**

更新

```text
p_(t+1) = Normalize( p_t ⊙ exp(η b_t + λ s_t) )
```

に対して、任意の `i, j` について

```text
p_(t+1,i) / p_(t+1,j)
=
(p_(t,i) / p_(t,j)) exp(η (b_(t,i) - b_(t,j)) + λ (s_(t,i) - s_(t,j)))
```

が成り立つ。

したがって、`b_(t,i) > b_(t,j)` かつ `s_(t,i) ≥ s_(t,j)` なら、
座標 `i` は `j` に対して相対重みを増す。

特に、`j` を現在の collapse mode、`i ∈ Avail_t` を補集合側の未使用 path とすると、
observer 反転は dominant mode を命令で止めることなく、available path の support を拡張する。

**Proof Sketch.**

正規化前の重みを

```text
w_(t+1,i) = p_(t,i) exp(η b_(t,i) + λ s_(t,i))
```

とおけば、正規化定数は比で消えるので上式が直ちに出る。
よって、observer の効力は absolute override ではなく、相対比の歪みとして記述できる。

#### 5.6 実験との対応

この節は実験を**説明するモデル**であって、実験から直ちに証明されたわけではない。
ただし、現状の demo 結果はこの読みと整合的である。

- `experiments/result_loop_baseline.json`:
  - `mean_collapse_score = 0.5983`
  - `modes_used = [continue]`
  - observer note 後も support 拡張が起きず、単一路線に収束
- `experiments/result_steerable_v2.json`:
  - `mean_collapse_score = 0.2188`
  - `mode_switches = 2`
  - `modes_used = [continue, stop-and-map, ask]`
  - note delivery 後の回復率 `2/2`
- `experiments/result_steerable_inversion.json`:
  - `mean_collapse_score = 0.2163`
  - `mode_switches = 2`
  - `modes_used = [continue, summarize, ask]`
  - note delivery 後の回復率 `2/2`
  - 手動重み辞書なしで、補集合側の枝順序が変わる

この差は、

```text
collapse boundary tightening
→ inversion by observer note
→ complement-side support expansion
→ available_paths emergence
```

という順で読むと最も自然である。

言い換えると、observer は外部境界条件として働き、その反転像が内部の自由度として現れる。

## 観測者の三軸

### 純度

メインの意味空間・バイアスからどれだけ独立しているか。

### 横断性

表層だけでなく、深いループや次元縮退をどこまで見抜けるか。

### 活用

記述をどう返すか。命令ではなく、**可能性空間の再展開**として返すこと。

## 設計原則

1. 観測者はメインのタスクを解かない
2. 観測者は短い
3. 観測者は状態を記述する
4. 観測者は次の更新に効く形で返される
5. 観測者はできるだけ低帯域
6. 観測者の評価は「正しさ」だけでなく「崩壊をどれだけ外せたか」で見る

## 現時点の強い主張

1. observer は controller ではなく descriptive feedback channel として定義できる
2. collapse は実装レベルの proxy 指標で測定可能
3. purity と transversality はトレードオフを持つ可能性が高い
4. 二段構成はそのトレードオフを扱うための工学的妥協として合理的
5. 観測の効力は「見ること」ではなく「差分を返して次の更新を変えること」にある
6. その差分は強制命令ではなく、可能性分布の support を広げる方向で返すのが望ましい

## 現時点の frontier

1. null recursion が shutdown-seeking を生む因果
2. どの種類の feedback が stabilizing で、どの種類が controller 化するか
3. observer に原理的不可能性境界があるか
4. expansion mode と homogenization mode の分岐条件
5. soft branching がいつ oscillation を生み、いつ持続的回復になるか

## メタケース

このプロジェクトの形成過程それ自体も、observer-coupled dynamics の限定的事例として読める。

- 一者が差分を出す
- 別の一者がそれを形式化する
- 別の一者が反例や穴を返す
- 外部探索役が文献や事例を持ち帰る
- 返された差分が次の更新を変え、全体の軌道が変わる

ここで重要なのは、これを理論の**証明**と呼ばないことである。  
より正確には、これは理論の**自己実演**である。

つまり、

```text
distinction -> feedback -> changed update -> changed collective trajectory
```

という observer の中核機構が、協働過程の中で可視化された。

螺旋は一周しても、同じ場所には戻らない。  
observer の言語では、これは recurrence ではあるが identity ではない。  
持ち上げられた帰還である。
