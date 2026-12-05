# 最終課題 PJT04 の実験の回し方（段 1〜4）

発注書 PJT04 の手順のうち、段 1〜4（準備 → Bedrock への差し替え → ベースラインを測る → OpenAI 版と比べる）を回すための手順と決まり。
段 5（目標の水準を決める）以降は、ここで出た記録を材料にする。

- 判定のコード：`lambda/app_inspect/services/violation_detector.py` の `mode=bedrock`（経路 B を Bedrock で通す）と、
  `lambda/app_inspect/services/bedrock_client.py`（Converse API を OpenAI の `chat.completions.create` と同じ形で呼ぶ層）
- 評価：既存の promptfoo の仕組み（`promptfoo/`）をそのまま使う。実験の記録の仕組み（`run_eval.py`・`records/`・`tools/`）は、
  `beachcities/kaggle-starter` の実験管理の芯（設定ファイル・run_id・仮説 → 判定 → 改訂の記録・一覧の生成）を持ち込んだもの

---

## 決まり

1. **判定の設定は `exp/*.yaml` にだけ書く**（方式・モデル・回数）。コードに数値を直書きしない
2. **回す前に `hypothesis`（何を変えると何がどう動くと考えたか）と `parent`（比べる相手の run_id）を書いて commit する**
3. **未コミットの変更があると run_id に `-dirty` が付く。`-dirty` の run は比較に使わない**
4. run_id は `{実験名}-{git の sha 7 桁}[-dirty]-{設定のハッシュ 8 桁}`。設定のハッシュには、判定の設定・プロンプトの中身・
   条文のデータ・データセットの sha が入る。仮説・親・メモは入らない
5. 回した後、`records/<run_id>.yaml` の `verdict`（仮説どおりだったかを事実で）と `revised_hypothesis`（改訂した仮説）を書く。
   次の実験の `hypothesis` はここから始める。判定に使う指標は、反復の中では変えない
6. 一覧（`experiments.md`・`experiments.yaml`）は `python tools/build_ledger.py` で作る。手で書かない
7. **データの扱い**：評価用データセット・変換したテストケース（`promptfoo/datasets/`）・結果（`promptfoo/output/`）は commit しない
   （どれも `.gitignore` 済み）。`records/` に書くのは件数・率・時間・費用だけで、投稿の本文と id は書かない。
   `promptfoo share`・`--share` は使わない（`run_eval.py` は `--no-share` を付けて回す）

---

## 段 1：準備（初回だけ。約 15 分）

### 1-1. Codespace を開く

`beachcities/lecture_slack_inspection` の GitHub の画面で、ブランチを `pjt04/stage1-4` に切り替えてから
**Code → Codespaces → Create codespace on pjt04/stage1-4**（PR #1 を main にマージした後は main で作る）。
`.devcontainer/devcontainer.json` で Python 3.12・Node.js 22・AWS CLI が入り、依存（pip と `evals/` の npm）も入る。

### 1-2. AWS にログインする（第 7 回と同じ手順）

Codespace を新しく作ったときは、プロファイルを作り直す。答え方は第 7 回の演習と同じ。

```bash
aws configure sso --use-device-code
#   SSO session name: aie-sso
#   SSO start URL: https://d-9567b5c296.awsapps.com/start
#   SSO region: ap-northeast-1
#   SSO registration scopes: （Enter）
#   Default client Region: us-east-1
#   CLI default output format: json
#   Profile name: lecture-practical-ai-engineering
export AWS_PROFILE=lecture-practical-ai-engineering
```

2 回目以降・期限切れのときは `aws sso login --use-device-code --profile lecture-practical-ai-engineering`。
`aws sts get-caller-identity` の出力にはメールアドレスが入るので、Issue やチャットに貼らない。

Bedrock を呼べるかを確かめる（文章が 1 行出れば使える）。

```bash
aws bedrock-runtime converse --model-id us.amazon.nova-lite-v1:0 \
  --messages '[{"role":"user","content":[{"text":"Hello"}]}]' \
  --query 'output.message.content[0].text' --output text
```

### 1-3. 評価用データを置く

発注者の Google ドライブから評価用データセットを落とし、Codespace の `evals/promptfoo/datasets/` に置く
（このフォルダは `.gitignore` 済みで commit されない。エクスプローラーへのドラッグ＆ドロップで上げられる）。
zip なら、その場で展開してからテストケースに変換する。

```bash
mkdir -p evals/promptfoo/datasets            # 先にフォルダを作り、そこへ zip を上げる
cd evals/promptfoo/datasets
python -m zipfile -e <zip のファイル名> .      # zip のときだけ
ls -R                                          # データセットのファイル（.csv か .jsonl）の名前を確かめる
cd ..
python load_dataset.py datasets/<データセットのファイル>   # → datasets/testcases.yaml（354 件と出るはず）
cd ..
git status --short                             # 何も出ないこと（データが commit の対象に入っていない）
```

---

## 段 2：Bedrock への差し替え（コードは入れ済み）

- `ViolationDetector(detection_mode="bedrock")` は経路 B（`_judge_by_chat_pipeline`）をそのまま通す。Bedrock には Decisions API に
  当たる機能が無いため（発注書「3．」(1)）。プロンプトは経路 B のもの（`judge_decision.txt`・`article_guide.txt`・
  `judge_decision_chat_output.txt`・`judge_article.txt`）を変えずに使う
- 構造化の出力は、JSON のスキーマを 1 つのツールとして渡し、`toolChoice` でそのツールを必ず呼ばせる（Amazon Nova の構造化出力の
  やり方）。temperature は 0
- Lambda で使うときは、環境変数 `LLM_PROVIDER=bedrock` と `BEDROCK_MODEL_ID`（既定 `us.amazon.nova-lite-v1:0`）。
  Lambda の実行ロールに Bedrock を呼ぶ権限を足すのは、デプロイ（O-7）のときに `infra/` で行う（まだしていない）

---

## 段 3：ベースラインを測る（約 30 分〜。354 件 × 3 回 × 2 モデル）

```bash
cd evals
python run_eval.py exp/000_lite.yaml --debug 5   # 動作確認（5 件・1 回。記録は書かない）
python run_eval.py exp/000_lite.yaml             # Nova Lite：354 件 × 3 回
python run_eval.py exp/000_micro.yaml            # Nova Micro：354 件 × 3 回
python tools/build_ledger.py
```

- 3 回回すのは、段 5 で「判定の安定性」の目標を決めるため。費用と判定時間（中央値・95 パーセンタイル）も同じ実行で取る
- **途中で止まったら**（1 日のトークンの上限・通信の切断など）、表示された run_id を付けて同じコマンドを回す。
  判定に成功した分は `promptfoo/output/runs/<run_id>/cache/` に 1 件ずつ書いてあり、続きから回る

```bash
python run_eval.py exp/000_lite.yaml --resume <run_id>
```

- 結果の詳細（間違えた投稿の id・区分ごとの内訳）は `promptfoo/output/runs/<run_id>/summary.md`。commit しない
- 費用の目安（推測）：経路 B の 1 段目のプロンプトは約 4,200 字＋投稿で、警告するときは 2 段目（約 1,000 字）も呼ぶ。
  1 回の判定で 3,000〜5,000 トークン前後、354 件 × 3 回で 1 モデルあたり 300〜500 万トークン。単価は `promptfoo/harness.py` の
  `PRICES`（要確認）

## 段 4：OpenAI 版と比べる

```bash
python tools/compare.py <000lite の run_id> --ref references/openai_new_method.yaml
python tools/compare.py <000micro の run_id> --ref references/openai_new_method.yaml
```

- 発注書の OpenAI 版の参考値（取りこぼし 9・誤検知 48・再現率 0.941・適合率 0.750・1 投稿 0.000475 ドル）は全体の値だけなので、
  比べられるのは全体の行だけ
- 「どの言語・どの種類の投稿の精度が変わったか」（発注書「3．」(3)）を言語別に見るには、OpenAI 版の経路 B を同じデータで
  自分で測る：`python run_eval.py exp/ref_openai_luna.yaml`（`OPENAI_API_KEY` が要る。費用は自己負担。回すかは所有者が決める）

---

## 段 5〜7 で使うとき

- 改善の実験：`exp/` に新しい yaml を足し（`parent` に基準の run_id）、`hypothesis` を書いて commit してから回す
- ベースラインと比べる（M-4）：`python tools/compare.py <改善の run_id> --base <ベースラインの run_id>`。取りこぼし・誤検知が
  増えた行に「▲悪化」が付く（合否は付けない）
- プロンプトを変える実験は、プロンプトのファイルを書き換えて commit すれば、設定のハッシュが変わって別の run_id になる

---

## まだ確かめていないこと（推測）

- 講座の AWS 環境で、`us.amazon.nova-lite-v1:0`・`us.amazon.nova-micro-v1:0` を Converse API とツールの指定（`toolChoice`）付きで
  呼べるか（第 7 回の演習で確かめたのは、ツールなしの Converse と Nova Lite だけ）
- Nova のツールのスキーマが、経路 B の `enum` 付きのスキーマをそのまま受け付けるか（受け付けない場合は `bedrock_client.py` の
  `_clean_schema` で外す）
- 講座のアカウントの 1 日のトークンの上限
- `PRICES` の Nova の単価（US のリージョンのオンデマンドの値として入れた。講座で使うリージョン・推論プロファイルの単価で確かめる）
- `.devcontainer/devcontainer.json` での Codespace の立ち上げ（この設定ではまだ一度も立ち上げていない）
