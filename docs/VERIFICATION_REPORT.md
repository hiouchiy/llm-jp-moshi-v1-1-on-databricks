# 検証レポート: LLM-jp-Moshi-v1.1-base on Databricks

- 検証日: 2026-12-23〜24（JST）
- モデル: [llm-jp/llm-jp-moshi-v1.1-base](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base)（revision `6a1dccb7f91bb882a97b0aa36ded9dbeaa2008be`）
- 対象: NII LLM-jp の、日本語に特化した full-duplex 音声対話モデルの新バージョン（[公式発表](https://llmc.nii.ac.jp/topics/20261222/)）
- 結果: AI Runtime **PASS** ／ Model Serving **PASS** ／ ブラウザからのライブ会話 **OK**

うまくいかなかった試行も含めた、作業の記録です。

## 1. 事前調査

| 項目 | 内容 |
|---|---|
| 推論エンジン | Kyutai の `moshi`（PyTorch）。Model Card は `moshi<=0.2.2` を指定し、`moshi.server --hf-repo llm-jp/llm-jp-moshi-v1.1-base` での起動を案内 |
| 構成 | Moshi 7B（`config.json`: dim 4096、32 層、depformer 6 層、dep_q 8）、Mimi codec（24 kHz、12.5 Hz、8 codebooks を使用）、テキストは rinna の 32k SentencePiece |
| 重み | `model.safetensors` BF16 約 15.4 GB（`fp32` tag に元の FP32） |
| GPU | `GPU_1xA10`（A10G 24 GB）。Model Card は 24 GB 以上の GPU を要求 |
| 入出力の定義 | ユーザーの発話 wav の後ろに 4 秒の無音を足し、80 ms（1,920 サンプル）ずつ Moshi に流す。各フレームで Moshi が出すテキスト token（inner monologue）と音声（Mimi で decode）を集める。`moshi.run_inference` と同じループで、ライブの対話と同じ処理をオフラインで再現する |
| サンプリング | moshi 0.2.2 の LMGen の既定値（音声 temp 0.8 / top_k 250、テキスト temp 0.7 / top_k 25）、seed 4242 |
| Serving | PyFunc（base64 の wav を受け取り、応答の wav（base64）とテキストを返す）。`GPU_MEDIUM`（A10G）。`databricks_ai_v5` の AI Runtime run から env_pack で登録 |
| topic-prompted 版 | 公式の `moshi.server` では動かず、llm-jp/llm-jp-moshi の独自サーバー（`inference/server.py`）が必要。今回は対象外（未検証） |

## 2. AI Runtime（`databricks_ai_v6`、`GPU_1xA10`）

### 試行の記録

| # | 結果 | 原因と対処 |
|---|---|---|
| 1 | FAIL（ロード時） | moshi の strict な読み込みが「キー名の不一致」で失敗。`model.safetensors` の 166 個のテンソル名が `gating.linear_in_weight` / `gating.linear_out_weight` / `self_attn.out_proj_weight` になっている。moshi 0.2.0〜0.2.12 のどの版も `gating.linear_in.weight` / `.linear_out.weight` / `out_proj.weight`（nn.Linear の名前）を使う。LLM-jp-Moshi-v1 と Kyutai の moshiko の重みも後者。`fp32` tag（`1b68bf97`）の重みも同じ名前なので、BF16 変換で生じたものではない |
| 2 | FAIL（初回の推論） | 対処: 名前を置き換えると、355 個の名前と shape が LLM-jp-Moshi-v1 と完全に一致することを、safetensors のヘッダー（HTTP range request で取得）で確認した。新しい名前は同じ長さなので、ダウンロードした `model.safetensors` のヘッダーだけをその場で書き換える（テンソルのデータには触れない）。これでロードは 3.7 秒で成功した。次に、moshi 0.2.2 の `utils/quantize.py` の `linear()` が、量子化していない重みでも毎回 `import bitsandbytes` するため `ModuleNotFoundError`（AI v6 には bitsandbytes が入っていない。moshi 0.2.2 の Linux 向け依存には含まれている） |
| 3 | FAIL（自前のコード） | bitsandbytes 0.51.0 を追加（torch は constraints で固定）。推論ループは動いたが、テキスト token の取り出し（`tokens[:, 0]` が `[B, 1]`）を誤り、`id_to_piece` に list を渡していた |
| 4 | **PASS** | `tokens[:, 0, 0]` に修正。すべてのテスト（8 件、うち 2 件は参考）が成功 |

### 環境

- torch 2.11.0+cu130、numpy 2.3.4、safetensors 0.8.0、sentencepiece 0.2.1、einops 0.8.2、huggingface-hub 1.22.0（すべて AI v6 に同梱のまま）
- 追加: `moshi==0.2.2`（`--no-deps`。宣言されている `torch<2.7`、`huggingface-hub<0.29` などの版指定は使わない）、`bitsandbytes==0.51.0`
- moshi 0.2.2 は torch 2.11 でも問題なく動いた（CUDA graphs も含む）

### 結果

| 項目 | 値 |
|---|---|
| 重みのダウンロード | 37.7 秒（約 15.4 GB） |
| ロード | 3.7 秒 |
| warm-up（CUDA graphs の capture を含む最初の 3 秒の推論） | 24.6 秒 |
| GPU メモリ（ロード後、torch） | 16.21 GiB |
| 1 ステップ（80 ms 分）の処理時間 | 55.1 ms（実時間の上限 80 ms に対して 0.69 倍。1.45 倍速） |
| GPU メモリのピーク（nvidia-smi、batch 4 を含む） | 22,151 MiB |

テスト（`results/ai_runtime.json`）:

- `ja_reply_0`〜`2`: 日本語の発話（FLEURS、10.7〜22.6 秒）に対して、発話の後の無音区間でも話し続け（RMS 0.044〜0.066）、テキストも日本語。例: 「こんにちは何か気になっている家電はありますか?はいへえはいなるほどそこまで意識されているんですねさっき技術の発展以外に」（入力の発話は技術決定論についての読み上げ文）
- 応答のパターン: どの入力でも、まず「こんにちは」と挨拶して、学習した 15 話題のどれかについて質問から入る（家電、節約、ネットショッピングなど）。相手が話している間は「はい」「へえ」「うんうん」と相づちを打ち、内容の一部を拾って返す（「さっき技術の発展以外に」）。合成対話コーパスの「相手に質問しながら雑談する」スタイルがそのまま出ている
- `ja_reply_0_again_after_reset`: 同じ seed で 2 回目を実行すると、テキストも音声の RMS も 1 回目と同一（state の reset が正しく効いている）
- `realtime_capable`: 平均 55.14 ms/step < 80 ms
- `ja_long_input_60s_class`: 6 発話をつないだ 95.6 秒の入力でも最後まで動作。ただし後半は「はいはいはい…」と相づちの繰り返しが長く続いた
- `en_reply_info`（参考）: 英語の発話にも日本語で話しかけたが、発話が終わったあとは黙った（無音区間の RMS 0.0002）
- `asr_of_generated_speech_info`（参考）: 生成した音声を Whisper large-v3-turbo で書き起こし、Moshi のテキストストリームと比べた CER は 0.052 / 0.213 / 0.105（句読点・記号を除いて比較）。生成音声はテキストストリームとほぼ同じ内容を話している。ずれは「普段の生活」→「子どもの清潔」のような聞き取りの違い

### ベンチマーク（`results/benchmark_ai_runtime.json`）

同じ 16 発話（計 208.3 秒、各 + 無音 4 秒 = 272.3 秒）。

1 セッションずつ（PyFunc の 1 replica と同じ処理）:

| concurrency | 経過 | RTFx | req/s | 遅延 p50 | 遅延 p95 | エラー |
|---|---|---|---|---|---|---|
| 1 | 188.3 秒 | 1.45 | 0.085 | 11.3 秒 | 15.7 秒 | 0 |
| 4 | 188.7 秒 | 1.44 | 0.085 | 43.6 秒 | 53.3 秒 | 0 |
| 16 | 190.2 秒 | 1.43 | 0.084 | 114.3 秒 | 182.7 秒 | 0 |

同時に処理するセッション数（batch）:

| batch | 経過 | RTFx | ms/step（p50） | 各セッションが実時間 | torch のピーク |
|---|---|---|---|---|---|
| 1 | 192.6 秒 | 1.41 | 56.2 | ○ | 16.37 GiB |
| 2 | 115.9 秒 | 2.35 | 57.2 | ○ | 17.87 GiB |
| 4 | 66.0 秒 | 4.12 | 64.7 | ○ | 20.85 GiB |
| 8 | — | — | — | × | 21.23 GiB（確保中に失敗） |

- A10G 1 枚で、4 セッションまでは各セッションが実時間（80 ms/step 未満）で動く
- batch 8 は streaming state の確保中に失敗した。記録された例外は、失敗後に batch-1 の state を作り直したときの moshi の assertion（`is already streaming!`）で、元の例外は GPU メモリ不足と推定（元の例外は記録できていない。自前のコードの改善点）

## 3. Model Serving

### 登録（AI Runtime、`databricks_ai_v5`、`GPU_1xA10`）

登録は `databricks_ai_v5` の AI Runtime run で行い、依存関係は env_pack で同梱した。

| # | 結果 | 内容 |
|---|---|---|
| 1 | FAIL（登録前の検査） | 保存した PyFunc を別プロセスで読み込む検査で、入力例を `DataFrame.to_json` → `pd.read_json` で往復させたところ `pad_silence_sec` の 2.0 が int64 になり、signature（double）の検査で `Incompatible input types for column pad_silence_sec. Can not safely convert int64 to float64.`。モデルのロード（load_context）までは成功していた |
| 2 | 登録成功（UC v1） | 入力例を JSON の records → `pd.DataFrame` で作るよう修正（Model Serving の `dataframe_records` と同じ）。別プロセスの検査: ロード 8.5 秒、predict 48.6 秒（warm-up の待ちを含む）、55.38 ms/step、音声あり。`log_model` 70.4 秒、`register_model`（env_pack）653.1 秒 |

- AI v5 の環境: torch 2.9.0+cu129、numpy 2.1.3、safetensors 0.7.0。追加は moshi 0.2.2（`--no-deps`）、mlflow 3.13.1、databricks-sdk 0.180.0（とその依存）。bitsandbytes は AI v5 に同梱（moshi は量子化しない限り import するだけ）
- signature は明示（`audio_b64` だけ必須、`pad_silence_sec` double / `seed` long / `return_audio` boolean は任意）。`infer_signature` だとすべて必須になる

### エンドポイント

- `GPU_MEDIUM`、`Small`、scale-to-zero 有効。作成から READY まで 703.9 秒（11.7 分）
- クライアント（AI Runtime の A10、`databricks_ai_v6`）からの最初のリクエストまで 18.2 秒
- テスト（`results/serving.json`）: `ja_reply_0`〜`2` 成功（サーバー側 55.75〜55.86 ms/step、遅延 10.4〜18.7 秒）、`en_reply_info`（参考）、`text_only_response`（`return_audio: false` でテキストだけ）、`bad_audio_rejected`（音声でないデータで `error` 欄に `LibsndfileError` が返る）。すべて成功
- 応答の中身は AI Runtime の同じ入力・同じ seed と一致しない（AI v5 の torch 2.9 と AI v6 の torch 2.11 で乱数・kernel が違うため、と推定）。話し方の傾向は同じ
- OpenAI 互換の呼び出し: 対象外（音声の PyFunc）

### ベンチマーク（`results/benchmark_serving.json`）

| concurrency | 経過 | RTFx | req/s | 遅延 p50 | 遅延 p95 | サーバー ms/step | エラー |
|---|---|---|---|---|---|---|---|
| 1 | 192.3 秒 | 1.42 | 0.083 | 11.5 秒 | 16.0 秒 | 55.8 | 0 |
| 4 | 191.1 秒 | 1.43 | 0.084 | 42.9 秒 | 57.3 秒 | 55.9 | 0 |

- 1 replica はセッションを 1 つずつ処理するので、並列度を上げても RTFx は変わらない（AI Runtime の「1 セッションずつ」と同じ傾向・ほぼ同じ値）

### 後片付け

- 作成したエンドポイントは削除済み（削除後に GET で存在しないことを確認）

## 4. 未解決・今後

- topic-prompted 版（llm-jp/llm-jp-moshi の独自サーバー）は未検証
- 実際の会話音声での応答の質は未評価（入力は読み上げ音声の FLEURS）
  - 2026-12-24 追記: ブラウザから計約 13 分会話した（§5）。定量的な評価はしていない
- batch 8 の失敗時の元の例外を記録できていない（自前のコードの改善点: state の作成に失敗したときに、作りかけの streaming state を片付けてから batch-1 の state を作り直す）
- Model Card の手順（`moshi.server --hf-repo llm-jp/llm-jp-moshi-v1.1-base`、moshi<=0.2.2）は、キー名の不一致でそのままでは読み込めないと考えられる（moshi の strict な読み込みを AI Runtime で確認）
  - 2026-12-24 追記: `moshi.server` に `--moshi-weight`（名前を直したファイル）を渡す形で起動し、ライブ会話までできた（§5）。直さないファイルを `moshi.server` で読む試行はしていない

## 5. ライブ会話（2026-12-24 JST、AI Runtime + SSH トンネル）

ブラウザからマイクで話す本来の full-duplex の形を、`databricks ssh connect` のポート転送で試した。コードは `live/`、実測値は `results/live_selfcheck.json`、記事は `docs/zenn_article_live.md`。

### 構成

- `databricks ssh connect --name <name> --accelerator GPU_1xA10 --environment-version 6 --server-timeout 1h30m --shutdown-delay 15m`（Databricks CLI v1.30.0、us-east-1）
- GPU ノードで Kyutai の `moshi.server`（moshi 0.2.2）をポート 3000 で起動。手元の PC の `localhost:8998` に転送し、ブラウザで Kyutai の Web 画面（`kyutai/moshi-artifacts` の `dist.tgz`、`moshi.server` が自動で取得）を開く
- クライアントは日本のノート PC

### 試行の記録

| # | 内容 | 結果 | メモ |
|---|---|---|---|
| 1 | `databricks ssh connect`（`--environment-version 6`） | 接続 OK | SSH のセッションの Python は標準のサーバーレス環境 6（Python 3.12）。torch 2.11.0+cu130（AI 環境 v6 と同じ版）を `download.pytorch.org/whl/cu130` から入れた（49 秒）。メモリは `free` で 62 GB（52 GB 空き） |
| 2 | ポート転送の方法 | — | `databricks ssh connect` は、`--name` の名前を ssh の接続先の名前にして `ssh ... <name>` を実行する（`--debug` の出力で確認）。自己チェックの 1〜3 回目は、同じオプションに `-L` を足した ssh で転送した。記事の手順は、`~/.ssh/config` の `Host <name>` に `LocalForward` を書く方法にした（試行 5） |
| 3 | `moshi.server`（sphn 0.2.1） | 起動前に検出 | moshi 0.2.2 は `sphn>=0.1.4` を宣言しているが、`server.py` は sphn 0.1 の `read_pcm` / `read_bytes` を使う。sphn 0.2.1 にはない。`sphn<0.2`（0.1.12）に固定 |
| 4 | `moshi.server --port 3000`、`-L 8998:127.0.0.1:3000` | **OK** | `moshi.server` は `--host` を `web.run_app` に渡しておらず、0.0.0.0 と [::] で待ち受ける |
| 5 | 記事の手順（`~/.ssh/config` に `Host <name>` + `LocalForward 8998 localhost:3000`、`databricks ssh connect --name <name> ... -- bash start_server.sh`） | **OK** | `setup.sh` は sphn を消した状態から再実行して確認（59 秒、モデルの再ダウンロード 48.7 秒を含む） |

スピーカーで試すと、Moshi のテキストは自分で質問して自分で答える形が多くなった（相手の声の代わりに自分の声を拾っていたと推定）。ヘッドホンにすると会話が成立した。

### 実測（`results/live_selfcheck.json`）

- PC からワークスペースまでの TCP の接続時間: 184 / 186 / 199 / 203 / 476 ms
- トンネル越しの WebSocket の ping（0.5 秒おきに 60 回）: min 183、p50 188、p90 248、p95 297、max 319 ms
- 自己チェック（macOS `say -v Kyoko` の 6.9 秒 + 無音 8 秒を、80 ms ごとの Ogg Opus で実時間に送信）:

| 回 | 転送 | ping p50 / p95（待機中） | ping p50 / p95（送信中） | 音声のフレームの遅れ p50 / p95 / max | 応答のテキスト |
|---|---|---|---|---|---|
| 1 | `ssh -L` | 302 / 507 ms | 424 / 1,408 ms | —（指標の追加前） | こんにちはお散歩に行かれるんですねいいですね… |
| 2 | `ssh -L` | 1,340 / 2,969 ms | 864 / 4,943 ms | 3,349 / 4,984 / 5,425 ms（最初の 2 秒 4,916 → 最後の 2 秒 1,953） | こんにちおなじみのななですか?うん私は近所の公園までゆっくり散歩に… |
| 3 | `ssh -L` | 187 / 366 ms | 211 / 518 ms | 512 / 833 / 1,023 ms（最初 490 → 最後 489） | こんにちは私は近所の公園を散歩しましたね季節の花が咲いていてきれいでした |
| 4 | 記事の手順 | 182 / 186 ms | 184 / 204 ms | 481 / 496 / 514 ms（最初 484 → 最後 480） | こんにちはお散歩に行かれるんですねいいですね… |

  - 「フレームの遅れ」は、j 番目の入力のチャンクを送ってから j 番目の音声のメッセージが届くまで（Ogg のヘッダーのページは除く）
  - 2 回目は待機中の ping から遅く、通信の一時的な混雑と推定（GPU の処理は 56 ms 前後で変わらない）。原因の切り分けはしていない
- GPU の 1 フレームの処理時間（`moshi.server` のログ）: 自己チェックと会話の計 9 接続で平均 56.3〜56.6 ms。80 ms を超えたのは自己チェック 2 回目の 1 フレーム（102.2 ms）だけ。ブラウザからの会話は 5 接続・計 765 秒で、平均 56.5 ms、最大 60.9 ms
- Web 画面の表示（会話 1 回の終了時、スクリーンショット）: Audio played 2:56.13、Missed audio 0:14.57、Latency 0.634、Min/Max buffer 0.000 / 0.239

### うまくいかなかったこと

- 受け取った Moshi の音声（Ogg Opus）を sphn 0.1.12 の `OpusStreamReader` で wav に戻すと、14.8 秒分のうち 4.0 秒しか得られなかった。読み出しの方法（`append_bytes` → `read_pcm` の呼び方）の問題と推定。記事・`live/` には含めていない

### 後片付け

- SSH サーバーの job run（`ssh-server-bootstrap-<name>`）を `databricks jobs cancel-run` で取り消し、`TERMINATED / CANCELED` を確認
- 手元の `~/.ssh/config` は元に戻した
