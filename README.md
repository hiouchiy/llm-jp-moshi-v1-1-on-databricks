# LLM-jp-Moshi-v1.1 on Databricks（AI Runtime / Model Serving）

NII LLM-jp が 2026-12-22 に公開した日本語の full-duplex 音声対話モデル [LLM-jp-Moshi-v1.1-base](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base) を、Databricks の AI Runtime（サーバーレス GPU）と Model Serving で動かした検証コードと結果です。

full-duplex は「聞きながら話す」方式で、Moshi は 80 ms ごとに相手の音声を受け取り、同時に自分の音声とテキスト（inner monologue）を 1 フレームずつ出します。ここでは、ユーザーの発話 wav の後ろに 4 秒の無音を足して Moshi に流し、応答の音声とテキストを受け取る**オフライン推論**として入出力を定義しました（ライブの対話と同じループです）。

> 個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。

## 結果

| | 結果 | GPU | 環境 | 主な数値 |
|---|---|---|---|---|
| AI Runtime | **PASS**（6/6、ほかに参考 2 件） | `GPU_1xA10`（A10G 24GB） | `databricks_ai_v6`（torch 2.11.0+cu130）+ moshi 0.2.2 | 55.1 ms/step（実時間の上限 80 ms）、RTF 0.69、ロード 3.7 秒、batch 4 まで各セッションが実時間 |
| Model Serving | **PASS**（5/5、ほかに参考 1 件） | `GPU_MEDIUM`（A10G） | PyFunc、`databricks_ai_v5`（torch 2.9.0+cu129）の run から env_pack で登録 | 55.8 ms/step、遅延 p50 11.5 秒（並列度 1、音声は平均 17 秒）、READY まで 11.7 分 |

詳しい数値は `results/*.json`、試行の記録は `docs/VERIFICATION_REPORT.md` にあります。

### ベンチマーク（AI Runtime、A10G 1 枚）

FLEURS ja test の先頭 16 発話（計 208.3 秒）。各発話 + 無音 4 秒（計 272.3 秒）を 1 回ずつ処理。RTFx = 処理した音声の秒数 / 経過時間。

| 方式 | 条件 | RTFx | 遅延 p50 / p95 | エラー |
|---|---|---|---|---|
| 1 セッションずつ | concurrency 1 | 1.45 | 11.3 秒 / 15.7 秒 | 0 |
| 1 セッションずつ | concurrency 4 | 1.44 | 43.6 秒 / 53.3 秒 | 0 |
| 1 セッションずつ | concurrency 16 | 1.43 | 114.3 秒 / 182.7 秒 | 0 |
| 同時処理 | batch 2 | 2.35 | —（57.2 ms/step） | 0 |
| 同時処理 | batch 4 | 4.12 | —（64.7 ms/step） | 0 |
| 同時処理 | batch 8 | — | GPU メモリに収まらず | — |

### ベンチマーク（Model Serving、GPU_MEDIUM × 1 replica）

同じ 16 発話を 1 リクエスト 1 発話で送信（クライアントは AI Runtime）。1 replica はセッションを 1 つずつ処理するので、並列度を上げた分は待ち行列になります。

| 並列度 | RTFx | 遅延 p50 / p95 | エラー |
|---|---|---|---|
| 1 | 1.42 | 11.5 秒 / 16.0 秒 | 0 |
| 4 | 1.43 | 42.9 秒 / 57.3 秒 | 0 |

## ライブ会話（ブラウザから話す）

AI Runtime の A10 で `moshi.server` を動かし、`databricks ssh connect` のポート転送で、手元の PC のブラウザからマイクで会話できます。手順・スクリプト・遅延の実測値は [`live/README.md`](live/README.md) にあります（2026-12-24 に確認）。

## 再現手順

前提: Databricks CLI（`databricks auth login -p <profile>`）。ワークスペースのホスト名やカタログ名はコードに書いていません。プロファイルと引数で渡します。

```bash
# 1) AI Runtime: スモークテストとベンチマーク（AI 環境 v6、A10 1 枚）
databricks air run -f air/workload.yaml --watch -p <profile>

# 2) Model Serving 用に UC へ登録（AI 環境 v5 の run から env_pack で登録）
databricks air run -f air/workload.yaml --watch -p <profile> \
  --override environment.version=databricks_ai_v5 --override env_variables.AIR_ENVIRONMENT=databricks_ai_v5 \
  --override env_variables.STAGE=register --override env_variables.UC_MODEL=<catalog>.<schema>.llm_jp_moshi_v1_1 \
  --override "env_variables.EXTRA_PIP=mlflow>=3.12,<3.14 databricks-sdk>=0.102.0"

# 3) エンドポイントを作成（GPU_MEDIUM = A10G、scale to zero）
python3 serving/create_endpoint.py --profile <profile> --uc-model <catalog>.<schema>.llm_jp_moshi_v1_1 \
  --version <v> --endpoint <endpoint-name> --workload-type GPU_MEDIUM --scale-to-zero

# 4) エンドポイントのテストとベンチマーク（AI Runtime から呼ぶ）
databricks air run -f air/bench_endpoint.yaml --watch -p <profile> --override env_variables.ENDPOINT_NAME=<endpoint-name>

# 5) 後片付け
python3 serving/cleanup.py --profile <profile> --endpoint <endpoint-name>
```

### リクエストの形式（PyFunc）

```json
{"dataframe_records": [{"audio_b64": "<base64 の WAV/FLAC>", "pad_silence_sec": 4.0, "return_audio": true}]}
```

応答は `{"text": "<Moshi のテキスト>", "audio_b64": "<24 kHz mono の WAV>", "input_sec", "output_sec", "ms_per_step", "rtf", "latency_sec", "error"}` です。`pad_silence_sec` は小数（`4.0`）で渡してください（signature が double のため、整数の `4` は型の検査で弾かれます）。

## 構成

```
air/workload.yaml          # AI Runtime の run（環境 v6 を明示、A10）。STAGE=register で UC 登録
air/infer.py               # 重みの取得、スモークテスト、ベンチマーク、PyFunc の検査と登録
air/bench_endpoint.yaml/py # エンドポイントのテストとベンチマーク（クライアント側）
common/moshi_common.py     # 推論ループ（MoshiEngine）、音声の入出力、テストデータ、チェックポイントのキー名の修正
serving/moshi_pyfunc.py    # Model Serving 用の PyFunc
serving/create_endpoint.py # エンドポイントの作成と READY 待ち
serving/cleanup.py         # エンドポイントの削除
results/                   # 実測値（ai_runtime / serving / benchmark_* / live_selfcheck）
live/                      # ライブ会話: setup.sh / fixkeys.py / start_server.sh（GPU ノード）、selfcheck/（遅延の測定）
docs/                      # 検証レポートと Zenn 記事の下書き（zenn_article.md、zenn_article_live.md）
```

## 追加インストール

AI 環境 v6 に同梱の torch 2.11.0+cu130 などはそのまま使い、次の 2 つだけを追加しました。

| パッケージ | 理由 |
|---|---|
| `moshi==0.2.2`（`--no-deps`） | 推論エンジン本体。Model Card が `moshi<=0.2.2` を指定。宣言されている依存の版指定（`torch<2.7`、`huggingface-hub<0.29` など）は使わずに入れた |
| `bitsandbytes==0.51.0` | moshi 0.2.2 は linear 層を呼ぶたびに `import bitsandbytes` する（量子化していない重みでも必要）。torch は constraints で同梱版に固定 |

Model Serving 用の登録 run（AI 環境 v5、torch 2.9.0+cu129）では、上の 2 つに加えて `mlflow>=3.12,<3.14`、`databricks-sdk>=0.102.0` を入れています（v5 の MLflow が古いため）。

## ハマりどころ

- **チェックポイントのキー名**: rev `6a1dccb7` の `model.safetensors` は、166 個のテンソル名が `gating.linear_in_weight` のような形で、moshi（0.2.0〜0.2.12）が期待する `gating.linear_in.weight` と合わず、strict な読み込みで失敗します。名前を置き換えると、LLM-jp-Moshi-v1 の重みと名前・shape が完全に一致します。新旧の名前は同じ長さなので、`common/moshi_common.py` の `fix_checkpoint_keys()` で safetensors のヘッダーだけを書き換えています（データはそのまま）。
- **bitsandbytes**: 上記のとおり、量子化しない場合でも必要です。
- **topic-prompted 版**は公式の `moshi.server` では動かず、llm-jp/llm-jp-moshi の独自サーバーが必要です（今回は未検証）。

## ライセンス

- モデル: Apache-2.0（[Model Card](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base)）。開発元は、なりすましや詐欺などの悪意ある目的での使用を意図していないと明記しています。
- テスト音声: FLEURS（google/fleurs、CC-BY-4.0）。音声ファイルはリポジトリに含めていません。
- このリポジトリのコード: 検証用のサンプルです。
