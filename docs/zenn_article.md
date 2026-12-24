---
title: "日本語の音声対話モデルLLM-jp-Moshi-v1.1をDatabricksのA10で実時間で動かした"
emoji: "🧪"
type: "tech"
topics: ["databricks", "moshi", "speech", "japanese", "llmjp"]
published: false
---

:::message
個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。
:::

## はじめに

2026 年 12 月 22 日に、国立情報学研究所（NII）の LLM-jp が、日本語の音声対話モデル [LLM-jp-Moshi-v1.1](https://llmc.nii.ac.jp/topics/20261222/) を公開しました。相手の話を聞きながら自分も話せる **full-duplex** のモデルで、相づちを打ったり、話の途中で割り込んだりできるのが特徴です。

受付や接客の音声エージェントを考えると、「相手が話し終わるのを待ってから答える」方式では、どうしても会話がぎこちなくなります。聞きながら話すモデルが日本語で手元の GPU で動くなら、試してみる価値は大きいと考えました。そこで、Databricks の AI Runtime（サーバーレス GPU）と Model Serving で動かし、A10 1 枚で実時間に間に合うかを測りました。

この記事でわかること:

- AI Runtime の A10 1 枚で、Kyutai の `moshi` パッケージを使って LLM-jp-Moshi-v1.1 を動かす手順
- 80 ms ごとの処理時間と、1 枚の GPU で同時に何セッションまで実時間で回せるか
- Model Serving の PyFunc にして、音声を送ると応答の音声とテキストが返る REST API にする方法
- 動かすまでに必要だった 2 つの回避策（チェックポイントのキー名、bitsandbytes）

## モデルの概要

[Model Card](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base) と公式発表の内容です。

- **ベース**: Kyutai の [Moshi](https://github.com/kyutai-labs/moshi)（7.7B）。音声は Mimi という codec で 12.5 Hz（80 ms ごと）の token にします。Moshi は 1 フレームごとに、相手の音声を受け取りながら、自分のテキスト token（inner monologue と呼ばれる「心の中の発話」）と音声の token を 1 つずつ出します
- **学習**: v1 と同じ J-CHAT の事前学習 checkpoint から、LLM-jp が独自に作った日本語の合成対話コーパス（15 話題、93,679 対話、約 4,000 時間）と、Zoom で収録した実対話の LLM-jp-Zoom1 を混ぜて 2 epoch 追加学習しています
- **2 つのモデル**: 今回動かした `base` と、対話の冒頭に話題を指定できる `topic-prompted` があります。`topic-prompted` は LLM-jp の独自の推論サーバーが必要なので、今回は `base` だけを試しました
- **ライセンス**: Apache-2.0。開発元は試作段階であることと、なりすましや詐欺などへの使用を意図していないことを明記しています

評価は、クラウドソーシングで集めた日本語話者が 2 つのモデルと実際に話し、良いほうを選ぶ「Spoken Dialogue Arena」で行われています。話題への追従は v1 より改善したとのことですが、各対戦の票は 10〜14 票と少なく、開発元も解釈に注意を促しています。第三者の評価は執筆時点で確認できていません。

## 検証環境

| 項目 | 値 |
|---|---|
| 日付 | 2026-12-23 |
| GPU | AI Runtime の `GPU_1xA10`（NVIDIA A10G 24GB） |
| 環境 | Databricks AI 環境 v6（`databricks_ai_v6`） |
| torch | 2.11.0+cu130（環境に同梱のまま） |
| 推論 | `moshi` 0.2.2（Model Card の指定） |
| モデル | `llm-jp/llm-jp-moshi-v1.1-base`（revision `6a1dccb7`、BF16 約 15.4GB） |
| テスト音声 | FLEURS の日本語 test、先頭 16 発話（計 208 秒、CC-BY-4.0） |

追加したパッケージは `moshi` と `bitsandbytes` の 2 つだけです。AI 環境 v6 には torch・CUDA・safetensors・sentencepiece・einops が最初から入っているので、GPU まわりの準備はいりません。

`moshi` 0.2.2 は依存関係に `torch<2.7` を宣言していますが、推論のコードは torch 2.11 でも問題なく動きました。そこで `--no-deps` で入れ、同梱の torch を入れ替えないようにしています。

```bash
pip install -q --no-deps "moshi==0.2.2"
# moshi 0.2.2 は linear 層を呼ぶたびに bitsandbytes を import する（量子化しない場合も必要）
pip install -q -c /tmp/keep.txt bitsandbytes   # keep.txt に同梱の torch の版を書いて固定
```

## AI Runtime で動かす

### 入出力をどう定義するか

full-duplex のモデルは、本来はマイクの音声を流し続けて使います。今回は検証しやすいように、**ユーザーの発話 wav の後ろに 4 秒の無音を足し、それを 80 ms ずつ Moshi に流す**という形にしました。ユーザーが話している間の相づちと、話し終わったあとの応答が、1 本の音声として返ってきます。処理の中身はライブの対話と同じです。

推論のループは、`moshi` に入っている `run_inference.py` とほぼ同じです。

```python
from moshi.models import LMGen, loaders

info = loaders.CheckpointInfo.from_hf_repo(
    "llm-jp/llm-jp-moshi-v1.1-base",
    moshi_weights=f"{d}/model.safetensors", mimi_weights=f"{d}/tokenizer-e351c8d8-checkpoint125.safetensors",
    tokenizer=f"{d}/tokenizer_spm_32k_3.model", config_path=f"{d}/config.json")
mimi = info.get_mimi(device="cuda")
lm = info.get_moshi(device="cuda", dtype=torch.bfloat16)
lm_gen = LMGen(lm, **info.lm_gen_config)
tok = info.get_text_tokenizer()

with torch.no_grad(), mimi.streaming(1), lm_gen.streaming(1):
    for chunk in pcm.split(1920, dim=2):          # 24 kHz で 80 ms ずつ
        codes = mimi.encode(chunk)                  # ユーザーの音声を token に
        tokens = lm_gen.step(codes)                 # 1 フレーム分を生成（最初の数フレームは None）
        if tokens is None:
            continue
        out_audio.append(mimi.decode(tokens[:, 1:]))   # Moshi の音声
        text_id = tokens[0, 0, 0].item()               # Moshi のテキスト token
        if text_id not in (0, 3):                      # パディングの token を除く
            text.append(tok.id_to_piece(text_id).replace("▁", " "))
```

`databricks air run` に渡す YAML の要点です。`environment.version` を明示しないと Standard 環境になるので、必ず書きます。

```yaml
compute:
  num_accelerators: 1
  accelerator_type: GPU_1xA10
environment:
  version: databricks_ai_v6
command: |
  pip install -q --no-deps "moshi==0.2.2"
  pip install -q -c /tmp/keep.txt bitsandbytes
  python "$CODE_SOURCE_PATH/air/infer.py"
```

### 結果

用意した 6 つのテスト（ほかに参考として 2 つ）がすべて通りました。

まず速度です。80 ms 分の音声を処理するのにかかった時間は、平均 **55.1 ms** でした。実時間で会話するには 80 ms 以内に終わる必要があるので、A10 1 枚で 1.45 倍の余裕があります。15.4GB の重みのロードは 3.7 秒、最初の推論（CUDA graphs の準備を含む）は 24.6 秒でした。

応答の中身も見てみます。FLEURS は読み上げ音声なので、会話としては不自然な入力ですが、それでも Moshi は会話を始めようとします。

```text
ユーザー（読み上げ）: 技術決定論のほとんどの解釈は、2つの一般論を共有しています。…
Moshi のテキスト  : こんにちは何か気になっている家電はありますか?はいへえはいなるほど
                    そこまで意識されているんですねさっき技術の発展以外に
```

ユーザーが話し始めると、Moshi はまず「こんにちは」と挨拶し、学習に使われた 15 話題（家電、節約、ネットショッピングなど）のどれかについて質問します。ユーザーが話している間は「はい」「へえ」と相づちを打ち、内容の一部を拾って返します（「さっき技術の発展以外に」）。合成対話コーパスの「相手に質問しながら雑談する」スタイルがよく出ていて、意外なほど会話らしく聞こえました。

生成した音声が本当にテキストのとおりに話しているかも確かめました。Whisper large-v3-turbo で応答の音声を書き起こし、Moshi のテキストと比べると、文字の違いは 5〜21% でした。違いは「普段の生活」が「子どもの清潔」と聞こえるような部分で、話している内容自体はテキストとほぼ一致しています。

ほかに気づいたことです。

- 同じ seed なら、同じ入力に対して同じ応答が返ります（state の reset が効いていることの確認）
- 95 秒の長い入力でも最後まで動きますが、後半は「はいはいはい…」という相づちが長く続きました
- 英語の発話を入れると、日本語で話しかけてはきますが、相手が話し終わったあとは黙ってしまいました。日本語専用と考えたほうがよさそうです

### 1 枚の GPU で何セッション回せるか

Moshi は、複数のセッションを 1 つのバッチにまとめて同時に処理できます。同じ 16 発話を使い、同時に処理するセッション数を変えて測りました。RTFx は「処理した音声の長さ ÷ 経過時間」です。

| 同時に処理するセッション数 | RTFx | 80 ms あたりの処理時間 | 各セッションが実時間 |
|---|---|---|---|
| 1 | 1.41 | 56.2 ms | ○ |
| 2 | 2.35 | 57.2 ms | ○ |
| 4 | 4.12 | 64.7 ms | ○ |
| 8 | — | GPU メモリに収まらない | × |

A10G 1 枚で、**4 セッションまでは、どのセッションも実時間で会話できる速さ**でした。セッションを増やしても 1 フレームの処理時間はあまり増えないので、GPU に余裕がある限り、まとめて処理するほど効率が上がります。8 セッションは、セッションごとの状態（KV cache など）を A10G の 24GB に確保しきれませんでした。

## Model Serving にデプロイする

次に、REST で呼べるエンドポイントにしました。MLflow の PyFunc（custom model）として、base64 の音声を受け取り、応答の音声（24 kHz の WAV）とテキストを返す形にします。

```python
class MoshiPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import moshi_common as C
        self.C = C
        self.engine = C.MoshiEngine(context.artifacts["model_dir"])   # 上のループをまとめたクラス
        # load_context には時間の上限があるので、CUDA graphs の準備（約 25 秒）は裏で済ませる
        self.ready = threading.Event()
        threading.Thread(target=self._warm, daemon=True).start()

    def predict(self, context, model_input, params=None):
        # audio_b64 を読み、24 kHz にして engine.respond() に渡す。
        # 応答の音声を base64 の WAV に、テキストと処理時間と一緒に返す
        ...
```

登録は AI Runtime の run の中で行います。この run では Databricks AI 環境 v5 を使いました（torch 2.9.0+cu129。`moshi` 0.2.2 はこちらでもそのまま動きます）。まず PyFunc をローカルに保存し、**別のプロセスで読み込んで 1 発話を処理できることを確かめてから** Unity Catalog に登録しています。`env_pack` を指定すると、この run の Python 環境がそのままエンドポイントに持ち込まれます。

```python
from mlflow.utils.env_pack import EnvPackConfig

info = mlflow.pyfunc.log_model(
    name="llm_jp_moshi_v1_1", python_model=MoshiPyfunc(),
    artifacts={"model_dir": model_dir},                       # 重み・Mimi・tokenizer・config
    code_paths=["serving/moshi_pyfunc.py", "common/moshi_common.py"], signature=sig)
mlflow.register_model(info.model_uri, "<catalog>.<schema>.llm_jp_moshi_v1_1",
                      env_pack=EnvPackConfig(name="databricks_model_serving", install_dependencies=False))
```

signature は、`audio_b64` だけを必須にして、ほかの項目（無音の長さ、seed、音声を返すか）は任意にしました。`infer_signature` に任せるとすべての列が必須になり、項目を省いたリクエストが弾かれます。

```python
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema

sig = ModelSignature(inputs=Schema([
    ColSpec("string", "audio_b64"),
    ColSpec("double", "pad_silence_sec", required=False),
    ColSpec("long", "seed", required=False),
    ColSpec("boolean", "return_audio", required=False)]), outputs=...)
```

エンドポイントは `GPU_MEDIUM`（A10G）で作り、scale-to-zero を有効にしました。作成から READY まで約 12 分でした。呼び出しは `dataframe_records` 形式です。

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"audio_b64": "'"$(base64 -i ja.wav)"'", "pad_silence_sec": 4.0}]}' \
  https://<workspace>/serving-endpoints/<endpoint>/invocations
```

### 結果

用意した 5 つのテスト（ほかに参考として 1 つ）がすべて通りました。エンドポイントの中でも 80 ms あたりの処理時間は **55.8 ms** で、AI Runtime（55.1 ms）とほぼ同じです。日本語の発話に対しては、AI Runtime と同じように挨拶と話題の質問から入り、相づちを打ちながら応答しました。

```text
Moshi のテキスト（エンドポイント）: こんにちは普段お出かけはどれくらいしますか?うんうんお出かけは
                                   結構いろんなことされるんですねちなみになんかおすすめ
```

`return_audio: false` を付けるとテキストだけが返り、音声として読めないデータを送ると `error` 欄にエラーが返ることも確かめました。

速度は、AI Runtime と同じ 16 発話を 1 リクエスト 1 発話で送って測りました。遅延は、発話（平均 13 秒）と無音 4 秒をすべて処理し終えて応答が返るまでの時間です。

| 並列度 | RTFx | 遅延 p50 / p95 |
|---|---|---|
| 1 | 1.42 | 11.5 秒 / 16.0 秒 |
| 4 | 1.43 | 42.9 秒 / 57.3 秒 |

並列度を上げても RTFx が変わらないのは、1 つの replica がセッションを 1 つずつ処理しているためです。並列度 16 では待ち行列が長くなり、遅延の p95 が 3 分を超えました。同時に多くのセッションを扱うなら、AI Runtime で確かめたように 1 つの GPU でセッションをまとめて処理する（4 セッションまで実時間）か、replica を増やす設計になります。

## ハマりどころと回避策

- **チェックポイントのキー名が `moshi` と合わない**: 公開されている `model.safetensors`（revision `6a1dccb7`）は、166 個のテンソルの名前が `gating.linear_in_weight` のような形です。`moshi` 0.2.x が期待する名前は `gating.linear_in.weight` で、`moshi` の loader（`moshi.server` と同じ読み込み方）では名前の不一致でエラーになりました。名前を置き換えると、v1 の重みと名前・形状が完全に一致します。新旧の名前は同じ文字数なので、safetensors のヘッダー（ファイル先頭の JSON）だけを書き換えれば済みます。テンソルのデータには触れないので、15GB のファイルでも一瞬です。

```python
import json, re, struct

def fix_checkpoint_keys(path):
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]          # ヘッダーの長さ
        header = json.loads(f.read(n))
        def remap(k):
            k = re.sub(r"\.gating\.(\d+\.)?linear_(in|out)_weight$",
                       lambda m: f".gating.{m.group(1) or ''}linear_{m.group(2)}.weight", k)
            return re.sub(r"\.self_attn\.out_proj_weight$", ".self_attn.out_proj.weight", k)
        b = json.dumps({remap(k): v for k, v in header.items()}, separators=(",", ":")).encode()
        f.seek(8)
        f.write(b + b" " * (n - len(b)))               # 同じ長さに空白で埋める
```

- **量子化しなくても bitsandbytes が必要**: `moshi` 0.2.2 は linear 層を呼ぶたびに `import bitsandbytes` します。AI 環境 v6 には入っていないので追加しました。
- **pandas の `read_json` で数値の型が変わる**: 登録前の検査で、`2.0` を入れたリクエストを JSON に保存して `pd.read_json` で読み戻したところ、整数（int64）になり、signature の double と合わずに弾かれました。実際のリクエストと同じように、JSON の records から `pd.DataFrame` を作れば問題ありません。同じ理由で、クライアントからは `pad_silence_sec` を `4.0` のように小数で送るのが安全です。
- **load_context は短く**: 最初の推論（CUDA graphs の準備）に約 25 秒かかります。`load_context` の中で同期的に待たず、別スレッドで warm-up して、最初のリクエストはそれを待つ形にしました。

## 計測結果のまとめ

| 項目 | 値 | 条件 |
|---|---|---|
| 80 ms あたりの処理時間 | 55.1 ms | AI Runtime、A10G、1 セッション |
| 実時間に対する速さ | 1.45 倍（RTF 0.69） | 同上 |
| 同時に実時間で処理できるセッション数 | 4 | A10G 24GB（4 セッションで 64.7 ms） |
| RTFx | 1.41 / 2.35 / 4.12 | 同時に 1 / 2 / 4 セッション、16 発話 |
| ロード / 最初の推論 | 3.7 秒 / 24.6 秒 | ローカルディスクから。CUDA graphs の準備を含む |
| GPU メモリ | 16.2 GiB / 20.9 GiB | 1 / 4 セッション（torch の確保量） |
| エンドポイントの処理時間 | 55.8 ms | Model Serving `GPU_MEDIUM`（A10G） |
| エンドポイントの遅延 | p50 11.5 秒 | 1 リクエスト 1 発話（音声は平均 17 秒）、並列度 1 |
| 音声とテキストの一致 | 文字の違い 5〜21% | Whisper large-v3-turbo で書き起こし、3 発話 |

測定はすべて 1 回ずつです。

## まとめ

LLM-jp-Moshi-v1.1 は、A10 1 枚で実時間の 1.45 倍の速さで動き、4 セッションまでなら同時に処理しても実時間に間に合いました。日本語で相づちを打ちながら話題を振ってくる様子は、合成対話コーパスで鍛えた成果がよく表れていて、音声エージェントの研究や試作の出発点として十分に面白いモデルです。Model Serving の PyFunc にすれば、音声を送って応答を受け取る REST API としても使えます。

一方で、今回の入力は読み上げ音声で、会話としての質は測っていません。どの入力にも 15 話題のどれかで話しかけるので、業務の会話に使うには自社のデータでの追加学習が前提になりそうです。

今後の TODO:

- 実際の会話音声（相手が質問する、話題を指定する）での応答の質を確かめる
- 話題を指定できる `topic-prompted` 版を、LLM-jp の推論サーバーで動かす
- WebSocket でマイクの音声を流し続ける、本来の full-duplex の形でも提供してみたい
- H100 で同時に処理できるセッション数を測る
