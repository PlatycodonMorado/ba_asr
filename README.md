# ゲーム用語に強い日本語音声認識（`ba_asr`）

ゲームの通話を議事録にするとき、キャラクター名や略称、戦術用語が、音の似た一般の言葉に置き換わることがあります。そこで、ゲーム用語を含む文を合成音声で用意し、一般の日本語の公開音声と合わせて音声認識モデルを追加学習しました。ゲームの録音は学習に使っていません。

**実験結果を知りたい方**は[図入りの実験記録](https://platycodonmorado.github.io/ba_asr/)と[論文形式の本文](docs/domain_adaptation_report.md)をご覧ください。Cohere Transcribe 2（2B）に、元の重みを固定したまま小さな行列だけを追加学習する LoRA を使い、認識時にはゲーム用語を含む候補に加点しました（contextual biasing）。

**コードを試したい方**は、Cohere Transcribe 2 の[実行環境と入力ファイル](#実行環境と入力ファイル)をご覧ください。学習済みの重みがあれば[認識と採点](#認識と採点)から始められます。旧版の Whisper large-v3 は第5節で説明します。

---

## 1. 採用したモデルと結果

筆者の録音 464 本（正解 17,521 文字、用語 761 回）での結果です。モデルや設定の選択にも同じ 464 本を使っています。

| モデル | CER | 用語の再現率 | 適合率 | 誤検出 | 一般の音声 CER（FLEURS 650 本） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper large-v3（追加学習なし） | 32.25% | 38.4% | 96.1% | 12 回 | 4.44% ※ |
| Whisper 12/28版（合成音声で学習）＋ biasing 強さ 2 | 20.26% | 73.6% | 91.7% | 51 回 | 8.17% |
| Cohere Transcribe 2 2B（追加学習なし） | 22.96% | 46.5% | 97.5% | 9 回 | 2.27% |
| **Cohere 条件10 ＋ biasing 強さ 5** | **11.31%** | **85.0%** | **93.0%** | **49 回** | **2.26%** |
| **Cohere 条件19 ＋ biasing 強さ 5** | **11.52%** | **85.8%** | **92.4%** | **54 回** | **2.44%** |

認識の途中で残す候補の数（ビーム幅）はすべて 3 です。一般の音声の列では、※の値だけは CTranslate2、ほかは Transformers で測りました。

- **CER**：文字誤り率です。（置換＋脱落＋挿入）÷ 正解の文字数で、低いほど正確です。
- **用語の再現率**：正解に出てくる用語 761 回のうち、対応する位置に同じ読みで出た回数の割合です。
- **適合率**：正しく出た用語の回数 ÷（正しく出た用語の回数＋誤検出の回数）です。
- **誤検出**：認識結果に出た用語のうち、正解の用語と対応しなかった回数です。

用語の採点対象は学習した513語です。加点に使う650語のうち、学習していない名字137語は再現率の計算から除きました。

追加実験では、条件10で使った合成音声10,082本のうち4,848本に雑音や残響を加えて学習しました。contextual biasing の強さ 5、ビーム幅 3 で CER は 10.79%、再現率は 86.5%、適合率は 92.5%、誤検出は 53 回でした。[論文形式の本文](docs/domain_adaptation_report.md)の11.1節には、加点なしで測定環境をそろえた比較と、一般の音声での結果も載せています。

### 条件10と条件19

どちらも、用語を含む合成音声 10,082 本と、一般の人が文を読み上げた FLEURS 日本語 1,589 本で学習しました。ステップ 600 のチェックポイントを使います。

| | 条件10 | 条件19 |
| --- | --- | --- |
| 学習の方法 | 合成音声と FLEURS を混ぜ、エンコーダーとデコーダーを同時に学習 | 合成音声では両方、FLEURS ではエンコーダーだけを、交互に学習 |
| 強さ5での違い | 文字の誤りと用語の誤検出が少なく、一般の音声でも CER が低い | 用語の見落としが少ない |

24条件それぞれで加点なしの CER が最も低い時点を比べ、上位2条件を選びました。LoRA は r=32、alpha=16、学習率 1e-4、バッチ 16 で、Embedding と出力層は凍結しています。

### contextual biasing：強さ 5

用語 650 語の一覧を使い、ビームサーチの途中で、用語につながる候補のスコアに加点します。追加の学習も、2 回目の認識も要りません。

| 強さ | 条件10 CER | 再現率 | 適合率 | 誤検出 | 条件19 CER | 再現率 | 適合率 | 誤検出 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0（なし） | 11.81% | 74.0% | 95.9% | 24 回 | 12.03% | 73.7% | 95.6% | 26 回 |
| 2 | 11.34% | 80.2% | 95.0% | 32 回 | 11.33% | 81.6% | 95.7% | 28 回 |
| **5** | **11.31%** | **85.0%** | **93.0%** | **49 回** | **11.52%** | **85.8%** | **92.4%** | **54 回** |
| 8 | 24.69% | 85.8% | 46.9% | 739 回 | 28.95% | 85.8% | 43.3% | 855 回 |

強さ 5 で、目標としていた再現率 85% に届きました。強さ 8 では誤検出が急増します。

### ビーム幅：3

条件10、強さ 5 で、幅を 1 から 10 まで変えて測りました。時間は、Colab の L4 で 464 本を認識した合計です。

| ビーム幅 | CER | 再現率 | 適合率 | 誤検出 | 時間 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.19% | 76.7% | 94.2% | 36 回 | 81 秒 |
| **3** | **11.33%** | **85.3%** | **93.0%** | **49 回** | **91 秒** |
| 7 | 10.87% | 86.6% | 92.8% | 51 回 | 98 秒 |
| 10 | 10.72% | 87.6% | 92.5% | 54 回 | 104 秒 |

幅3から7に広げると CER は0.46ポイント下がり、処理時間は7秒延びました。運用には幅3を選びました。幅5と6では、同じ語句を繰り返す出力が1本ありました。条件10、強さ5、幅3での CER は、強さを変えた実験で11.31%、ビーム幅を変えた実験で11.33%でした。条件19には幅3を使いました。

---

## 2. このリポジトリで動かせるもの

現行版の [`scripts/`](scripts/) には、学習文の作成から Cohere Transcribe 2 の追加学習、認識、採点までを担う6本のプログラムがあります。

| 順番 | プログラム | 入力 | 出力 |
| --- | --- | --- | --- |
| 1 | [sentences.py](scripts/sentences.py) | 用語辞書、文の型 | 学習文と話し方を記録した `sentences.jsonl` |
| 2 | [synthesize.py](scripts/synthesize.py) | 学習文、声質の設定、合成モデル、参照用の合成音声 | 音声ファイルと目録 `audio.jsonl` |
| 3 | [quality.py](scripts/quality.py) | 音声の目録、音素認識モデル | 検査結果と学習に使う音声の目録 `selected.jsonl` |
| 4 | [train.py](scripts/train.py) | ベースモデル、合成音声と FLEURS の目録 | 学習した LoRA の重み `step-*.pt` |
| 5 | [recognize.py](scripts/recognize.py) | ベースモデル、LoRA の重み、用語辞書、評価用音声の目録 | 発話ごとの認識結果 `predictions.jsonl` |
| 6 | [score.py](scripts/score.py) | 用語辞書、正解文、認識結果 | 文字誤り率と用語の認識成績（標準出力） |

旧版の [`legacy/whisper_v1/`](legacy/whisper_v1/) には、Whisper large-v3 の学習・変換・評価に使ったコード、サンプル用語、ノートブック、テストがあります。[設計と実験の経緯](docs/pipeline_architecture.md)も公開しています。

---

## 3. ディレクトリ構成

```text
ba_asr/
├── README.md                          # 本ファイル（概要・定量成果・使い方）
├── LICENSE                            # MIT License
├── .github/workflows/ci.yml           # py_compile + pytest の軽量 CI（torch 不要）
├── .gitignore                         # 音声・モデル重み・キャッシュ・秘密情報を厳格に除外
├── scripts/                           # 現行版（Cohere Transcribe 2）
│   ├── sentences.py                   # 学習文を作り、話し方を割り当てる
│   ├── synthesize.py                  # Irodori-TTS で音声を合成する
│   ├── quality.py                     # 音素の挿入・脱落と高音を検査し、必要に応じて再合成する
│   ├── train.py                       # 条件10・19で LoRA を学習する
│   ├── recognize.py                   # 用語に加点しながら音声を認識する
│   └── score.py                       # 文字誤り率、用語の再現率・適合率と誤検出を集計する
├── legacy/whisper_v1/                 # 旧版（Whisper large-v3）
│   ├── requirements.txt                   # 学習・量子化変換・推論評価の依存パッケージ
│   ├── colab_runner.ipynb                 # Google Colab で学習から変換までを実行するノートブック
│   ├── run_example.sh                     # 公開サンプル語彙による最小実行デモ
│   ├── configs/
│   │   └── norm_replacements.json         # 日本語CER・用語評価用の表記ゆれ正規化ルール
│   ├── examples/                          # 公開用サンプル語彙・テンプレート（架空用語）
│   │   ├── prompts/
│   │   └── terms/example_terms.json
│   ├── scripts/
│   │   ├── generate_sentences_lp_v3.py    # 線形計画法で各用語の出現回数をそろえて文を生成
│   │   ├── template_loader.py             # YAMLテンプレート展開・バリデーション
│   │   ├── normalize_reading_v2.py        # 文を一度走査し、ゲーム用語だけを読みに変換
│   │   ├── synthesize_v3.py               # Irodori-TTS 合成ラッパー
│   │   ├── prepare_colab_bundle.py        # 重複除去・Group Split・16kHz FLACバンドル作成
│   │   ├── prepare_fast_whisper_synth.py  # 早口と囁き声を追加合成し、長さを検査
│   │   ├── train_colab_lora.py            # Encoder凍結＋Decoder限定LoRA＋fast_quiet拡張学習
│   │   ├── train_utils.py                 # torch非依存のコレータ（SOT二重付与修正）・語尾減衰拡張 TailFadeAugment
│   │   ├── merge_and_convert_ct2.py       # LoRAマージ＆CTranslate2(int8_float16)量子化変換
│   │   ├── eval_real_ct2.py               # faster-whisper逐次推論・RTF計測・hotwords評価
│   │   └── eval_labeled_compare.py        # タグ別CER・最長一致用語評価・Bootstrap＆符号検定
│   └── tests/
│       ├── test_core.py                   # 正規化・CER・用語評価・符号検定・コレータ・語尾減衰
│       └── test_*.py                      # 生成・合成・分割・学習・変換・評価・Colab とシェルの回帰テスト
├── reports/                           # 集計統計のみの公開版（書き起こし本文は非公開）
│   ├── stage1_stage2_report.md        # stage1・stage2 を含む 5 モデル比較
│   ├── three_way_comparison_report.md # Base vs 旧モデル vs 新モデル 3者比較
│   ├── real63_labeled_prev_vs_curr.md # 実録音63件 正解ラベル付き統計検定レポート
│   └── step2_zero_retrain_report.md   # 再学習せずに用語を指定（hotwords 18語 vs 60語）検証レポート
└── docs/
    ├── index.html                     # 全実験の記録のページ（GitHub Pages 用）
    ├── domain_adaptation_report.md    # 上のページの元の本文（論文形式）
    ├── figures/                       # 上のページの図
    ├── pipeline_architecture.md       # 学習手順の変更点と録音の音量・話し方の比較
    └── future_roadmap.md              # 通話ごとの用語選びと読みを使った誤変換の修正案
```

---

## 4. Cohere Transcribe 2 の実行手順

リポジトリのルートで実行します。以下は条件10の例です。入力ファイルとモデルは手元で用意し、例に合わせて配置するか、コマンド中のパスを変更してください。

### 実行環境と入力ファイル

合成・検査・学習・認識には CUDA 対応の GPU を使います。合成・学習・認識には bfloat16 への対応も必要です。Cohere Transcribe 2（2B）のモデルとプロセッサーは `models/cohere/` に保存しておきます。

- **学習・認識**には Python 3.11.14、PyTorch と torchaudio 2.11.0（CUDA 13.0）、Transformers 5.27.1、PEFT 0.19.1、Accelerate 1.16.0 を使う構成です。ほかのパッケージのバージョンは [train.py](scripts/train.py) の冒頭にあります。
- **文生成・合成・検査**には NumPy、SciPy（`scipy.optimize.milp`）、SoundFile を使います。合成環境では `irodori_tts.inference_runtime` を読み込めるようにし、音声コーデック `Aratako/Semantic-DACVAE-Japanese-32dim` を用意します。
- **検査・採点**には pyopenjtalk と Open JTalk の辞書を使います。採点時の組み合わせは pyopenjtalk 0.4.1 と `open_jtalk_dic_utf_8-1.11` です。

`data/` と `models/` は手元の入力を置く場所です。設定は UTF-8 の JSON、目録は1行に1件の JSON を書く JSONL 形式です。各スクリプトに `--help` を付けると、入力項目を確認できます。

学習と認識に使う音声は16 kHz、モノラル、1本30秒以内です。目録の `audio` には目録からの相対パス、`id` には目録内で重複しない文字列を指定します。

| 用意するファイル | 内容 |
| --- | --- |
| `data/lexicon.json` | `terms` に用語を並べ、各語に表記 `surface`、資料の読み `reading`、合成・採点用の読み `kana`、分類を表す1文字 `group` を指定します。認識用に、一般語と重なる読みの配列 `common_readings` も用意します。評価用の正解文を使わずにこの配列を作ります。 |
| `data/templates.json` | 文の型 `templates`、分類の順序 `group_order`、交換法を使う分類 `large_groups`、展開後の既存候補数 `old_count` を指定します。各型に `root`、`purpose`、`form`、`groups` を指定し、用語の枠を1つか2つ設けます。既存の原型は2,011種類以上用意します。 |
| `data/voices.json` | 30種類の声質、感情ごとの指示文と記号、話速の倍率、囁き声の指定をまとめます。 |
| `data/fleurs.jsonl` | FLEURS 日本語の学習用音声1,589本を、各行に `id`、`audio`、`text` を書いて並べます。 |

認識では辞書の全語を加点に使います。加点だけに使う語には `"score": false` を付けます。文生成と採点には残りの語を使い、文生成には異なる513語が必要です。

### 学習用の文と音声を作る

各用語を32種類の文型に割り当て、合計10,082文を作ります。1語あたりの内訳は通常23回、早口5回、さらに速い発話1回、囁き声3回です。合成には Irodori-TTS の v2 VoiceDesign と v3 base の重み、囁き声の参照用に切り出した合成音声を使います。

`work/` 以下の出力名は新しいものを指定してください。文生成と合成では Python の最適化オプション `-O` を外します。

```bash
mkdir -p work
python3 scripts/sentences.py data/lexicon.json data/templates.json work/sentences.jsonl
python3 scripts/synthesize.py work/sentences.jsonl data/voices.json \
  models/vd.safetensors models/v3.safetensors work/synthetic \
  --reference data/whisper_reference.wav
```

次に、音素の挿入・脱落と高音を検査します。`models/phoneme-ctc/` には `prj-beatrice/japanese-hubert-base-phoneme-ctc` のモデルと `vocab.json` を置きます。

```bash
python3 scripts/quality.py work/synthetic/audio.jsonl models/phoneme-ctc work/checked
```

検査結果は `work/checked/inspection.jsonl`、学習に渡す目録は `work/checked/selected.jsonl` です。学習前に `selected.jsonl` の `flags` を確認してください。問題が残った行は元の音声を参照します。

再合成する場合は、検査コマンドの出力先を新しいディレクトリに替え、`--remake --vd models/vd.safetensors --v3 models/v3.safetensors` を付けます。再合成の候補に参照音声や秒数を指定した行があると、再合成を始める前に処理が止まります。検査を通った音声だけを差し替えます。新しい `selected.jsonl` を学習に使い、元の音声と再合成した音声の両方を残してください。

### 追加学習

合成音声10,082本と FLEURS 1,589本を使います。

```bash
python3 scripts/train.py models/cohere work/checked/selected.jsonl \
  data/fleurs.jsonl work/condition10 --condition 10
```

条件10では2種類の音声を混ぜてエンコーダーとデコーダーを学習します。条件19では合成音声で両方を、FLEURS でエンコーダーだけを更新します。条件19を試すときは、出力先を `work/condition19`、引数を `--condition 19` に替えます。

学習中は50ステップごとと最終ステップに重みを保存します。第1節の比較には各条件の `step-600.pt` を使いました。

### 認識と採点

認識にはモデル、学習済みの重み、用語辞書、音声の目録を使います。条件19で認識するときは重みを `work/condition19/step-600.pt` に替えます。`data/eval.jsonl` の各行に `id` と `audio` を書きます。認識時のビーム幅は3、用語への加点の強さは5です。

```bash
mkdir -p work
python3 scripts/recognize.py models/cohere work/condition10/step-600.pt \
  data/lexicon.json data/eval.jsonl work/predictions.jsonl
```

出力には新しいファイル名を指定します。結果は入力順に `id`、`text`、`limit_without_eos` を記録します。最後の値が `true` の場合は、終端記号が出る前に生成長の上限に達しています。

採点用の `data/reference.jsonl` には、音声と同じ `id` と正解文 `text` を1行ずつ書きます。正解と認識結果の `id` を全件そろえます。採点には、正解全体で少なくとも1回、対象の用語が登場するデータを使います。

```bash
python3 scripts/score.py data/lexicon.json data/reference.jsonl work/predictions.jsonl
```

文字誤り率、読みの再現率と適合率、表記が一致した回数、誤検出や検出漏れの回数をまとめて、標準出力に JSON で表示します。

---

## 5. Whisper large-v3 の実行手順（旧版）

### セットアップ
Python 3.11 または 3.12 を使用し、以下のコマンドはリポジトリのルートで実行します。
```bash
# 軽量テストのみ（GPU・torch 不要。追加依存が必要なテストはスキップ）
python3 -m pip install numpy pytest PyYAML scipy soundfile
python3 -m pytest -q

# パイプライン全体を使う場合は、先に環境に合う PyTorch を用意してください。
# Colab の PyTorch はプリインストール済みです。
python3 -m pip install -r legacy/whisper_v1/requirements.txt
```

### ① サンプル用語から文と音声を作り、学習用にまとめる
```bash
MIN_COUNT=1 LIMIT=20 SYNTH_LIMIT=5 bash legacy/whisper_v1/run_example.sh
```
Python の依存パッケージは上記の `legacy/whisper_v1/requirements.txt` を使います。合成まで行う場合は [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)、`uv`、対応する GPU が必要です。`IRODORI_TTS_DIR` の既定は `legacy/whisper_v1/Irodori-TTS` です。別の場所に導入した場合は `export IRODORI_TTS_DIR=/path/to/Irodori-TTS` を設定してください。ディレクトリがなければ文生成と読み変換で正常終了し、tar は作られません。

5 件の合成は動作確認用です。5 件がすべて別のグループなら、分割は train 4、valid 0、test 1 になります（句読点や空白だけが違う文は同じグループです）。学習には十分な件数を用意し、バンドル作成時に train・valid・test の各件数を確認してください。デモの既定の保存先は `legacy/whisper_v1/work/example/example_bundle.tar` です。合成は途中再開を有効にしているため、入力・設定・件数を変える場合は新しい `WORK_DIR` を指定してください。

### ② Google Colab での学習〜CTranslate2 変換
下のコマンドでは実音声の割合を12%に設定します。過去の実験とは次の点が違います。

- **stage1** では、学習データの 15% を実音声の FLEURS とし、合成音声も 2,000 件追加しています。
- [5 モデルの比較](reports/stage1_stage2_report.md)の「新パイプライン」は `--lora-r 8 --lora-alpha 16 --target-modules q_proj v_proj --aug-profile v1_default --real-speech-dataset google/fleurs --real-speech-config ja_jp --real-speech-ratio 0.25` に近い設定です。この実験の後、学習時に開始トークンが二重になる不具合を修正しました。
  この実験では25%を指定しましたが、同じ文の音声を 1 件だけ使うため FLEURS は 1,332 件しか採れず、実際の比率は約 16% でした。

Colab（L4 / A100 / T4）では、リポジトリの `legacy/whisper_v1/` から `scripts/` と `requirements.txt` を Drive の `MyDrive/ba_asr/code/` にコピーします。学習用の `colab_bundle.tar` を `MyDrive/ba_asr/` に置き、[`legacy/whisper_v1/colab_runner.ipynb`](legacy/whisper_v1/colab_runner.ipynb) を実行します。データや条件を変える際は `RUN_NAME` も変更してください。

コマンドで実行する場合は tar を `/content/dataset` に展開し、直下に `audio/` と `manifests/` がある状態から始めます。実音声を自動で取得するときに、外部のデータセットに付属するスクリプトが実行されることがあります。取得を行わない場合は `--real-speech-ratio 0` にするか、手元の `--real-speech-jsonl` と `--real-speech-audio-root` を指定できます。実際の取得元と件数は出力先の `run_config.json` で確認できます。
```bash
# Decoder の 6 種の線形層 (r=16) + fast_quiet 拡張 + 実音声 12% ミックス
python3 legacy/whisper_v1/scripts/train_colab_lora.py \
  --train-jsonl /content/dataset/manifests/train.jsonl \
  --valid-jsonl /content/dataset/manifests/valid.jsonl \
  --audio-root /content/dataset \
  --output-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --model-name openai/whisper-large-v3 \
  --model-dtype auto \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.1 \
  --target-modules q_proj k_proj v_proj out_proj fc1 fc2 \
  --aug-profile fast_quiet \
  --real-speech-ratio 0.12

# LoRA マージ & CTranslate2 変換。変換先には新しいディレクトリ名を指定する。
# --smoke-test-manifest 等がない場合の動作確認には 1.5 秒の無音を使う。
python3 legacy/whisper_v1/scripts/merge_and_convert_ct2.py \
  --base-model openai/whisper-large-v3 \
  --adapter-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --output-dir models/whisper_lora_ct2_int8_float16 \
  --quantization int8_float16
```

### ③ ローカル 8GB GPU での推論評価・統計検定
音声・正解ラベル・学習済みモデルは配布していません。自分で用意した評価用音声を `data/eval_recordings/` に置き、変換済みモデルを下記の場所に配置します。サンプルの用語辞書は動作確認用です。

```bash
# Base vs CT2 LoRA の逐次推論（VRAM節約のため1モデルずつロード→解放）
python3 legacy/whisper_v1/scripts/eval_real_ct2.py \
  --base-model large-v3 \
  --lora-model models/whisper_lora_ct2_int8_float16 \
  --recordings-dir data/eval_recordings \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --compute-type int8_float16 --run-name demo

# data/eval_labels.csv に filename,ref,tag の列を用意する。
# 正解が未設定なら outputs/eval_reports/demo_labels_template.csv を別名でコピーし、
# ref を埋めて tag 列を追加する。複数タグは CSV 内で "fast,quiet" のように囲む。
# 正解のない行は比較から外れる。認識結果は直前の推論の JSON から読み込む。
python3 legacy/whisper_v1/scripts/eval_labeled_compare.py \
  --labels data/eval_labels.csv \
  --summary-a outputs/eval_reports/demo_summary.json --field-a base --name-a Base \
  --summary-b outputs/eval_reports/demo_summary.json --field-b lora --name-b LoRA \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --replacements legacy/whisper_v1/configs/norm_replacements.json
```

**2つの集計の違い**

- 推論直後の簡易集計では空白と一部の句読点を除き、用語は発話ごとに同一語をまとめ、認識文に含まれるかで判定します。
- 正解を使った比較では文字種の統一（NFKC）・小文字化・記号除去・置換表を適用し、用語は長い語を優先して（最長一致）延べ回数を数えます。

同じ出力でも両者の CER や用語再現率が異なることがあります。`--hotwords` と `--initial-prompt` は両モデルに適用されます。条件を変えるときは `--run-name` も変えてください。

---

## 6. 詳細ドキュメント・評価レポート

- **実験の全記録**
  - [図入りのページ](https://platycodonmorado.github.io/ba_asr/)と、その元の本文 [docs/domain_adaptation_report.md](docs/domain_adaptation_report.md)：背景、目的、2026 年 12 月 30 日までに行ったすべての実験を、論文の形でまとめています。
- **設計・検証ドキュメント**
  - [docs/pipeline_architecture.md](docs/pipeline_architecture.md)：学習手順を変えた理由と、録音63本の音量や話し方を示します。
  - [docs/future_roadmap.md](docs/future_roadmap.md)：通話ごとに用語を選び、読みと文脈から誤変換を直す案です。
- **定量評価レポート**
  - [reports/stage1_stage2_report.md](reports/stage1_stage2_report.md)：stage1・stage2 を含む 5 モデルの比較、学習条件、および一般の日本語で精度が落ちたかを調べた検査の結果です。
  - [reports/three_way_comparison_report.md](reports/three_way_comparison_report.md)：Base、旧モデル、新モデルの 3 モデル比較レポートです。
  - [reports/real63_labeled_prev_vs_curr.md](reports/real63_labeled_prev_vs_curr.md)：実録音 63 件のラベル付きデータを用いた統計検定（タグ別 CER・最長一致用語再現率）の結果です。
  - [reports/step2_zero_retrain_report.md](reports/step2_zero_retrain_report.md)：再学習を行わない施策（`hotwords` 18 語と 60 語の比較）の統計検定結果です。

---

## 7. データ公開方針・ライセンス

以下のデータは公開していません。`.gitignore` には標準の保存先や出力名を登録しています。独自のファイル名や保存先は自動で除外できないため、公開前に内容を確認してください。評価の JSON、CSV、Markdown には発話ごとの書き起こしが含まれることがあります。推論条件のファイルにはプロンプトや用語リストも残るため、公開するときは集計値だけを別に取り出してください。
- 実録音音声・ボイスチャットログ・合成済み音声ファイル（`.wav`, `.flac` 等）
- 実録音の書き起こし本文・発話単位の出力（`reports/` は集計統計のみ）
- 学習済み LoRA 重み・Whisper と Cohere Transcribe 2 のモデル重み・CTranslate2 バイナリ
- 外部コーパス（ReazonSpeech / FLEURS 等）のダウンロードキャッシュ
- コミュニティ固有の非公開語彙・API キー・認証情報

Irodori-TTS による合成音声の生成では、実在の人物の声を参照しておらず、特定の人物の声質もまねていません（囁き声のうち 386 本は、合成音声 1 本を参照しています）。本リポジトリのコードは [MIT License](LICENSE) で公開しています。外部モデル・ライブラリ（OpenAI Whisper, Cohere Transcribe 2, Irodori-TTS, Hugging Face Transformers, PEFT, CTranslate2, faster-whisper）のライセンスは各公式リポジトリに従います。
