# ゲーム用語を音声認識モデルにどう学習させるか（`ba_asr`）

ゲームの通話で話し合った防衛編成を後から調べる場面を考える。例えば架空のキャラクター名「ナツノ」が「夏野」と書き起こされると、読みは合っていても名前で検索できない。本研究では、**通話を学習に使わず、1回の音声認識でキャラクター名や略称の読みをどこまで正しく捉えられるか**を調べた。

ゲーム用語513語を含む台本を合成音声で読み上げ、一般の日本語を人が読み上げた公開音声と合わせて追加学習した。認識中には登録語につながる候補に加点した。合成音声の一部に雑音や残響を加えて Cohere Transcribe 2 を学習させた結果、筆者の録音464本で、用語の再現率は追加学習前の46.5%から **86.5%（延べ761回中658回）** に上がった。文字誤り率は22.96%から10.79%に下がり、誤検出は9回から53回に増えた。

- **研究報告を読む**　[図入りのページ](https://platycodonmorado.github.io/ba_asr/) · [原稿](docs/domain_adaptation_report.md) · [第1章から読む](https://platycodonmorado.github.io/ba_asr/#c1) · [24条件の比較](https://platycodonmorado.github.io/ba_asr/#c11) · [雑音と残響の効果](https://platycodonmorado.github.io/ba_asr/#c13) · [全モデルの成績](https://platycodonmorado.github.io/ba_asr/#c14)
- **学習用データを作る**　[6本のプログラムと入出力](#2-プログラムの一覧と入出力) · [実行環境と入力ファイル](#実行環境と入力ファイル) · [追加学習](#追加学習)
- **評価する**　[手元の重みで音声を認識する](#認識と採点) · [認識済みの結果を採点する](#認識結果を採点する)
- **公開サンプルを試す**　[旧版の Whisper large-v3](#セットアップ)

現行版のコードは [`scripts/`](scripts/) にあります。学習済みの重み、実験に使った用語辞書や文の型、録音は配布していません。学習用の文を作るには学習対象の513語を登録した辞書が、モデルの追加学習には合成音声10,082本と公開音声1,589本が必要です。

## 1. モデルの選定と評価結果

### 評価対象と採点方法

評価用録音はすべて筆者1人の声である。初期の63本に台本の読み上げを168本、さらに233本加えた。最終的な464本の正解文は17,521文字で、用語337種類が延べ761回登場する。Cohere の学習条件と認識設定の選択にも同じ464本を用いた。

- **文字誤り率（CER）**　置換・脱落・挿入の合計を正解文の総文字数で割る。
- **用語の再現率**　正解文に用語が登場した回数のうち、対応する位置で読みが一致した割合。
- **誤検出**　認識結果から抽出した用語のうち、正解の用語と対応しなかった回数。
- **用語の適合率**　読みが一致した回数を、その回数と誤検出の回数の合計で割る。

採点の対象は学習文に使った513語である。認識時には名字など137語を加えた650語を登録した。冒頭の「ナツノ」と「夏野」の例は、読みの採点では正解となる。[読みの正解と表記の正解（第5章）](https://platycodonmorado.github.io/ba_asr/#c5)

### Whisper と Cohere Transcribe 2 の比較

すべてのモデルでビーム幅を3にそろえた。「強さ」は登録語への加点の強さで、0は加点なしを表す。右端の2列は一般の日本語の読み上げ音声での CER である。

| モデル | 強さ | CER | 再現率 | 適合率 | 誤検出 | FLEURS 650本 | JVS 1,399本 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper large-v3 追加学習なし | 0 | 32.25% | 38.4% | 96.1% | 12回 | 4.44% ※1 | 7.55% |
| Whisper 12月28日版 | 0 | 21.27% | 66.2% | 93.9% | 33回 | 8.03% | 9.39% |
| Whisper 12月28日版 | 2 | 20.26% | 73.6% | 91.7% | 51回 | 8.17% | 9.47% |
| Whisper 12月29日版A | 0 | 21.04% | 65.8% | 92.9% | 38回 | 4.12% | 7.42% |
| Whisper 12月29日版A | 2 | 20.94% | 73.2% | 90.6% | 58回 | 4.28% | 7.44% |
| Whisper 12月29日版B | 0 | 21.08% | 62.9% | 94.1% | 30回 | 4.47% ※1 | ※2 |
| Cohere 追加学習なし ※3 | 0 | 22.96% | 46.5% | 97.5% | 9回 | 2.27% | 5.51% |
| Cohere 追加学習なし | 2 | 21.57% | 55.1% | 97.2% | 12回 | 2.27% | 5.50% |
| Cohere 条件10 | 0 | 11.81% | 74.0% | 95.9% | 24回 | 2.15% | 6.31% |
| Cohere 条件10 | 5 | 11.31% | 85.0% | 93.0% | 49回 | 2.26% | 6.46% |
| Cohere 条件19 | 5 | 11.52% | 85.8% | 92.4% | 54回 | 2.44% | 6.81% |
| Cohere 条件10＋データ拡張 | 5 | 10.79% | 86.5% | 92.5% | 53回 | 2.31% | 6.63% |

※1　印のある FLEURS の2件は CTranslate2、その他は Transformers で測定した。

※2　12月29日版Bは評価用の囁き声も学習に含むため、JVS の比較から除外した。

※3　[第10章](https://platycodonmorado.github.io/ba_asr/#c10)とは録音が231本から464本に増え、「えーと」なども書き起こす設定に変わった。

### 合成音声で更新する箇所と順序

音の特徴を取り出すエンコーダーと、特徴と文脈から次の文字列を選ぶデコーダーに LoRA を取り付け、元の重みを固定して補正だけを学習させた。24条件で加点なしの CER が最も低い時点を比べると、合成音声で両方を調整した10条件は11.79〜13.26%、デコーダーだけを調整した14条件は13.65〜14.75%だった。

上位は条件19の550ステップ目（11.79%）と条件10の700ステップ目（11.80%）だった。強さ2で500ステップ以降を比べると、条件10は600ステップ目と700ステップ目で CER が同じで、前者の再現率が高かった。条件19の CER も600ステップ目で最低となったため、以降は両条件とも600ステップ目を用いた。

| 学習条件 | 合成音声と FLEURS の使い方 |
| --- | --- |
| 条件10 | 16本のバッチに両方の音声を混ぜ、毎回エンコーダーとデコーダーを更新する。 |
| 条件19 | 合成音声で両方を更新する合間に、FLEURS だけでエンコーダーを更新する。 |

[24条件の学習順と結果（第11章）](https://platycodonmorado.github.io/ba_asr/#c11) · [チェックポイントの選定（11.6節）](https://platycodonmorado.github.io/ba_asr/#c11-6)

### 用語への加点とビーム幅

ボス名「グラー」を登録した例では、「グ」「グラ」と候補が進むごとに仮点を増やす。「グラー」で点を確定し、「グラっ」に進むと仮点を取り消す。この処理により、録音を再認識せずに用語を候補に残せる。[認識中に加点する仕組み（第9章）](https://platycodonmorado.github.io/ba_asr/#c9)

両条件で再現率85%に達した最小の強さは5だった。条件10で強さを5から8に上げると、読みが一致した回数は647回から653回に増えたが、誤検出は49回から739回に増えた。

<details>
<summary>加点の強さごとの成績（ビーム幅3）</summary>

| 条件 | 強さ | CER | 再現率 | 適合率 | 誤検出 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 0 | 11.81% | 74.0% | 95.9% | 24回 |
| 10 | 1 | 11.44% | 78.1% | 95.5% | 28回 |
| 10 | 2 | 11.34% | 80.2% | 95.0% | 32回 |
| 10 | 3 | 11.36% | 81.3% | 94.2% | 38回 |
| 10 | 4 | 11.43% | 82.5% | 93.5% | 44回 |
| 10 | 5 | 11.31% | 85.0% | 93.0% | 49回 |
| 10 | 6 | 11.45% | 85.7% | 91.2% | 63回 |
| 10 | 8 | 24.69% | 85.8% | 46.9% | 739回 |
| 19 | 0 | 12.03% | 73.7% | 95.6% | 26回 |
| 19 | 1 | 11.57% | 78.4% | 95.8% | 26回 |
| 19 | 2 | 11.33% | 81.6% | 95.7% | 28回 |
| 19 | 3 | 11.35% | 82.7% | 95.0% | 33回 |
| 19 | 4 | 11.45% | 84.6% | 93.7% | 43回 |
| 19 | 5 | 11.52% | 85.8% | 92.4% | 54回 |
| 19 | 6 | 11.87% | 86.2% | 91.2% | 63回 |
| 19 | 8 | 28.95% | 85.8% | 43.3% | 855回 |

</details>

条件10の強さ5でビーム幅を変えると、再現率85%に届いた中で最短だったのは幅3（464本で91秒）だった。幅5と6では1本に語句の反復が生じた。幅7以降では反復はなかった。

<details>
<summary>ビーム幅ごとの成績と処理時間（条件10、強さ5）</summary>

| ビーム幅 | CER | 再現率 | 適合率 | 誤検出 | 処理時間 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.19% | 76.7% | 94.2% | 36回 | 81秒 |
| 2 | 11.81% | 83.3% | 93.4% | 45回 | 88秒 |
| 3 | 11.33% | 85.3% | 93.0% | 49回 | 91秒 |
| 4 | 11.17% | 85.9% | 92.4% | 54回 | 92秒 |
| 5 | 12.65% | 85.7% | 92.5% | 53回 | 109秒 |
| 6 | 12.39% | 86.2% | 92.7% | 52回 | 111秒 |
| 7 | 10.87% | 86.6% | 92.8% | 51回 | 98秒 |
| 8 | 10.90% | 87.1% | 92.7% | 52回 | 100秒 |
| 9 | 10.70% | 87.5% | 92.8% | 52回 | 102秒 |
| 10 | 10.72% | 87.6% | 92.5% | 54回 | 104秒 |

</details>

加点の強さを変えた実験とビーム幅を変えた実験では、強さ5・幅3の設定を別々に測定した。前者は CER 11.31%、再現率85.0%、後者は CER 11.33%、再現率85.3%だった。[誤検出の内訳とビーム幅の比較（第12章）](https://platycodonmorado.github.io/ba_asr/#c12)

### 雑音・残響を加えた学習と今後の課題

条件10の合成音声10,082本のうち4,848本を加工し、各語32回のうち16回に雑音、残響、または両方を加えた。強さ5で CER は11.31%から10.79%に下がり、再現率は85.0%から86.5%に上がった。誤検出は49回から53回に増え、FLEURS と JVS の CER もわずかに上がった。[データ拡張の効果（第13章）](https://platycodonmorado.github.io/ba_asr/#c13)

目標の再現率85%に達した後も、誤検出の削減、同音語の書き分け、通話に参加できない場合の処理環境、録音のプライバシー保護が課題として残る。[結果の概観（第15章）](https://platycodonmorado.github.io/ba_asr/#c15) · [今後の課題（第16章）](https://platycodonmorado.github.io/ba_asr/#c16) · [小型モデルの処理速度と測定条件（付録）](https://platycodonmorado.github.io/ba_asr/#extra)

## 2. プログラムの一覧と入出力

学習文の作成から始める場合は、次の順で実行します。すでに学習済みの重みがあれば5番から、正解文と認識結果があれば6番から始められます。認識と採点の件数は実験時の464本に固定していません。

| 順番 | プログラム | 入力 | 出力 |
| --- | --- | --- | --- |
| 1 | [sentences.py](scripts/sentences.py) | 用語辞書、文の型 | 学習文と話し方を記録した `sentences.jsonl` |
| 2 | [synthesize.py](scripts/synthesize.py) | 学習文、声質の設定、合成モデル、参照用の合成音声 | 音声ファイルと目録 `audio.jsonl` |
| 3 | [quality.py](scripts/quality.py) | 音声の目録、音素認識モデル | 検査記録 `inspection.jsonl`、再合成の記録 `attempts.jsonl`、学習用の目録 `selected.jsonl` |
| 4 | [train.py](scripts/train.py) | ベースモデル、合成音声と FLEURS の目録 | 学習した LoRA の重み `step-*.pt` |
| 5 | [recognize.py](scripts/recognize.py) | ベースモデル、LoRA の重み、用語辞書、評価用音声の目録 | 発話ごとの認識結果 `predictions.jsonl` |
| 6 | [score.py](scripts/score.py) | 用語辞書、正解文、認識結果 | 文字誤り率と用語の認識成績（標準出力） |

実験で比較した24条件のうち、[train.py](scripts/train.py) で選べるのは条件10と条件19です。[第13章](https://platycodonmorado.github.io/ba_asr/#c13)の追加実験で行った雑音・残響の加工は、この6本の処理には含まれません。

[`legacy/whisper_v1/`](legacy/whisper_v1/) には、旧版の Whisper large-v3 の学習・変換・評価に使ったコード、用語のサンプル、ノートブック、テストがあります。[設計と実験の経緯](docs/pipeline_architecture.md)も公開しています。

---

## 3. ディレクトリ構成

[現行のプログラム](scripts/) · [旧版と実行例](legacy/whisper_v1/) · [評価レポート](reports/) · [研究報告と設計資料](docs/)

<details>
<summary>ファイルごとの役割を表示</summary>

```text
ba_asr/
├── README.md                              # このファイル。概要、評価結果、使い方を掲載
├── LICENSE                                # MIT License
├── .github/workflows/ci.yml               # torch を使わずに compileall と pytest を実行
├── .gitignore                             # 音声、モデルの重み、キャッシュ、秘密情報をバージョン管理から除外
├── scripts/                               # 現行版（Cohere Transcribe 2）
│   ├── sentences.py                       # 学習文を作り、話し方を割り当てる
│   ├── synthesize.py                      # Irodori-TTS で音声を合成する
│   ├── quality.py                         # 音素の挿入や脱落、高音の有無を調べ、必要に応じて再合成する
│   ├── train.py                           # 条件10または条件19で LoRA の重みを学習する
│   ├── recognize.py                       # 用語に加点しながら音声を認識する
│   └── score.py                           # 文字誤り率、用語の再現率と適合率、誤検出の回数を集計する
├── legacy/whisper_v1/                     # 旧版（Whisper large-v3）
│   ├── requirements.txt                   # 学習、量子化、変換、推論、評価に必要なパッケージ
│   ├── colab_runner.ipynb                 # Google Colab で学習から変換までを実行するノートブック
│   ├── run_example.sh                     # 公開用のサンプル用語を使った最小構成の実行例
│   ├── configs/
│   │   └── norm_replacements.json         # 日本語の CER と用語の評価で表記の揺れをそろえるルール
│   ├── examples/                          # 架空の用語を使ったサンプル辞書とテンプレート
│   │   ├── prompts/
│   │   └── terms/example_terms.json
│   ├── scripts/
│   │   ├── generate_sentences_lp_v3.py    # 線形計画法で各用語の出現回数をそろえながら文を作る
│   │   ├── template_loader.py             # YAML テンプレートを展開し、内容を検証する
│   │   ├── normalize_reading_v2.py        # 文を一度走査し、ゲーム用語だけを読みに変換する
│   │   ├── synthesize_v3.py               # Irodori-TTS を呼び出して音声を合成する
│   │   ├── prepare_colab_bundle.py        # 重複を除き、グループ単位で分割して 16 kHz の FLAC 形式でまとめる
│   │   ├── prepare_fast_whisper_synth.py  # 早口と囁き声の音声を追加で合成し、長さを調べる
│   │   ├── train_colab_lora.py            # エンコーダーを固定し、fast_quiet でデータを拡張してデコーダーだけを LoRA で学習する
│   │   ├── train_utils.py                 # torch 不要のコレータ（SOT の重複を修正済み）と語尾の音量を下げる TailFadeAugment
│   │   ├── merge_and_convert_ct2.py       # LoRA の重みを統合し、量子化して CTranslate2 形式（int8_float16）に変換する
│   │   ├── eval_real_ct2.py               # faster-whisper で順に推論し、RTF を測定して hotwords の効果を評価する
│   │   └── eval_labeled_compare.py        # タグ別の CER と最長一致による用語の認識精度を調べ、ブートストラップ法と符号検定を適用する
│   └── tests/
│       ├── test_core.py                   # 正規化、CER、用語評価、符号検定、コレータ、語尾の減衰をテストする
│       └── test_*.py                      # 文の生成から評価までの各処理と Colab、シェルスクリプトの回帰テスト
├── reports/                               # 集計結果のみを公開し、書き起こし本文は非公開
│   ├── stage1_stage2_report.md            # stage1 と stage2 を含む5モデルの比較
│   ├── three_way_comparison_report.md     # ベースモデル、旧モデル、新モデルの比較
│   ├── real63_labeled_prev_vs_curr.md     # 正解ラベルを付けた録音63本の統計検定結果
│   └── step2_zero_retrain_report.md       # 再学習せずに hotwords に18語を指定した場合と60語を指定した場合を比較
└── docs/
    ├── index.html                         # すべての実験を記録したページ（GitHub Pages 用）
    ├── domain_adaptation_report.md        # 実験記録のもとになった論文形式の本文
    ├── figures/                           # 実験記録に掲載した図
    ├── pipeline_architecture.md           # 学習手順の変更点と録音の音量・話し方の比較
    └── future_roadmap.md                  # 通話ごとに用語を選び、読みを手がかりに誤変換を直す案
```

</details>

---

## 4. Cohere Transcribe 2 の実行手順

ここでは条件10を例に、学習用データの作成から順に説明します。コマンドはリポジトリのルートで Bash から実行します。手元の配置に合わせてパスを変更してください。

### 実行環境と入力ファイル

実行する工程に合わせて環境を用意してください。旧版の `legacy/whisper_v1/requirements.txt` は Transformers 5 未満を指定しているので、現行版と旧版は別の Python 環境に分けます。

| 工程 | 実験で使った環境と主な依存関係 |
| --- | --- |
| 学習文の作成 | Python 3.11、NumPy、SciPy（`scipy.optimize.milp`） |
| 音声合成 | NumPy、SciPy、SoundFile、`irodori_tts.inference_runtime`、音声コーデック `Aratako/Semantic-DACVAE-Japanese-32dim` |
| 検査 | NumPy、SciPy、SoundFile、PyTorch、Transformers、pyopenjtalk と Open JTalk の辞書。再合成には音声合成の環境も使用 |
| 学習・認識 | Python 3.11.14、PyTorch と torchaudio 2.11.0（CUDA 13.0）、Transformers 5.27.1、PEFT 0.19.1、Accelerate 1.16.0。その他のパッケージとバージョンは [train.py](scripts/train.py) の冒頭を参照 |
| 採点 | Python 3.11.14、NumPy、pyopenjtalk 0.4.1 と辞書 `open_jtalk_dic_utf_8-1.11` |

音声の合成、検査、学習、認識には CUDA 対応の GPU が必要です。このうち合成、学習、認識には bfloat16 にも対応した GPU を使います。Cohere Transcribe 2（2B）のモデルとプロセッサーは両方とも `models/cohere/` に保存してください。学習・認識のプログラムはローカルに保存したファイルから読み込みます。

#### 入力の書き方

設定ファイルは UTF-8 の JSON、目録は1行に1件の JSON を書く JSONL 形式です。各プログラムの引数と入力項目は `--help` で確認できます。

| 工程 | ファイル | 必要な内容 |
| --- | --- | --- |
| 文の作成・認識・採点 | `data/lexicon.json` | 用語と読みを登録した辞書。工程別の項目は下記を参照 |
| 文の作成 | `data/templates.json` | 文の型 `templates`、分類順 `group_order`、交換法を使う分類 `large_groups`、展開後の既存候補数 `old_count` |
| 音声合成 | `data/voices.json` | 30種類の声質、感情別の指示文や記号、発話の長さの倍率、囁き声の設定 |
| 音声合成 | `data/whisper_reference.wav` | 囁き声の見本として使う合成音声 |
| 追加学習 | `data/fleurs.jsonl` | FLEURS 日本語版の学習用2,292本から選んだ1,589本（合成音声と合わせた11,671本の約13.6%）。各行に `id`、`audio`、`text` |
| 認識 | `data/eval.jsonl` | 認識する音声ごとに `id`、`audio` |
| 採点 | `data/reference.jsonl` | 認識結果と同じ `id`、正解文 `text` |

学習と認識には、16 kHz・モノラルで1本30秒以内の音声を使います。`id` には空文字列を使わず、音声ごとに異なる文字列を指定します。`audio` は**その目録があるディレクトリからの相対パス**です。例えば、`data/eval/001.flac` を認識する場合、`data/eval.jsonl` の1行は次のようになります。

```json
{"id":"clip-001","audio":"eval/001.flac"}
```

#### 辞書と文の型

- **用語辞書**　`terms` の各要素に、表記 `surface`、資料に記載された読み `reading`、合成と採点用の読み `kana`、分類を示す1文字 `group` を指定します。認識時は全語を加点の対象にします。加点だけに使う語には `"score": false` を付け、文の作成と採点の対象から外します。
- **認識**　`common_readings` に一般の語と重なる読みを配列で指定します。評価用の正解文からこの配列を作らないでください。短い語や一般の語と紛らわしい語は加点を小さくします。
- **採点**　表記の置換規則や別表記を指定する場合は、[score.py](scripts/score.py) の `replacements`、`aliases` などの説明をご覧ください。
- **文の作成**　対象は異なる513語です。文の型ごとに `root`（原型番号）、`purpose`（発話の役割）、`form`（型）、`groups`（各枠に入る分類の組み合わせ）を指定し、1文に用語を入れる枠を1つか2つ設けます。既存の原型は2,011種類以上必要です。

### 学習用の文と音声を作る

同じ言い回しに偏らないよう、整数線形計画法で型ごとに作る文の数を決め、各用語を32種類の文型に1回ずつ割り当てます。1文に1語か2語を入れ、合計10,082文を作ります。このうち1語を入れた文は3,748本、2語を入れた文は6,334本で、用語は延べ16,416回登場します。どの語も通常の速さで23回、早口で5回、さらに早口で1回、囁き声で3回読ませます。[文の設計（第6章）](https://platycodonmorado.github.io/ba_asr/#c6) · [合成と検査（第7章）](https://platycodonmorado.github.io/ba_asr/#c7)

音声の合成には Irodori-TTS の v2 VoiceDesign と v3 base の重みを使います。囁き声の見本には、事前に用意した合成音声を指定します。

`work/` 以下の出力先には、まだ使っていない名前を指定してください。文の生成と音声の合成では、Python の最適化オプション `-O` を付けずに実行します。

```bash
mkdir -p work
python3 scripts/sentences.py data/lexicon.json data/templates.json work/sentences.jsonl
python3 scripts/synthesize.py work/sentences.jsonl data/voices.json \
  models/vd.safetensors models/v3.safetensors work/synthetic \
  --reference data/whisper_reference.wav
```

次に、合成音声に音素の挿入や脱落がないか、高音が含まれていないかを調べます。検査の前に、`prj-beatrice/japanese-hubert-base-phoneme-ctc` のモデルと `vocab.json` を `models/phoneme-ctc/` に置いてください。

```bash
python3 scripts/quality.py work/synthetic/audio.jsonl models/phoneme-ctc work/checked
```

上のコマンドでは検査だけを行います。`work/checked/inspection.jsonl` に検査結果、`work/checked/selected.jsonl` に学習用の目録が保存されます。検査で問題が残った行も元の音声を参照するため、学習前に `selected.jsonl` の `flags` を確認してください。

再合成する場合は、新しい出力先を指定して次のように実行します。候補の中に参照音声や秒数を指定した行があると、再合成を始める前に処理が止まります。

```bash
python3 scripts/quality.py work/synthetic/audio.jsonl models/phoneme-ctc work/remade \
  --remake --vd models/vd.safetensors --v3 models/v3.safetensors
```

再合成した音声が検査に合格した場合だけ、目録の参照先が元の音声から再合成した音声に変わります。元の音声と再合成した音声は両方とも残し、次の学習コマンドの `work/checked/selected.jsonl` を `work/remade/selected.jsonl` に変更してください。

### 追加学習

合成音声10,082本と FLEURS 日本語版の音声1,589本でモデルを追加学習します。LoRA の設定は `r=32`、`alpha=16`、最大学習率は `1e-4` です。1ステップあたり最大16本を使います。埋め込み層と出力層の重みは固定します。

```bash
python3 scripts/train.py models/cohere work/checked/selected.jsonl \
  data/fleurs.jsonl work/condition10 --condition 10
```

- **条件10**　1回の更新に合成音声14本と FLEURS 2本、または合成音声13本と FLEURS 3本を使います。最後の730回目は合成音声6本と FLEURS 1本です。
- **条件19**　合成音声でエンコーダーとデコーダーを更新する631回の合間に、FLEURS だけでエンコーダーを更新する100回を分散させます。最初に FLEURS を使うのは4回目で、以降は11回目、19回目、26回目と続きます。出力先を `work/condition19` に、引数を `--condition 19` に変更してください。

50ステップごとに重みを保存し、最終ステップでも保存します。第1節の比較に使った600ステップ目の重みは、それぞれの出力先の `step-600.pt` に保存されます。

### 認識と採点

認識には、ベースモデル、学習済みの重み、用語辞書、評価用音声の目録を使います。目録 `data/eval.jsonl` には、音声ごとに `id` と `audio` を1行にまとめて記入してください。

公開版の認識プログラムでは、ビーム幅は3、用語への加点の強さは5に固定しています。条件19で認識する場合は、重みのパスを `work/condition19/step-600.pt` に変更してください。出力先には新しいファイル名を指定します。

```bash
mkdir -p work
python3 scripts/recognize.py models/cohere work/condition10/step-600.pt \
  data/lexicon.json data/eval.jsonl work/predictions.jsonl
```

認識結果には、入力した音声と同じ順序で `id`、`text`、`limit_without_eos` が記録されます。`limit_without_eos` が `true` なら、終端記号が出る前に生成長の上限に達したことを示します。

#### 認識結果を採点する

採点のみを行う場合は `data/lexicon.json`、正解文、認識結果の3ファイルと採点用の環境を用意してください。認識結果の各行には `id` と `text` が必要です。

採点用の `data/reference.jsonl` には、音声ごとに目録と同じ `id` と正解文 `text` を1行にまとめて記入します。正解文と認識結果の `id` がすべて対応するようにしてください。採点には、正解文全体で対象の用語が少なくとも1回登場するデータを使います。

```bash
python3 scripts/score.py data/lexicon.json data/reference.jsonl work/predictions.jsonl
```

採点結果は JSON 形式で標準出力に表示されます。集計項目は文字誤り率、読みの再現率と適合率、表記が一致した回数、誤検出と検出漏れの回数です。用語を1回も検出しなかった場合、適合率は `null` になります。

---

## 5. Whisper large-v3 の実行手順（旧版）

### セットアップ

Python 3.11 または 3.12 を使います。以下のコマンドはリポジトリのルートで実行してください。

```bash
# 軽量テストだけを実行する場合は GPU も torch も不要です。追加のパッケージが必要なテストはスキップされます。
python3 -m pip install numpy pytest PyYAML scipy soundfile
python3 -m pytest -q

# 全工程を実行する場合は、先に環境に合った PyTorch をインストールしてください。
# Colab には PyTorch がインストールされています。
python3 -m pip install -r legacy/whisper_v1/requirements.txt
```

### ① サンプルの用語から文と音声を作り、学習用にまとめる

```bash
MIN_COUNT=1 LIMIT=20 SYNTH_LIMIT=5 bash legacy/whisper_v1/run_example.sh
```

必要な Python パッケージは `legacy/whisper_v1/requirements.txt` に記載しています。音声も合成する場合は、[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)、`uv`、対応する GPU が必要です。

`IRODORI_TTS_DIR` の既定値は `legacy/whisper_v1/Irodori-TTS` です。別の場所にインストールした場合は、`export IRODORI_TTS_DIR=/path/to/Irodori-TTS` で場所を指定してください。指定先のディレクトリがない場合は、文を生成して読みを変換したところで正常終了します。この場合、tar ファイルは作成されません。

この例で合成する5件は動作確認用です。句読点や空白だけが異なる文は同じグループにまとめます。5件がすべて別のグループに属する場合、内訳は学習用（train）が4件、検証用（valid）が0件、テスト用（test）が1件です。実際に学習するときは十分な件数を用意し、データをまとめる際に train、valid、test の件数をそれぞれ確認してください。

この例の既定の保存先は `legacy/whisper_v1/work/example/example_bundle.tar` です。音声合成は前回の続きから再開する設定なので、入力、設定、件数を変えるときは新しい `WORK_DIR` を指定してください。

### ② Google Colab で学習し、CTranslate2 形式に変換する

以下のコマンドでは、学習データに占める実音声の割合を12%に設定します。過去の実験では、次の設定を使いました。

- **5月29日版** は合成音声7,454本だけで学習しました。5月に線形計画法で台本を作り、合成後に音声単位で分割しました。
- **12月11日版** は5月の合成音声から重複を除き、同じ文が学習用と検証用にまたがらないように分け直しました。学習用は合成音声7,003本と FLEURS 1,332本です。[5モデルの比較](reports/stage1_stage2_report.md)では「新パイプライン」と呼んでいます。
  FLEURS の割合は25%を目標にしていましたが、日本語の学習用2,292本から同じ文の読み上げを1本ずつ選ぶと1,332本になり、実際は全8,335本の約16%でした。
- **12月15日版A（stage1）** では、7,003文のうち2,000文を早口や囁き声で読み直し、元の音声と合わせて9,003本を使いました。FLEURS は同じ文の別録音も含めて並べ替え、全体の約15%に当たる1,589本を加えました。学習時に開始トークンが二重に付く不具合も修正しました。
- **12月15日版B（stage2）** では版Aの重みを引き継ぎ、FLEURS の2,292本すべてを使ってエンコーダーの上位9層を調整しました。

Colab（L4、A100、T4）でノートブックを使う場合は、次の手順で実行します。

1. リポジトリの `legacy/whisper_v1/` にある `scripts/` と `requirements.txt` を Google Drive の `MyDrive/ba_asr/code/` にコピーします。
2. 学習用の `colab_bundle.tar` を `MyDrive/ba_asr/` に置きます。
3. データや学習条件を変える場合は `RUN_NAME` も変更し、[`legacy/whisper_v1/colab_runner.ipynb`](legacy/whisper_v1/colab_runner.ipynb) を実行します。

コマンドで実行する場合は、tar ファイルを `/content/dataset` に展開し、その直下に `audio/` と `manifests/` があることを確認してください。

実音声を自動で取得する際に、外部データセットに付属するスクリプトが実行されることがあります。自動取得を行わない場合は、`--real-speech-ratio 0` で実音声の割合をゼロにするか、`--real-speech-jsonl` と `--real-speech-audio-root` で手元のデータを指定してください。実際の取得元と件数は、出力先の `run_config.json` で確認できます。

```bash
# デコーダーの6種類の線形層を対象に、r=16、データ拡張は fast_quiet、実音声の割合は12%で学習します。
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

# LoRA の重みを統合し、CTranslate2 形式に変換します。変換先には新しいディレクトリ名を指定してください。
# --smoke-test-manifest などを指定しない場合は、1.5秒の無音で動作を確認します。
python3 legacy/whisper_v1/scripts/merge_and_convert_ct2.py \
  --base-model openai/whisper-large-v3 \
  --adapter-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --output-dir models/whisper_lora_ct2_int8_float16 \
  --quantization int8_float16
```

### ③ 手元の GPU（メモリ 8 GB）で推論し、評価と統計検定を行う

音声、正解ラベル、学習済みモデルは配布していません。手元の評価用音声を `data/eval_recordings/` に置き、変換済みのモデルを以下のコマンドで指定した場所に配置してください。サンプルの用語辞書は動作確認用です。

```bash
# ベースモデルと LoRA 適用後のモデル（CTranslate2 形式）を比較します。
# GPU メモリを節約するため、推論ではモデルを1つずつ読み込み、使い終えるたびに解放します。
python3 legacy/whisper_v1/scripts/eval_real_ct2.py \
  --base-model large-v3 \
  --lora-model models/whisper_lora_ct2_int8_float16 \
  --recordings-dir data/eval_recordings \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --compute-type int8_float16 --run-name demo

# data/eval_labels.csv に filename、ref、tag の3列を用意してください。
# 正解ラベルがない場合は outputs/eval_reports/demo_labels_template.csv を別名でコピーし、
# ref に正解文を記入して tag 列を追加します。タグが複数ある場合は "fast,quiet" のように引用符で囲みます。
# 正解文のない行は比較から除きます。認識結果は直前の推論で出力した JSON から読み込みます。
python3 legacy/whisper_v1/scripts/eval_labeled_compare.py \
  --labels data/eval_labels.csv \
  --summary-a outputs/eval_reports/demo_summary.json --field-a base --name-a Base \
  --summary-b outputs/eval_reports/demo_summary.json --field-b lora --name-b LoRA \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --replacements legacy/whisper_v1/configs/norm_replacements.json
```

#### 集計方法の違い

- **推論直後の簡易集計**では、空白と一部の句読点を取り除きます。同じ発話に同じ用語が何度登場しても1語にまとめ、その語が認識結果に含まれているかを調べます。
- **正解文を使った比較**では、文字の正規化（NFKC）、小文字への変換、記号の除去、置換表による表記の統一を行います。用語は長いものを優先して照合し（最長一致）、同じ用語が複数回登場した場合も、その都度数えます。

集計方法が違うため、同じ認識結果でも CER や用語の再現率が異なることがあります。

`--hotwords` と `--initial-prompt` は両方のモデルに適用されます。条件を変えるときは `--run-name` も変更してください。

---

## 6. 実験記録と関連資料

### 実験の全記録

[図入りの研究報告](https://platycodonmorado.github.io/ba_asr/)と[原稿](docs/domain_adaptation_report.md)には、音声認識の仕組みから学習用の台本の設計、モデルの比較、今後の課題までを全16章にまとめた。付録には小型モデルの実験と測定条件を掲載した（2027年1月1日版）。

### 設計と今後の計画

- [学習手順と録音の分析](docs/pipeline_architecture.md)では、学習手順を変更した理由を説明し、録音63本の音量や話し方を比較しています。
- [今後の計画](docs/future_roadmap.md)では、通話ごとに用語を選び、読みと文脈を手がかりに誤変換を直す方法を提案しています。

### 評価レポート

- [stage1 と stage2 を含む5モデルの比較](reports/stage1_stage2_report.md)には、各モデルの学習条件と、一般的な日本語の認識精度が低下したかどうかを調べた結果も掲載しています。
- [3モデルの比較](reports/three_way_comparison_report.md)では、ベースモデル（Base）、旧モデル、新モデルの認識精度を比較しています。
- [録音63本を使った統計検定](reports/real63_labeled_prev_vs_curr.md)では、正解ラベルを付けた録音を使い、タグ別の CER と最長一致で求めた用語の再現率を検定しています。
- [用語数を変えたときの効果](reports/step2_zero_retrain_report.md)では、再学習をせずに `hotwords` に18語を指定した場合と60語を指定した場合を比較し、統計検定の結果を報告しています。

---

## 7. データの公開方針とライセンス

以下のデータは公開していません。

- 通話などの録音、ボイスチャットのログ、合成した音声ファイル（`.wav`、`.flac` など）
- 録音の書き起こし本文と発話ごとの出力（`reports/` では集計結果のみを公開）
- 学習済みの LoRA の重み、Whisper と Cohere Transcribe 2 のモデルの重み、CTranslate2 のバイナリ
- ReazonSpeech や FLEURS などの外部コーパスをダウンロードした際のキャッシュ
- コミュニティ内で使われる非公開の用語、API キー、認証情報

`data/`、`models/`、`work/`、`outputs/` は [`.gitignore`](.gitignore) で除外しています。別の保存先を使う場合は、公開前にファイルの内容を確認してください。評価結果を保存した JSON、CSV、Markdown ファイルには、発話ごとの書き起こしが含まれることがあります。推論条件を記録したファイルにはプロンプトや用語リストも残るため、公開する際は集計値だけを取り出してください。

Irodori-TTS で音声を合成する際に、実在する人物の声を参照したり、特定の人物の声質をまねたりはしていません。囁き声のうち386本は、合成音声1本を参照して作りました。

このリポジトリのコードは [MIT License](LICENSE) で公開しています。外部モデルやライブラリ（OpenAI Whisper、Cohere Transcribe 2、Irodori-TTS、Hugging Face Transformers、PEFT、CTranslate2、faster-whisper）には、それぞれの公式リポジトリに記載されたライセンスが適用されます。
