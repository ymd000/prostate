# prostate

前立腺の病理画像を5クラスに分類するU-Net segmentationのベースラインです。
症例単位の5-fold CVで学習し、全画像のOOF予測とDice・IoUを保存します。
旧実装は `__archive/` に保持しています。開発ルールは [AGENTS.md](AGENTS.md) を参照してください。

## 当面の目標（2026-11-22）

5クラスsegmentationのIoU改善を目指し、特に背景（non_gland）以外の
non_cancer・GP3・GP4・GP5を優先します。主指標は既存の
`primary_case_mean.foreground_macro_iou`（背景を除く4クラスの症例平均）です。
全5クラスの個別IoU・foldごとの成績を併記し、固定した症例単位5-foldのOOFで比較します。
GG関連の方針は病理医のレビュー後に検討します。

## 環境

- Python 3.12
- [uv](https://docs.astral.sh/uv/) による依存管理
- PyTorch・torchvision（LinuxではCUDA 13.2版、WindowsではCPU版）
- NumPy・SciPy・Pillow・OpenCV・Matplotlib・tqdm
- 開発用: Ruff・pytest

依存バージョンは `uv.lock` で固定します。OpenCVはGUIを必要としない `opencv-python-headless` を利用します。
PyTorchの配布元は [uv公式の設定例](https://docs.astral.sh/uv/guides/integration/pytorch/) に基づいて設定しています。
LinuxではRTX 3050・現在のドライバに合わせてCUDA 13.2版を指定しています。
別の環境ではGPUとドライバに合わせて配布元を変更してください。

## セットアップ

uvをインストールしたうえで、リポジトリのルートで実行します。

```bash
uv sync --locked
```

`.venv/` に仮想環境が作成され、開発用ツールもインストールされます。

```bash
# 環境の確認
uv run python --version
uv run python -c "import cv2, numpy, torch, torchvision; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

# 静的チェックとフォーマットの確認（旧実装は対象外）
uv run ruff check .
uv run ruff format --check .
```

スクリプトは `uv run python path/to/script.py` で実行します。
仮想環境を直接有効化する場合は `source .venv/bin/activate` を実行してください。

## 依存の追加

```bash
uv add パッケージ名
uv add --dev 開発用パッケージ名
```

`pyproject.toml` と `uv.lock` を一緒にバージョン管理します。
データは `data/`、学習済み重みは `weights/`、生成物は `outputs/` に配置するとGitの管理対象から除外されます。

## 外付けドライブと保存先

現在の配置は次のとおりです。リンクとデータはGit管理から除外します。

```text
data/completed -> /run/media/ymd/KIOXIA/Prostate/completed
outputs        -> /run/media/ymd/KIOXIA/Prostate/outputs
```

別の環境では、リポジトリ直下でリンクを作成します。

```bash
mkdir -p data
ln -s /path/to/Prostate/completed data/completed
ln -s /path/to/Prostate/outputs outputs
```

`data/completed/` 直下の同名JPEG・PNGをペアにします。現在は32組・ファイル名上の23症例です。
`15-0459_5_1` の場合、最初の `_` より前の `15-0459` を症例IDとして扱います。
同一患者に複数の症例IDがある場合は、分割前にグループの定義を見直してください。
`annotation.csv` がない画像も、PNGがあれば対象です。XCF・サムネイル・PPTXは読み込みません。
入力データは変更せず、キャッシュや予測結果を `outputs/` に保存します。
外付けドライブはリンク先と同じパスにマウントして使います。

## ベースラインの仕様

- 4段のダウンサンプリングとskip connectionを持つU-Net。初期チャネル数32、事前学習なし。
  各3×3畳み込みの後にGroupNormを入れ、batch size 1でも特徴のスケールを整える。
- 入力はRGBを0〜1に変換。出力は5クラスのlogitsで、CrossEntropyLossで学習。
- 訓練画像を256×256の重ならないグリッドに分け、各epochで全パッチを1回ずつ処理する。
  毎epochで順序をshuffleし、90度回転と反転で拡張。端の画像外領域はlossから除外する。
- 既定値はbatch size 1、AdamW、学習率0.0001、20 epochs。1 epochのパッチ数はfoldごとに決まる。
- CUDA利用時はAMPを有効化。対応GPUではBF16を優先し、それ以外ではFP16を使う。
  lossはFP32で計算し、GradScalerはFP16時のみ使う。CPUも利用可能。
- 症例数を優先して均等化した、seed固定の5-fold。画像枚数を同数にする分割や、クラスの層化は行わない。
- foldごとにモデルを初期化し、固定epoch数で学習。OOFの正解をepoch選択・early stoppingに使わない。
- OOF推論では256×256のタイルに周囲32ピクセルの文脈を持たせ、中央192×192の領域をつなぐ。
  端は反射パディングし、画像全体を元の縦横サイズで評価する。

### PNGのクラス変換

元PNGは、組織画像に色を塗ったアノテーションです。旧実装と同じく各RGBチャネルの
`> 0` を判定し、次のIDへ変換します。透明部分は0、全チャネルが正の組織画素も0です。

| ID | クラス | 元PNGの色 |
|---|---|---|
| 0 | non_gland | 透明、白、RGB全チャネルが正の組織画素 |
| 1 | non_cancer | 黒、紫 |
| 2 | GP3 | 青、シアン |
| 3 | GP4 | 緑、黄 |
| 4 | GP5 | 赤 |

教師マスクはこの変換を使うPNGが前提です。出力する予測PNGはパレット形式で、
画素値そのものが0〜4のクラスIDです。表示色は0=透明、1=黒、2=青、3=緑、4=赤です。

## 実行

すべてリポジトリ直下で実行します。

```bash
# 全画像を検査・キャッシュし、症例単位のfold割当を保存（学習はしない）
uv run python -m prostate prepare

# 全5foldの学習、OOF予測、評価
uv run python -m prostate cv --device cuda

# foldを一つずつ実行する場合
uv run python -m prostate cv --device cuda --fold 0

# 完了したfoldをスキップして続行
uv run python -m prostate cv --device cuda --resume

# 評価を再計算。旧指標が未保存ならcheckpointから不足画像を再推論（再学習なし）
uv run python -m prostate evaluate

# 保存した訓練設定で旧指標を補完。訓練時の引数を指定し直す必要はない
uv run python -m prostate evaluate --run-dir outputs/gigapath --device cuda

# 保存済み予測・指標の再集計だけを行う場合
uv run python -m prostate evaluate --run-dir outputs/gigapath --saved-only

# 1画像をfoldモデルで推論（OOF用途では未学習の症例を指定する）
uv run python -m prostate predict data/completed/15-1428_5_2_validation.jpg \
  --checkpoint outputs/unet-baseline/fold_0/checkpoint.pt \
  --output outputs/prediction.png --device cuda

# オプション一覧
uv run python -m prostate cv --help
```

`--device auto`（既定）はCUDAが利用可能ならGPU、それ以外はCPUを使います。
LinuxのPyTorch取得先は `https://download.pytorch.org/whl/cu132` に固定しています。
CPU版からの切り替えや環境の再作成には `uv sync --locked` を実行します。
`--device cuda` はCUDAが使えなければエラーで終了します。
`nvidia-smi` のCUDA表記だけでは、PyTorchでGPUが使えることは確認できません。

GPU版一式は約3GBのダウンロードになります。大きなファイルの取得が繰り返される場合は、
タイムアウトと同時取得数を調整して再試行できます。今回の取得済みキャッシュは
`tmp/uv-cache` にあり、同じ場所を指定すると再利用します。

```bash
UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 \
  uv sync --locked --cache-dir tmp/uv-cache
```

`--epochs`、`--patch-size`、`--batch-size`、`--base-channels`、
`--halo`、`--seed` などを指定できます。`--no-amp` で混合精度を無効化します。
`--amp-dtype auto|bfloat16|float16` でAMP精度、`--normalization group|none` で
畳み込みブロックの正規化を指定できます。実際に使った精度は起動ログとcheckpointに記録します。
別の設定を試す場合は、新しい `--run-dir outputs/実験名` を指定してください。
分割や学習設定が既存の実験と異なる場合は、上書きせずエラーにします。
`--resume` は完了foldをスキップします。最終 `checkpoint.pt` が保存済みで推論だけ未完了なら、
その重みを読み込んで推論・評価から再開します。最終checkpointがない未完了foldは最初から学習し直します。
最終checkpointがある保存先へ `--resume` なしで実行すると、再学習せずエラーで終了します。
同じ実験へのコマンドは順に実行してください。

### 凍結GigaPath-Flashと学習するdecoder

`--encoder gigapath-flash` で、凍結したGigaPath-Flashの空間tokenを使う構成に切り替えます。
既定では256×256のRGBタイルをImageNetのmean/stdで正規化し、ViT-S/16からCLSを除いた
16×16×384の特徴を取り出します。`TokenDecoder` はこの特徴を4段で拡大し、
5×256×256のlogitsを出力します。encoderとのskip connectionはなく、学習するのはdecoderです。

```bash
# 初回のみ、全画像の空間tokenを抽出（学習はしない）
uv run python -m prostate extract --encoder gigapath-flash --device cuda \
  --extract-batch-size 1

# 保存したtokenを使って各foldのdecoderを学習
uv run python -m prostate cv --encoder gigapath-flash --device cuda \
  --run-dir outputs/gigapath-full-grid
```

特徴は既定で `outputs/tokens/<画像ID>.h5` にfloat16で保存します。
各ファイルにはパッチの位置・元画像サイズ・patchサイズ・encoder名も記録します。
学習時はこの特徴を読み、OOF・単画像推論ではRGBタイルに凍結encoderを適用します。
checkpointにはdecoderの重みを保存し、推論時にGigaPath-Flashを読み込みます。
`predict` はcheckpointのモデル構成に応じてU-NetとGigaPath版を切り替えます。

特徴抽出では既存のh5を再利用します。入力画像やpatchサイズを変える場合は、
別の `--token-dir` を指定して再抽出し、学習時にも同じ保存先を指定してください。

### 凍結UNI2（wsi-toolbox経由）

`--encoder uni2` で、`wsi-toolbox` の `get_tile_preset("uni2")` を使って
UNI2-hを読み込みます。モデル生成とRGBの正規化設定はプリセットを利用し、
`forward_features` から空間tokenを取り出す処理をsegmentation用にラップしています。
encoderは凍結し、学習するのはCNN decoderです。

標準入力は224×224pxです。元画像から224pxで切り出し、リサイズせずに入力します。
CLSと8個のregister tokenを除外し、ViT内部の14×14pxパッチに対応する
16×16×1536の空間特徴を保存します。
decoderは1536チャンネルを受け取り、既存と同じ4段の拡大後、
5クラスlogitsをbilinear補間で224×224pxへ合わせます。

初回は[UNI2のHugging Faceページ](https://huggingface.co/MahmoodLab/UNI2-h)で
利用承認を得てから、実行するマシンで認証します。

```bash
# 事前学習済み重みもoutputs内に保存
export HF_HUB_CACHE="$PWD/outputs/cache/huggingface/hub"
uv run hf auth login

# 凍結encoderで全画像の特徴を抽出
uv run python -m prostate extract --encoder uni2 --device cuda \
  --extract-batch-size 1

# 同じ固定症例単位5-foldでdecoderを学習・OOF評価
uv run python -m prostate cv --encoder uni2 --device cuda \
  --run-dir outputs/uni2-224-cv
```

`--patch-size` の既定値はUNI2では224、U-NetとGigaPath-Flashでは従来どおり256です。
UNI2の特徴保存先は既定で `outputs/tokens-uni2/` となります。
`--token-dir` を明示した場合は、特徴抽出と学習の両方に同じ値を指定してください。
H5のencoder名・入力サイズ・token形状・画像サイズ・座標を検証し、
GigaPathの特徴や異なるサイズの特徴を誤って再利用することを防ぎます。

UNI2で入力を変更する場合は14の倍数を使います（例：448pxなら32×32 tokens）。
その際は新しい `--token-dir` と `--run-dir` を指定します。
checkpointにはencoder名、tokenの次元数と画素間隔も保存するため、
`predict`・`evaluate`・`evaluate-train`・`--resume` は保存されたUNI2の設定を使います。
主指標と分割方法は既存と共通の、OOF症例平均foreground macro IoU・症例単位5-foldです。

### VISTA-PATH単体の5クラス評価（追加学習なし）

公式VISTA-PATHを凍結し、`benign tissue`、`G3_Mask`、`G4_Mask`、`G5_Mask` の
4つの文章指定から独立した二値確率を得ます。最大確率が閾値を**超える**画素は
そのクラスへ、全て閾値以下の画素は `non_gland`（ID 0）へ割り当てます。
同率ならnon_cancer→GP3→GP4→GP5の順で先のクラスを選びます。
4確率の合計で背景確率を作る計算は行いません。

```bash
uv run --with 'transformers==4.46.1' --with 'huggingface-hub==0.36.2' \
  python -m prostate vista --device cuda --threshold 0.5 \
  --run-dir outputs/vista-path-t05
```

初回はHugging Faceの `zhihuanglab/VISTA-PATH` から公式コード・重み・LICENSEを
`outputs/cache/vista-path/` に取得します。既定の版は
`972a3c630868f2c488887feab412cc69525d5804` に固定しています。
PLIP、Mask2Former、SAMの初期化用ファイルも同じキャッシュに取得します。
モデルコードや重みはこのGitリポジトリへ同梱しません。
利用条件は [公式LICENSE](https://huggingface.co/zhihuanglab/VISTA-PATH/blob/main/LICENSE) を参照してください。
取得済みの公式snapshotは `--model-dir /path/to/snapshot` でも指定できます。
その場合も初期化用の基盤モデル・tokenizer等はキャッシュに必要です。
公式が指定するtransformersの版は4.46.1です。5系はSwin等の重み構造が変わり、
公開checkpointと一致しません。モデル取得前にバージョンを確認し、4.46.1以外は停止します。
`uv run --with ...` はこのコマンド用の一時環境を使い、既存の `.venv`・`uv.lock` を変更しません。
初回の一時環境の準備にはネット接続が必要です。保存済み確率だけの再評価にはこの指定は不要です。
PLIPの文章処理は公式と同じfast tokenizerを使い、配布されている `tokenizer.json` を読みます。
slow tokenizer用の `vocab.json`・`merges.txt` は不要です。tokenizerと画像前処理ファイルの
読み込みを先に確認してから、モデル重みの取得・構築を行います。

既定では元画像の1024pxタイル・halo 128pxを読み、512×512へリサイズして推論します。
中央768pxを元画像座標で結合し、端も保持します。RGBタイルの大きさは `--patch-size`、
haloは `--halo` で変更できます。モデル入力は公開重みに合わせて512×512固定です。
位置指定、正解由来のbox、組織マスクによる足切りは使いません。
各タイルで4クラスを順次forwardするため、メモリ量は1クラス分で、計算は4回です。

`--non-cancer-prompt`、`--gp3-prompt`、`--gp4-prompt`、`--gp5-prompt` でクラス名を
変更できます。実際に与える文章は公式形式の `an image of {クラス名}` です。
GP5はGP3/4に倣って指定した未検証のpromptで、学習済みクラスであるとは仮定しません。
また、`benign tissue` とこのデータの良性腺領域が一致するかも検証対象です。

4クラスの確率はfloat32の `(4, H, W)` NPYで `probabilities/` に保存します。
必要容量の目安は合計画素数×16バイトです。モデル版・prompt・タイル条件・元画像の
情報をsidecarへ保存し、異なる条件のキャッシュの使い回しを拒否します。
同じコマンドを再実行すると、完了済みの確率を再利用します。
新しい閾値の実験は別run-dirへ作り、同じ確率を指定できます。

```bash
uv run python -m prostate vista --saved-only --threshold 0.6 \
  --probability-dir outputs/vista-path-t05/probabilities \
  --run-dir outputs/vista-path-t06
```

`--saved-only` はモデルやGPUを読み込まず、確率からのラベル化と評価だけを実行します。
元画像・prompt・タイル条件・AMP設定は元の確率と一致させてください。
閾値は結果を見る前に固定し、OOF評価結果に合わせた最適化とは区別してください。

出力は `zero_shot/*.npy`・`*.png`、`zero_shot_images.json`、`zero_shot_metrics.json`、
`vista_models.json` です。症例平均foreground macro IoU、全5クラスの個別IoU、
同じ症例単位分割でのfold別集計を出します。追加学習は行わず、foldは集計用のグループです。
`is_oof=false` を明記し、訓練済みfoldモデルのOOFとは区別します。
独立した4つの二値確率を5クラス確率に見せかけないため、archiveのsoft jac/diceは出しません。

```bash
uv run python -m prostate evaluate --saved-only --run-dir outputs/vista-path-t05
uv run python -m prostate thumbnails --run-dir outputs/vista-path-t05
```

`collect-results` でも `frozen_evaluation` / `zero_shot` として取り込めます。

### UNI2のLoRA適応（RGBから直接学習）

`--encoder uni2 --lora-rank 8` でLoRA学習に切り替えます。
`wsi-toolbox` のUNI2プリセットで元のモデルを読み、各Transformer blockの
attentionの `qkv` 線形層にLoRAを挿入します。Q・K・Vの結合射影全体が対象です。
元のUNI2重みは凍結し、LoRAと現行CNN decoderを学習します。
LoRAはAをランダム、Bをゼロで初期化し、追加項を `alpha / rank` 倍します。

```bash
export HF_HUB_CACHE="$PWD/outputs/cache/huggingface/hub"

# extract不要。元画像の224pxグリッドを全て巡回して学習
uv run python -m prostate cv --encoder uni2 --lora-rank 8 \
  --lora-alpha 16 --lora-learning-rate 0.00001 --learning-rate 0.0001 \
  --patch-size 224 --batch-size 1 --epochs 20 --device cuda \
  --encoder-grad-checkpointing \
  --run-dir outputs/uni2-224-lora-r8-cv
```

`--lora-rank` の既定値は0で、従来の凍結特徴キャッシュ経路を使います。
LoRA有効時はH5特徴を読みません。RGBに既存の回転・反転を適用してから
毎batchでencodeし、encoderへ勾配を流すため、凍結キャッシュ版より計算量が増えます。
`--lora-dropout` は既定0、LoRAの学習率は既定0.00001です。
decoderの学習率は従来どおり `--learning-rate`（既定0.0001）で指定します。
クラス重みは既定noneのままで、必要なら `--class-weighting inverse-sqrt` を使えます。

`--encoder-grad-checkpointing` はencoderの中間活性を再計算し、メモリ使用量を抑えます。
指定しなければ通常のforward/backwardを使います。AMP・末尾batch・画像外ラベルの
無視・訓練側指標・最終checkpointの訓練側評価は既存の設定と共通です。
各foldで元のUNI2からLoRAとdecoderを初期化し、OOF側をepoch選択に使いません。

checkpointにはLoRA、decoder、入力正規化、モデル設定、学習対象症例を保存し、
大きな元UNI2重みは複製しません。元重みのSHA-256も保存し、復元時に一致を確認します。
`predict`・`evaluate`・`evaluate-train` には学習時と同じ元UNI2重みへのアクセスが必要です。
`--resume` は最終checkpointから推論・評価を再開します。
最終checkpointがないfoldは、既存と同様に最初から学習します。
LoRAのrank・alphaなどの設定は実験レジストリにも記録します。

### 大きい入力での比較（1024px）

現在利用している `wsi-toolbox` のGigaPath-Flashは `dynamic_img_size=True` です。
`--patch-size` は元画像から切り出してencoderに渡す正方形の一辺で、
ViT内部の `patch_size=16` は変わりません。画像を縮小せずに入力し、
位置埋め込みだけをtokenグリッドのサイズに合わせて補間します。
元画像の細胞の画素サイズを保ちつつ、広い範囲を一度に処理できます。

| `--patch-size` | 空間tokenグリッド | 空間token数（CLS除く） |
|---|---|---:|
| 256 | 16×16 | 256 |
| 512 | 32×32 | 1,024 |
| 768 | 48×48 | 2,304 |
| 1024 | 64×64 | 4,096 |

encoderの系列にはCLSがさらに1個加わります。現在の特徴保存・読込とdecoderは
正方形・16の倍数の入力サイズに対応します。長方形の元画像全体を一度に渡す処理はありません。
入力を大きくするとattention部分の演算量はtoken数の二乗に応じて増え、
decoderの学習メモリも増えます。抽出batchと学習batchはまず1で実行します。

```bash
# 1024pxグリッドの特徴を別の保存先に抽出
uv run python -m prostate extract --encoder gigapath-flash --device cuda \
  --patch-size 1024 --token-dir outputs/tokens-1024 --extract-batch-size 1

# 同じ1024px入力で全5foldを学習・OOF評価
uv run python -m prostate cv --encoder gigapath-flash --device cuda \
  --patch-size 1024 --token-dir outputs/tokens-1024 \
  --run-dir outputs/gigapath-1024-weighted-ce --class-weighting inverse-sqrt \
  --epochs 20 --seed 42 --n-splits 5 --batch-size 1 --halo 32
```

比較対象は256px・重み付きCEの `outputs/gigapath-weighted-ce` とします。
同じ画像・症例単位5-fold、seed 42、20 epochs、全グリッド巡回、inverse-sqrt重み付きCE、
学習率0.0001、batch size 1、halo 32で比較します。別環境でも同じデータを配置し、
両実験の `folds.csv` の割当が一致することを確認してください。
パッチが大きいほど1epochのパッチ数・更新回数は減るため、各foldの
`patches_per_epoch`・`batches_per_epoch` も併記します。
OOFと最終checkpointの訓練側評価も、その実験の入力サイズを使います。
主指標は症例平均foreground macro IoUとし、全5クラスのIoUとfold別成績を併記します。

CPUでは、事前学習済みencoderと未学習decoderに人工入力を渡し、
256・512・768・1024pxで同じ縦横サイズの5クラスlogitsが出て、値が有限であることを確認しました。
この確認には学習・精度比較・GPUメモリ測定を含みません。

### 症例を固定したholdout検証（現行の学習設定）

`holdout` コマンドは、`completed/` にある `15-1428_5_2_validation` の症例ID
`15-1428` を検証用に固定し、残りの症例でモデルを1つ学習します。
現在の32画像・23症例では、訓練31画像・22症例、holdout 1画像・1症例になります。
対象は `completed/` のJPEG・PNGペアで、外付けドライブの旧 `train/` は使いません。
同じ症例IDの別画像が追加された場合も、その症例の全画像をholdoutに割り当てます。
`--holdout-case-id` の既定値は `15-1428` で、別の症例IDも指定できます。

この `holdout` は現行の全グリッド巡回・固定epochを使い、
holdoutをcheckpointやepoch数の選択に使いません。lossの重みは訓練31画像だけから計算します。
入力サイズなどの既定値はCVと共通で、U-Net・GigaPath-Flashの両方を利用できます。

```bash
# U-Netの256px入力でholdout実験
uv run python -m prostate holdout --device cuda \
  --run-dir outputs/unet-holdout-15-1428

# GigaPath-Flashの1024px特徴を抽出（抽出済みなら再利用）
uv run python -m prostate extract --encoder gigapath-flash --device cuda \
  --patch-size 1024 --token-dir outputs/tokens-1024 --extract-batch-size 1

# GigaPath-Flashの1024px入力・重み付きCEでholdout実験
uv run python -m prostate holdout --encoder gigapath-flash --device cuda \
  --holdout-case-id 15-1428 --patch-size 1024 --token-dir outputs/tokens-1024 \
  --run-dir outputs/gigapath-1024-holdout-15-1428 --class-weighting inverse-sqrt \
  --epochs 20 --seed 42 --batch-size 1 --halo 32
```

分割と設定だけを保存する場合は、実行予定の `holdout` コマンドに `--prepare-only` を加えます。
画像・ラベルのキャッシュを準備し、encoderの読込・特徴抽出・学習は実行しません。
同じ設定のコマンドから `--prepare-only` を外せば学習を開始できます。
完了した実験の再利用には `--resume` を加えます。学習済みの最終checkpointがあれば、
推論中断後も再学習せずに続行します。最終checkpointがない未完了の学習は最初から実行し直します。
入力サイズやlossなどを変える場合は、新しい `--run-dir` を指定します。

保存先には `config.json`、`manifest.json`、画像ごとのtrain/holdout割当を記した `split.csv`、
`holdout/<画像ID>.npy`・`.png`、`holdout_images.json`、`holdout_metrics.json` を作成します。
モデル・loss設定・訓練履歴・訓練側評価は `fold_0/` に保存します。この実験で学習するモデルは1つです。
訓練側との比較は `train_metrics.json` の `holdout_primary_case_mean` などに保存します。
`evaluate --run-dir ...` と `evaluate-train --run-dir ...` で再集計・訓練側の再評価もできます。
holdoutの指標はこの1症例の結果として扱い、5-fold OOFの結果と分けて記録します。

### 旧U-Netの訓練条件による検証

`archive-holdout` は `__archive/scripts/train_all.sh` の訓練条件を検証するコマンドです。
旧コードは参照用のまま保持し、9種類のモデル・random crop・訓練処理を `prostate/archive_*.py` に移植しました。
通常のCV（`--recipe full-grid`、既定）・`holdout` は全グリッド巡回です。
`cv --recipe archive` では、同じ旧学習条件を現行の症例単位CVに適用できます。

| 項目 | `archive-holdout` の設定 |
|---|---|
| モデル | `unet11`（既定）、`unet11b/n`、`unet16`・`unet16b/n`、`albunet`・`albunet_b/n` |
| encoder | ImageNet事前学習済みVGG11/16-BNまたはResNet34。encoderを含め全体を更新 |
| 入力・batch | 768px・4（既定）。256pxなら32、512pxなら8を自動設定 |
| epochs | 30、最終checkpointを使用 |
| optimizer | SGD、learning rate 0.01、momentum 0.9、weight decay 0 |
| scheduler | 毎epoch、learning rateを0.95倍 |
| sampling | 毎回random crop。画像の選択確率は `sqrt((H-S)*(W-S))` に比例 |
| 1 epoch | `8 * Σ int((H/S)*(W/S))` 回抽出。最後のbatchも保持 |
| cropの採否 | 元PNGが全0のcropを再抽出。クラスID 0だけのcropも元PNGが非0なら使用 |
| augmentation | RGB画像とラベルの90度回転・反転。任意角度回転は旧既定と同じく無効 |
| 前処理 | 旧OpenCV入力に合わせてBGR順に変換し、ImageNetのmean/stdで正規化 |
| loss・精度 | 重みなしSoftmax→log→NLL、FP32、勾配クリッピングなし、BatchNorm |
| 推論タイル | 旧 `validate.py` と同じ最大3000pxの均等分割、中央寄せの64px倍数ゼロpadding |

0.8を出したモデル・入力サイズ・指標・データ分割は未確認です。モデルの既定値は旧 `train.py` と同じ
`unet11` としました。学習入力の既定768pxは旧検証スクリプトが参照する条件に合わせています。
データは今回の指定どおり `completed/` を使い、`15-1428` の1症例をholdout、残り31画像・22症例を訓練にします。
当時の訓練画像一覧を再現した分割ではありません。

```bash
# 分割・設定だけを確認。学習時も同じ設定・保存先を指定する
uv run python -m prostate archive-holdout --model unet11 --patch-size 768 \
  --run-dir outputs/archive-unet11-768 --prepare-only

# 旧条件で学習し、holdoutと最終モデルの訓練側を評価
uv run python -m prostate archive-holdout --model unet11 --patch-size 768 \
  --run-dir outputs/archive-unet11-768 --device cuda
```

`--patch-size 256`・`512` に変更すると既定batchも旧スクリプトの32・8になります。
`--batch-size` で明示的に上書きできます。各条件には別の `--run-dir` を使ってください。
現在の訓練31画像では、1epochの抽出数・更新回数は次のとおりです。

| 入力 | batch | random crop数/epoch | 更新回数/epoch |
|---|---:|---:|---:|
| 256px | 32 | 27,936 | 873 |
| 512px | 8 | 6,888 | 861 |
| 768px | 4 | 2,992 | 748 |

初回はImageNetの事前学習重みを取得し、既定では `outputs/cache/pretrained/` に保存します。
`--no-pretrained` は動作確認用で、旧事前学習条件との比較には使いません。

旧検証コードでは `model.eval()` が呼ばれていませんでした。このコマンドの既定は `eval` です。
そのBatchNorm挙動も再現する場合は、実行時に `--validation-mode archive-train` を指定します。
検証中に変わるrunning statisticsは処理後に戻し、保存済みモデルを変更しません。
使用したモードと推論タイルサイズを評価結果に記録します。

旧 `jac` は正解クラスの確率を全画素で合算するsoft指標、`pjac` は
`(正解画素数 + 1) / (2 * 全画素数 - 正解画素数 + 1)` です。どちらも背景を含み、
現在のforeground macro IoUとは異なります。大画像では `pjac=0.8` は正解率約88.9%に相当します。
旧コードと同様にタイルごとの指標を平均し、画像間も等重みで平均します。

- `fold_0/archive_history.csv`・`archive_history_metrics.jsonl`：学習中の旧指標、学習率、集計方法。
- `fold_0/history.csv`・`history_metrics.jsonl`：同じ学習forwardから求めた現在のクラス別指標。
- `holdout_metrics.json` の `archive_metrics.image_mean`：holdoutの旧 `jac`・`pjac` など。
- 同ファイルの `primary_case_mean`：現在のforeground macro IoU・全5クラスの指標。
- `train_metrics.json`：最終checkpointの訓練側・holdoutそれぞれの旧指標と現在の指標。

旧コードで固定されていなかった乱数seedは42で固定します。抽出不能なcrop条件ではエラーにして停止します。
移植モデル9種類の出力と旧指標の数式は旧コードと照合しました。
CPUの小規模学習で経路を確認しています。本データでの学習・0.8の再現確認は別環境で実施します。

### 現行CVで旧条件を比較する

`cv --recipe archive` は、上表のモデル・訓練・推論条件を使い、現行CVと同じ症例単位5-foldで評価します。
今回のholdout再実験（UNet11・768px・batch 8）に合わせる場合は次のコマンドです。

```bash
uv run python -m prostate cv --recipe archive \
  --model unet11 --patch-size 768 --batch-size 8 \
  --epochs 30 --learning-rate 0.01 --momentum 0.9 --lr-decay 0.95 \
  --n-splits 5 --seed 42 --device cuda \
  --run-dir outputs/unet11-768-cv
```

ImageNet事前学習、encoderを含む全体の更新、BGR＋ImageNet正規化、BatchNorm、
重みなしloss、FP32、random cropの抽出方法・8倍の抽出係数、回転・反転もholdout実験と共通です。
batchは明示しないと旧スクリプトの既定値（768pxでは4）になります。
入力画像はリサイズせず、指定したサイズで切り出します。

データ・seed・fold数が同じなら、通常のU-NetやGigaPath-FlashのCVと `folds.csv` が一致します。
`validation` という名前の画像も通常の症例割当に含めます。各foldでモデルを初期化し、
固定30 epochsの最終checkpointから、そのfoldの未学習症例だけをOOF予測します。
OOFをcheckpointの選択には使いません。

holdoutとは訓練症例数が異なるため、同じ抽出係数・epoch数でも各foldのcrop数と更新回数は変わります。
実際のパッチ数・batch数はcheckpointと `history.csv` に保存します。
通常のCV既定条件との比較では、モデル構造・事前学習・optimizer・samplingなども異なります。

推論はholdout実験と同じ `eval`・最大3000pxの均等分割が既定です。
768pxタイルで評価したholdout実験に合わせる場合は、最初から `--inference-tile-size 768` を指定します。
訓練側の最終モデル評価にも同じタイルサイズを使います。

`oof_metrics.json` に主指標の症例平均foreground macro IoU、全5クラスの指標、fold別成績、
旧 `jac`・`pjac` などを保存します。各foldの訓練履歴・訓練側評価の保存先は通常のCVと同じです。
`--fold 0` などでfoldを限定でき、`--resume` で完了foldを再利用できます。
`--prepare-only` は分割・設定の保存だけを行い、事前学習重みやGPUを読み込みません。
旧指標の再取得には `evaluate`、訓練側の再評価には `evaluate-train` を使えます。
詳細な引数は `uv run python -m prostate cv --recipe archive --help` で確認できます。

### 256px cropの開始位置を1px刻み・16px刻みで比較する

GigaPathとの融合に先立ち、UNet単独でcrop位置の制限による影響を調べます。
`--crop-start-step` は開始位置の刻み幅です。既定の `1` は従来の1px単位、
`16` は元画像の左上を原点とした16px単位で、候補位置からランダムに抽出します。
cropの大きさは両方とも256×256pxのままです。画像の縮小や16×16pxへのcropは行いません。

```bash
for crop_step in 1 16; do
  uv run python -m prostate cv --recipe archive --model unet16 \
    --patch-size 256 --batch-size 32 --crop-start-step "$crop_step" \
    --epochs 30 --learning-rate 0.01 --momentum 0.9 --lr-decay 0.95 \
    --samples-multiplier 8 --n-splits 5 --seed 42 --device cuda \
    --inference-tile-size 256 --validation-mode eval \
    --run-dir "outputs/unet16-256-crop-step${crop_step}" || break
done
```

この例ではモデル、事前学習、batch、抽出数、拡張、loss、optimizer、epoch数、fold、
推論条件を共通にし、訓練cropの開始位置だけを変更します。推論は両方とも最大256pxの均等分割です。
開始位置は各軸で `0, step, 2*step, ...` から選び、旧実装と同じ排他的上限（画像幅・高さから
cropサイズを引いた値未満）を保ちます。抽出数の計算式・画像の選択確率は同じです。

ログとcheckpointの `crop_start_step` に刻み幅を記録します。16px条件は `config.json` にも
保存し、省略された従来の設定は1px条件として扱うため、既存の1px実験を同じ条件で再開できます。
刻み幅の変更には新しい保存先を使います。再開時は同じコマンドに `--resume` を加えてください。
比較には各保存先の `oof_metrics.json` の症例平均foreground macro IoU、全5クラスのIoU、
fold別成績を使います。16px条件の有効性は本比較で確認する対象です。

### 学習完了後に推論がOOMになった場合

`archive-holdout` は全epochの学習後、holdout推論より先に `fold_0/checkpoint.pt` を保存します。
学習が768px・batch 1で完了しても、旧条件の推論タイルは最大3000pxのため、4GB GPUでメモリ不足になることがあります。
次のコマンドは最終checkpointを読み込み、推論タイルだけを768pxに変更して評価します。
optimizer・学習処理・事前学習重みのダウンロードは実行しません。

```bash
uv run python -m prostate archive-evaluate \
  --run-dir outputs/archive-unet11-768 \
  --inference-tile-size 768 --device cuda
```

既定の保存先は `outputs/archive-unet11-768/evaluation-tile768-eval-cuda/` です。
`--output-dir` で別の保存先も指定できます。元のcheckpoint・設定・訓練履歴・予測結果は変更しません。
holdoutと訓練側の最終モデル評価を、同じ推論タイルサイズ・検証モードで実行します。

- `evaluation_config.json`：元の学習設定、使用checkpoint、実際の推論設定。
- `holdout/`、`holdout_images.json`、`holdout_metrics.json`：holdout予測、旧指標、クラス別IoU。
- `fold_0/train_images.json`・`train_metrics.json`：同じ推論条件での訓練側評価。
- 保存先直下の `train_metrics.json`：訓練側とholdoutの比較。

推論タイルサイズの変更は評価条件の変更として記録します。旧3000px条件を保ってCPUで評価する場合は、
同じコマンドに `--inference-tile-size 3000 --device cpu` を指定できます。
`--validation-mode` を省略すると元の設定を引き継ぎます。
最終checkpointがない場合は、学習を開始せずエラーで終了します。

### 全パッチを1epochで巡回する学習

U-Netと凍結GigaPath-Flashの両方で、訓練用の全グリッドパッチを各epochで1回ずつ使います。
右端・下端も含め、RGBは反射padding、画像外の正解ラベルはIGNORE_INDEX（255）で埋めます。
最後のbatchが小さくても捨てません。シャッフルと拡張はseedで再現できます。
全パッチを一巡するので、大きな画像はパッチ数に応じて多く使われます。

旧方式の `--samples-per-epoch` は廃止しました。`config.json` に
`patch_sampling: "full_grid_v1"`、checkpointに `patches_per_epoch` と `batches_per_epoch`、
`history.csv` に各epochの実際の処理パッチ数・batch数を保存します。
旧ランダム抽出の実験とは設定が異なるため、新しい保存先で開始してください。

```bash
# 既存のtokensを使い、decoderを全パッチ巡回で学習
uv run python -m prostate cv --encoder gigapath-flash --device cuda \
  --run-dir outputs/gigapath-full-grid

# U-Netも同じ全パッチ巡回
uv run python -m prostate cv --device cuda --run-dir outputs/unet-full-grid
```

現在の32画像・同じfold分割・256pxグリッドでは、fold 0〜4の1epochあたりの
訓練パッチ数は順に3,368、3,282、1,923、3,393、3,630です。
20 epochsは全パッチ20巡となり、旧方式の5,120パッチ/foldより更新回数が増えます。
既存のtokenキャッシュは再利用できます。サイズや位置が完全なグリッドと一致しないキャッシュは
学習前にエラーにします。fold分割、OOF推論・評価の方法は同じです。

### 重み付きCrossEntropyの比較

`--class-weighting inverse-sqrt` で、各foldの訓練画像だけから求めた画素頻度に応じて
CrossEntropyのクラス重みを付けます。既定の `none` は従来どおりの重みなしCEです。
U-Net・GigaPath-Flashの両方に適用できます。

各クラスの訓練画素数を `n_c`、訓練総画素数を `N` とすると、重みは
`1 / sqrt(n_c / N)` に比例します。存在するクラスの重みの平均が1になるよう正規化し、
訓練側に存在しないクラスの重みは0とします。画素数には画像外のpaddingを含めません。
OOF側のラベル・画素数や診断CSVは重み計算に使いません。

```bash
# 既存tokenを使い、重み付きCEを同じ20 epochs・全パッチ巡回で比較
uv run python -m prostate cv --encoder gigapath-flash --device cuda \
  --class-weighting inverse-sqrt --run-dir outputs/gigapath-weighted-ce
```

設定の `class_weighting` は `config.json` に保存します。各foldの学習開始時に
`fold_N/loss.json` へ訓練画像・症例ID、クラス別画素数・頻度、実際に使う重み、
計算式、IGNORE_INDEX、FP32のloss計算条件を保存します。同じ情報はcheckpointの `loss` にも入ります。
重み付きCEもlossはFP32で計算し、画像外のIGNORE_INDEX（255）を除外します。

重みが変わると訓練lossの意味も変わるため、比較はOOFの
`primary_case_mean.foreground_macro_iou` と各クラスのIoUを主に使います。
評価指標の計算方法は同じで、lossのクラス重みは評価には適用しません。
重みなし実験と重み付き実験は別の `--run-dir` に保存してください。
重み設定の記録がない従来の実験は、重みなしの条件でのみ `--resume` できます。

### 訓練側のクラス別指標と履歴

U-Net・GigaPath-Flashの両方で、毎epochの `history.csv` に
`online_dice_GP5`、`online_precision_GP5`、`online_recall_GP5` など、全5クラスの
Dice・IoU・precision・recallを保存します。`history_metrics.jsonl` には各epochの混同行列、
正解・予測・正解一致の画素数も保存します。画像外のIGNORE_INDEXは集計から除外します。

この履歴は `online_training_batches_v1` という集計方法です。学習中のforward結果を使うため、
epochの途中で重みが更新され、回転・反転も含みます。既存のforwardから集計するので、
毎epochの評価用forwardは追加しません。履歴の値は、そのepoch終了時の固定モデルの成績とは異なります。

各foldの学習・OOF推論が終わった後には、最終checkpointの訓練画像を `eval()`・拡張なしで
評価します。OOFと同じ入力サイズ（既定256px）・halo付きタイル結合を使い、訓練画像の全画素を評価します。
この推論時間は追加されます。保存先は次のとおりです。

- `fold_N/train_images.json`：訓練画像ごとの混同行列・クラス別指標。
- `fold_N/train_metrics.json`：訓練側の症例平均・画像平均・全画素集計、checkpoint情報、推論条件。
- 実験直下の `train_metrics.json`：foldごとの訓練側とOOFの指標、前景macro Diceの差。

同じ画像が複数foldの訓練側に登場するため、訓練側の結果はfoldごとに表示します。
症例平均と全画素集計は分けて記録します。precisionは予測画素が0なら `null`、recallは
正解画素が0なら `null` で、平均から除外します（CSVでは空欄）。Dice・IoUは両方に
そのクラスがない場合だけ `null` です。訓練画像の予測配列は1画像分ずつ一時保存し、集計後に削除します。

既存モデルでも、再学習せずに最終checkpointの訓練側評価を追加できます。

```bash
# 全checkpointの訓練側を評価。旧ランダム抽出の実験でも利用可能
uv run python -m prostate evaluate-train --run-dir outputs/gigapath --device cuda

# foldを指定して確認。--fold は複数回指定可能
uv run python -m prostate evaluate-train --run-dir outputs/gigapath --device cuda --fold 0

# 評価レポートを別の場所に保存する場合
uv run python -m prostate evaluate-train --run-dir outputs/gigapath --device cuda \
  --output-dir outputs/gigapath/training-diagnostics
```

このコマンドは既存の重み・履歴・OOF結果を変更しません。過去のepochごとのクラス別指標は
復元せず、最終モデルの評価を保存します。部分的な評価では `complete: false` と未評価foldを記録します。
今後のCVでは自動実行し、`cv --resume` でも訓練側レポートが欠けている完了foldは
既存checkpointから補完します。checkpointが変わった場合は、古い訓練側レポートを再利用しません。
OOFをepoch選択やearly stoppingに使う処理は追加していません。

### 現行CVでの旧指標

U-Net・GigaPath-Flashの現行CVでも、旧実装の `dice`・`jac`・`pdice`・`pjac` を自動で保存します。
背景を含む5クラスを対象に、`jac` はargmax前の正解クラス確率、`pjac` はargmax後の正解画素数から
求めます。主指標は引き続き症例平均foreground macro IoUです。

- `oof_metrics.json` の `archive_metrics.image_mean`：各画像のタイル平均を、全OOF画像で等重み平均。
- 同じ場所の `archive_metrics.fold_image_means`：foldごとの画像平均。
- `oof_images.json`・`fold_N/evaluation.json` の `archive_metrics`：画像ごとのタイル平均、タイル数、有効画素数。
- `fold_N/train_metrics.json` の `archive_metrics` と実験直下の `train_metrics.json`：最終checkpointの訓練側評価とOOFの比較。
- `history.csv` の `online_archive_dice`・`online_archive_jac`・`online_archive_pdice`・`online_archive_pjac`：学習中のbatch等重み平均。詳細は `history_metrics.jsonl` の `archive_metrics`。

現行CVの推論では、各タイルの中央の採用領域だけを集計し、haloの重複・画像外のpaddingを除きます。
その領域を `tile_region: retained_core`、推論条件を `patch_size`・`halo` として画像ごとに記録します。
旧実装と同じ式・平均方法ですが、旧実装のタイル分割とは異なるため、タイルサイズなどの条件を合わせて比較してください。
訓練履歴は既存のforwardから集計し、評価用forwardを毎epoch追加することはありません。

旧指標が未保存の既存CVは、`evaluate --run-dir 保存先 --device cuda` で補完できます。
保存済みの設定・分割・最終checkpointを読み、不足画像だけOOF推論をやり直すため、
訓練時の引数を指定し直す必要はありません。GigaPathの訓練用tokenキャッシュも不要です。
旧指標まで保存済みの画像は再推論せず、未学習foldの学習も開始しません。
checkpointがないfoldは未評価として残ります。訓練設定・重み・epoch履歴は変更しません。
訓練側の旧指標は `evaluate-train`、または元と同じ訓練設定で `cv --resume` を実行すると補完できます。

`evaluate --saved-only` は保存済みの予測と指標だけを再集計します。
argmax後の予測ラベルだけから旧 `jac`・`dice` は復元できないため、確率情報がない場合は
`archive_metrics.complete: false` と不足画像を記録します。過去のepoch履歴は復元しません。

### 学習lossが非有限値になった場合

初期版（正規化なし・学習率0.001・FP16固定）では、実データのepoch 5で
lossが急増し非有限値になる事例がありました。原因の切り分けは未完了ですが、
既定値をGroupNorm・学習率0.0001・BF16優先に変更しています。
正規化とAMPの設定も `config.json` に保存し、旧条件の実験との混在を防ぎます。
旧checkpointの単画像推論は引き続き利用できます。

既存のログを残して新しい条件で開始する例です。

```bash
uv run python -m prostate cv --device cuda --run-dir outputs/unet-stable
```

AMPの影響を切り分ける場合は、別の実験名と `--no-amp` を指定します。
非有限lossでは処理を停止し、fold・epoch・batch・精度・logitsの有限性を表示します。
BF16／FP32で勾配が非有限値になった場合も、パラメータを更新せず停止します。
修正後の既定条件では、RTX 3050 Laptop GPU（4GB）で全5foldが完走しました。

### 初回OOF評価の記録

旧ランダム抽出方式の `unet-stable` は32画像・ファイル名上の23症例を対象に、seed 42、各fold 20 epochs、
1 epochあたり256パッチ、GroupNorm、学習率0.0001、BF16で実行しています。
症例平均のforeground macro Diceは **0.1701**、IoUは **0.1180** でした。
クラス別の症例平均Diceは、非腺領域0.8935、非がん0.4108、GP3 0.0787、GP4 0.1678、GP5 0です。
全foldでGP5の予測画素数は0でした。これらは開発中のベースライン評価です。

同じseedとパッチ抽出処理を再現した集計では、全foldの全20 epochsで全5クラスが
学習パッチに含まれていました。各foldの学習パッチは合計5,120枚で、GP5を1画素以上含むものは
1,089〜1,456枚、GP5が有効画素の1%以上を占めるものも628〜969枚ありました。
学習画素中のGP5の割合は0.70〜1.54%です。検証側にも全foldで全5クラスが存在します。
GP5の成績が0なのは、fold内にそのクラスが存在しなかったためではありません。

### GigaPath-Flashの重み付きCE評価（2026-11-22）

`outputs/gigapath`（通常CE）と `outputs/gigapath-weighted-ce`（inverse-sqrt重み付きCE）を比較しました。
どちらも凍結GigaPath-Flash＋TokenDecoder、32画像・23症例、seed 42の同じ症例単位5-fold、
20 epochs・全パッチ巡回です。manifestとfold割当は一致し、lossの重み設定を変更しています。

| 症例平均IoU | 通常CE | 重み付きCE |
|---|---:|---:|
| non_gland | 0.8839 | 0.8503 |
| non_cancer | 0.5380 | 0.5332 |
| GP3 | 0.3514 | 0.3682 |
| GP4 | 0.2406 | 0.2592 |
| GP5 | 0.0032 | 0.0467 |
| foreground macro IoU | 0.2890 | 0.3004 |

主指標の非背景macro IoUは5fold中4foldで改善しました。背景・非癌のIoUは低下しています。
GP5は全画素集計の再現率が1.86%→32.48%、適合率が13.73%→21.33%に上がりましたが、
誤検出は依然として多く残っています。これらは開発中のCV評価です。
lossの計算とtensor shapeを更新した構成図は
`outputs/tmp/architecture_gigapath_flash_weighted_ce.jpg` に保存しています（Git管理外）。

### 保存されるもの

```text
outputs/
├── cache/<画像ID>/<入力ファイルのfingerprint>/
│   ├── rgb.npy             # RGBのuint8配列（mmapでパッチを読み出す）
│   ├── labels.npy          # 正解クラスIDのuint8配列
│   └── sample.json         # 元ファイルのパス・サイズ・mtime、クラス画素数
└── unet-baseline/          # --run-dir で変更可能
    ├── config.json         # seed、epoch数、パッチサイズ、AMPなど
    ├── manifest.json       # 対象画像・症例ID、入力情報、キャッシュ先
    ├── folds.csv           # 画像ごとのfold、サイズ、クラス画素数
    ├── fold_0/ ... fold_4/
    │   ├── checkpoint.pt   # モデル重み、構造、設定、学習症例ID
    │   ├── loss.json       # CE設定、訓練側クラス画素数・頻度・重み
    │   ├── history.csv     # epochごとのloss、秒数、パッチ数、batch数、onlineクラス別指標
    │   ├── history_metrics.jsonl # epochごとの混同行列・画素数・online指標
    │   ├── train_images.json  # 最終checkpointの訓練画像別指標
    │   ├── train_metrics.json # 最終checkpointの訓練側集計・推論条件
    │   └── evaluation.json # そのfoldのOOF画像別評価
    ├── train_metrics.json  # foldごとの訓練側とOOFの比較
    ├── oof/<画像ID>.png    # 元サイズの予測マスク（画素値は0〜4）
    ├── oof/<画像ID>.npy    # 同じ予測のuint8配列
    ├── oof_images.json     # OOF画像別のDice・IoU・混同行列
    └── oof_metrics.json    # OOF全体の評価と未完了画像一覧
```

キャッシュは入力パス・ファイルサイズ・mtime・ラベル変換バージョンで識別し、
元データが変わった場合は別のキャッシュを作ります。RGB・ラベルのキャッシュは
合計で概ね総画素数×4バイトの容量を使います。全画像をまとめてRAMやVRAMに載せません。

### 評価の集計

主な指標は `oof_metrics.json` の `primary_case_mean` です。同じ症例の画像の
混同行列をまとめてDice・IoU・precision・recallを計算し、症例を等しい重みで平均します。
背景（ID 0）を除いた4クラスのmacro平均と、全5クラスの個別指標を記録します。
正解・予測の両方に存在しないクラスは `null` として平均から除きます。

画像平均、foldごとの症例平均とその平均・標準偏差、全画素をまとめた評価も別に保存します。
画像サイズが違うため、全画素の評価と症例平均は異なります。
一部のfoldだけが完了している場合は `complete: false` になり、全OOFの結果とは区別されます。
OOFを見ながら設定を選んだ場合、その値は開発用CV評価として扱ってください。

### OOFのサムネイル比較

保存済みのOOF結果から、定性的な確認用のJPEGを生成できます。
モデルの読み込み・学習・推論・評価指標の再計算は行わず、CPUで画像を描画します。
U-NetとGigaPath-Flashのどちらの実験にも利用できます。

```bash
# 全画像の比較カードと一覧。既定は前景macro Diceの低い順。
uv run python -m prostate thumbnails --run-dir outputs/gigapath-run

# 最初の8画像のみ、個別カードの画像の長辺を1024pxにする
uv run python -m prostate thumbnails --run-dir outputs/gigapath-run --limit 8 --max-side 1024

# 画像を指定して確認（--image-id は複数回指定可能）
uv run python -m prostate thumbnails --run-dir outputs/gigapath-run --image-id 14-0759_10_1
```

`--sort best|worst|id` で並び順、`--per-page` で一覧1枚あたりの画像数（既定8枚）、
`--output-dir` で保存先を変更できます。既定の保存先は実験フォルダ内の `thumbnails/` です。
個別カード内の各画像は長辺768px、一覧内では長辺320pxが既定です。
`--max-side` と `--contact-side` で変更できます。保存品質は `--jpeg-quality 95`、
色のにじみを抑えるため色差の間引きはなし（4:4:4）です。
表示と並び替えに使うDiceは各画像単位の値で、OOF全体の症例平均とは集計単位が異なります。

```text
outputs/gigapath-run/thumbnails/
├── sheet_001.jpg ...       # 元画像・正解・OOF予測・誤り分布の一覧
├── images/<画像ID>.jpg     # 元画像、正解、予測、正解overlay、予測overlay、誤り分布
└── index.json              # 今回生成した画像の一覧、fold、Dice、ページ名
```

表示色は非腺領域が薄い灰色、非がんが黒、GP3が青、GP4が緑、GP5が赤です。
overlayでは非腺領域を透明にして元画像を表示します。正解・予測マスクは最近傍で縮小します。
PNGは可逆圧縮なので、JPEGへの変更自体で細部は増えません。
微細な領域の確認には `--max-side` を大きくしてください。JPEGは閲覧用であり、
評価には保存済みのクラスID配列を使います。
誤り分布は元解像度で正解と予測が違う画素を数え、各表示領域内の誤分類率を
白（0%）から赤（100%）で表します。背景の誤分類も含みます。
元の画像・マスク・OOF配列・評価JSONは変更しません。

## 実験記録・比較

`collect-results` サブコマンドで、他環境から持ち込んだ結果や手元の `outputs/` を
単一のレジストリへ取り込みます。各実験の `experiment.json` を正本とし、
`experiments.csv`・`folds.csv`・`comparison.html`・`import_report.json` を生成します。
元ファイルを変更せず、画像・checkpoint・tokenキャッシュは読みません。

```bash
# SSH先から持ち込んだZIP・tar.gzを取り込む
uv run python -m prostate collect-results \
  --input prostate-summaries-20261128.zip \
  --source-id prism-gpu \
  --registry-dir outputs/experiment-registry

# 手元のoutputs配下を取り込む
uv run python -m prostate collect-results \
  --input outputs \
  --source-id local \
  --registry-dir outputs/experiment-registry
```

再取り込みは同じ `--source-id` を指定すれば `experiments/<id>.json` を
in-placeで更新します（途中→完了への更新・新しい結果の追記）。
学習設定が食い違う場合は黙って上書きせず、`<id>__rev2.json` として別ファイルに保存し、
`import_report.json` に `revisions` として記録します。
サブディレクトリの再評価（`evaluation_config.json` を持つ）は、
元の評価を保ったまま別エントリ（`<id>__eval-<sub>.json`）として追加します。
同じディレクトリ名でも `--source-id` が違えば別実験として扱います。

`comparison.html` はデータを内包した単独ファイルで、ブラウザで直接開けます。
外部通信・CDNを必要とせず、保存元環境・sampling方式・crop開始位置の刻み・
評価種別・完了状況などで並べ替え・絞り込みでき、2実験を選ぶと
方法・条件・結果の差を表示します。hold-outとCVは別評価として並べ、
単一の総合順位は作りません。

主な区別の表現（`experiment.json` の `sampling` フィールド）:

- `full_grid_v1`: 全グリッド巡回。`crop_start_step_px` は patch_size と等しい。
- `archive_random_v1`: 任意位置のランダムcrop。`crop_start_step_px` が候補の刻み（1 または 16）。
- `legacy_random_pre_v1`: 旧CV実装のランダムサンプリング（`samples_per_epoch` のみ記録）。

既存設定から確定できない項目は `unknowns` に列挙して現在値で推測補完せず、
互換処理で補完した場合はその根拠を付記します（例: `crop_start_step` が
欠けている旧archiveは、元コードの初期値である 1 を使って補完します）。

## コードとテスト

`prostate/` は `config.py`、`data.py`、`folds.py`、`model.py`、`train.py`、
`inference.py`、`metrics.py`、`pipeline.py` とCLIの `__main__.py` に分けています。
学習と推論のAMP精度の選択は `precision.py` にまとめています。
訓練foldからのクラス重み計算とCEの設定保存は `loss.py` で行います。
凍結encoderの特徴抽出は `extractor.py`、特徴からの訓練パッチ読込は `token_data.py`、
epochごとの指標記録は `training_history.py`、最終モデルの訓練側評価は `training_evaluation.py`、
OOF・holdoutの再集計と旧指標の補完は `evaluation.py` です。
OOFの比較画像は `thumbnails.py` で生成します。

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

テストではラベル色変換、症例の分離、タイルの結合、集計単位の違い、
小さな6画像・5症例での学習から全5foldのOOF保存・再開・単画像推論までを確認します。
本学習の精度や速度を測るテストではありません。

## 旧実装

`__archive/` に、旧コード・Conda環境定義・README・ライセンスを内容を変更せず保存しています。
旧実装のCLI・重みとの互換性はありません。新しいパイプラインはPNGのクラス対応を引き継いでいます。
学習データ・学習済み重みはGitに含めていません。
