# Deployment / CD 運用（NAS + Modal）

対象：このforkの integrated runtime（Modal Generate / 標準ComfyUI Queue）と連携する [ComfyUI-Danbooru-Anima-Prompt](https://github.com/supakonkon/ComfyUI-Danbooru-Anima-Prompt)。開発者・自動化Agent向けの既存環境の更新手順。

## 1. 現行CDの責任分界

GitHubにpushしただけではNASやModalにデプロイされない。リポジトリの自動化はCIであり、CDは以下の運用手順で行う。

| 段階 | 入口 | 成功を判断する情報 |
|---|---|---|
| ソース確定 | GitHub mainへcommit/push | 適用対象commit SHA |
| CI | GitHub Actions（Bridge: ci.yml、Danbooru: history-ci.yml） | 対象SHAのCI成功 |
| NAS更新 | 既存custom_nodes checkoutを対象SHAへ更新 | インストールされたSHA・差分 |
| ローカル反映 | Python変更時はComfyUIコンテナ再起動、JS/UI変更時はブラウザ再読込 | 起動ログ、Node実体、GUI |
| Cloud反映（必要時のみ） | Modal Setup → Push to cloud | Deploy終了rcと実際のintegrated runtime health |
| 実生成確認（必要時のみ） | 通常Queue | 別枠の有料実機検証 |

GitHub ActionsはCPU/offline検証で、NASへのSSH更新、Cloud Deploy、有料GPU起動を行わない。Danbooruのpublish_action.ymlは手動のComfy Registry公開であり、NASへのCDではない。NASローカルに別の自動化が存在すると仮定せず、管理者の現行設定を確認する。

## 2. GitHub → NAS

両リポジトリの正本はmain。開発ブランチはレビュー・マージ後に適用SHAを確定する。相互依存する変更は両方のSHAを揃える。CIに検証を委ね、AIがローカルテストを反復する必要はない。CI未確認をGreenと報告しない。

既存のTrueNAS/Dockge環境のコンテナ名は comfy_modal、コンテナ内のcheckoutは以下。運用時に実際のmount・UID/GID・remoteを確認する。

- /opt/ComfyUI/custom_nodes/comfyui_modal_bridge → supakonkon/comfyui_modal_bridge
- /opt/ComfyUI/custom_nodes/ComfyUI-Danbooru-Anima-Prompt → supakonkon/ComfyUI-Danbooru-Anima-Prompt

以前の実行ユーザーは3000:3000。Composeのホスト側pathはDocker inspectで確認する。

### 読み取り確認（TrueNASホスト）

    sudo docker exec -i -u 3000:3000 comfy_modal sh -s <<'SH'
    set -eu
    cd /opt/ComfyUI/custom_nodes
    for d in comfyui_modal_bridge ComfyUI-Danbooru-Anima-Prompt; do
      printf '\n=== %s ===\n' "$d"
      git -C "$d" rev-parse HEAD
      git -C "$d" status --short
    done
    SH

### 適用方法

既存checkoutのoriginが対象forkであること、tracked local変更がないこと、更新対象SHAが意図したmainのcommitであることを確認する。originに資格情報が含まれる場合はログに出さない。tracked local変更は破棄せず精査し、必要な変更は正本へマージ・commitする。Git管理されていない旧導入形態ならこの手順を適用せず、既存ローカル状態を保全する。

以下は1リポジトリずつ適用する手順例。REPO・TARGET_SHAは事前に対象ディレクトリ名・承認済みの完全なcommit SHAを設定する。両方を更新する場合は双方のpreflightと適用を完了してから再起動する。無条件にmainの最新HEADへ追従しない。

    sudo docker exec -i -u 3000:3000 comfy_modal sh -s -- "$REPO" "$TARGET_SHA" <<'SH'
    set -eu
    case "$1" in
      comfyui_modal_bridge|ComfyUI-Danbooru-Anima-Prompt) ;;
      *) exit 2 ;;
    esac
    cd "/opt/ComfyUI/custom_nodes/$1"
    test -z "$(git status --porcelain --untracked-files=no)"
    git rev-parse HEAD
    git fetch origin main
    test "$(git rev-parse "$2^{commit}")" = "$2"
    git merge-base --is-ancestor "$2" FETCH_HEAD
    git checkout --detach --no-overwrite-ignore "$2"
    test "$(git rev-parse HEAD)" = "$2"
    git log -1 --format='%h %s'
    SH

- git reset --hard、git clean、既存checkoutの全置換は更新手順にしない。ローカル設定、cache、receipt、モデル、履歴、生成manifestを保持する。Bridgeの modal_app/_custom_nodes_data.py、_local_nodes_data.py、extra_model_paths.yaml はローカル生成状態でありGitの配布ファイルで置き換えない。
- requirements変更時のみ、実際のComfyUIが使うPython環境と既存依存導入経路を確認して必要分を反映する。毎回の依存再インストール、Docker rebuild、ComfyUI本体アップグレードは不要。
- Python/Node登録変更は対象ジョブ終了後、sudo docker restart comfy_modal で反映し、sudo docker logs --since 5m comfy_modal の対象部分でimport失敗がないことを確認。JS変更はブラウザCtrl+F5で再読込する。文書のみの変更ならNAS再起動もCloud Deployも不要。
- 旧Composeの起動時パッチが残っている場合は更新コードを再改変しないか確認する。既存mount、モデルパス、UID/GID、VPN経路を変更しない。

## 3. Modal Cloud Deployは必要な時だけ

| 変更内容 | Cloud Deploy |
|---|---|
| NAS側JS/UI、ローカルのタグ分類・辞書・履歴・Nodeのみ | 原則不要（クラウド実行契約が変わらない限り） |
| prompt、seed、steps等の生成設定、配備済みのGPU Tier選択 | 不要 |
| 対応済みRuntimeで使うモデル重み・参照画像の変更 | 不要。既存model/asset stagingで扱う |
| Integrated GPU Runtime / Coordinator / generation contract等のクラウド実行コード変更 | 必要 |
| Cloud ComfyUI tag、GPU Tierへのカード割当、timeout、scaledown、dynamic VRAM等のDeploy時設定変更 | 必要 |
| クラウドで実行されるcustom nodeのGit SHA/Registry version、クラウド依存変更 | 必要。Node manifestも適宜同期 |

判断根拠はバージョンバッジだけではない。現行 integrated_client.py は modal_app/video_adapters.py の SOURCES（generation_contract、tensor_codec、integrated_control、gpu_runtime、integrated_service、video_contract、video_registry、video_adapters、video_runtime と ADAPTER_MODULES の各Adapter）からcode_idを算出し、app名、Cloud ComfyUI tag、GPUマッピング、model/transfer Volume、dynamic VRAM、scaledown、timeoutと合わせてruntime_idを照合する。これは現行Integrated Runtimeの照合対象であり、クラウド依存の全変更を検出する汎用Git差分判定ではない。image/依存/manifestなどの変更も内容に基づいて判定する。新しいクラウド実行ソース・必要な構成を追加するときはFingerprintと配備対象に漏れなく含める。

### GUIでの操作

1. NASへ対象SHAを適用し、必要な再起動・ブラウザ再読込を完了。
2. 既存 Modal Setup を開き、Workspace、App、Volume、認証、GPUマッピング、Cloud ComfyUI tagを維持。必要な変更だけ明示する。
3. クラウドでも使うGit管理custom nodeが変わる場合は、対象commitがpush済みであることを確認し、既存Git-backed node sync（check_nodes / sync_nodes）とcloud manifestを照合。意図したSHAで更新する。Push to cloudだけで常にGitHub latestへ追従するとは限らない。不要なprune、他nodeのdowngrade、local_packへの変更をしない。
4. **Push to cloud** を押す。旧表示のUpdate Deploy/Deploy to Modalも既存のDeploy入口を指す。差分同期、Secret更新、modal deploy、設定保存、health検証を担う。全モデルを再Uploadする手順ではない。
5. rc=0の完了表示に加え、ログの「== ✓ Integrated runtime:」と実際のRuntime情報を確認。失敗時は根本原因を解消してから再操作する。

GitHubへのpushはModalの配備を起動しない。Push to cloudはNASに最新Gitコードを取得するボタンではない。

### Agentからの操作（既存管理API）

GUIと同じ入口は POST /modal_bridge/deploy。接続先は稼働中のNAS ComfyUI HTTP APIであり、公開Modal URLではない。リクエストbodyで既存workspaceを指定する（必須）。token_id/secretは保存済みなら省略できる。ストリーム末尾の __DEPLOY_DONE__ rc=0 を確認する。HTTP 200だけを成功と見なさない。

| API | 用途 |
|---|---|
| GET /modal_bridge/config | 脱敏された現行設定確認 |
| GET /modal_bridge/health?integrated=1 | 実Runtime・設定照合。GPUを起動しない |
| GET /modal_bridge/list_nodes | Cloudのcustom node一覧 |
| POST /modal_bridge/check_nodes | 対象workflowの必要nodeとCloud manifestの差分 |
| POST /modal_bridge/sync_nodes | 明示的なGit-backed node更新（Deployを伴う） |
| POST /modal_bridge/deploy | GUIと同じCloud Deploy |

詳細・管理認証は [API.md](../API.md)。同一ホストのloopback以外では既存の X-Modal-Bridge-Capability が必要。資格情報はローカルの既存設定から安全に利用し、チャット・コミット・実行ログに出さない。DirectのCloud API/SDK/CLI経路を新設しない。現行VPN構成を維持し、#8適用後はすべてのModal接続・Deployを同Issueの通信子プロセス経由にする。#8は別途実装する機能であり、この文書自体は導入しない。

## 4. 完了判定・失敗時

- GitHubのCI Greenはコード検証の成功であり、NAS更新・Cloud Deploy・有料GPU実行の成功を意味しない。NASの実SHAとCloudの実Runtime情報を別々に確認する。
- Modal SetupのTest connectionは GET /modal_bridge/health?integrated=1 を使用。正常時は ok: true、modal.healthy: true、integrated の実Runtime情報が返る。通常のhealthやversion badgeのみをIntegrated Runtimeの一致判定にしない。
- 502/通信エラーはRuntime不一致とは限らない。認証、ネットワーク、実デプロイ、設定、Fingerprintの差分を区別し、原因不明のままDeployを繰り返さない。Deploy失敗時は旧Cloud imageのままでも先行したSecret/私有Node等の更新が残りうる。自動rollback済みと判断しない。
- NAS反映失敗時は記録した直前HEAD・現行差分を確認して必要な切戻しを行う。Cloudの切戻しが必要な場合は既知の旧コード・対応設定・manifestを揃え既存Deploy入口を使用する。モデルVolume、Job journal、cache、receiptを削除しない。
- 通常のIntegrated Deploy/health確認は有料GPU生成を起動しない。実機生成テストは別枠で必要最小限とし、ユーザーが許可していない追加生成・反復試行を行わない。

## 参照

- [INTEGRATED_RUNTIME.md](../INTEGRATED_RUNTIME.md) — 現行Integrated Runtimeの動作契約
- [API.md](../API.md) — 管理API・認証
- [SETUP.md](../SETUP.md) — 旧経路を含むSetup操作（Integrated Runtimeの記述を優先）
- [Issue #7](https://github.com/supakonkon/comfyui_modal_bridge/issues/7) — 動画Node
- [Issue #8](https://github.com/supakonkon/comfyui_modal_bridge/issues/8) — Modal通信境界
