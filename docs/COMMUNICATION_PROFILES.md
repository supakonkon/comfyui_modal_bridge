# NAS→Modal 通信プロファイル（issue #8）

## 設計判断

- **境界**: Modal宛の通信は `modal_comm/child.py`（通信専用子プロセス）だけが行う。本体は
  `modal_comm` の代理オブジェクト（`sdk(cfg)` / `session(cfg)` / `open_url()` / `run_cli()`）へ依頼する。
- **IPC**: 子プロセスのstdin/stdout。`長さ + JSONヘッダ + 生バイト列` のframeを要求IDで多重化する。
  待受portもsocketファイルも作らない。ファイルはパスで、バイト列はそのまま渡し、Base64化・再圧縮しない。
- **プロセスの単位**: `(プロファイル名, endpoint, proxy認証, Modal token)` ごとに1つ。SDK sessionと接続を
  再利用し、要求がない状態が5分続けば終了する。異なる経路のsessionは共有しない。
- **直接送信の阻止** (`modal_comm/guard.py`): 子プロセスはModal SDKをimportする前に `sys.addaudithook`
  を入れる。Pythonのsocketは接続・送信・名前解決の**前**にaudit eventを出すので、選択proxy以外への
  `connect` / UDP / DNSを検出した時点でパケットを出さずにプロセスを中止する（終了コード97）。hookは
  解除できず、gRPC (grpclib)、Blob HTTP (aiohttp)、独自HTTP、CLIの全てがこの経路を通る。独自のC実装で
  通信するモジュール（uvloop、aiodns/pycares、grpcio、pycurl）はimportを拒否する。
  CLIは同じhookを入れたプロセスとしてだけ起動し、それ以外の子プロセスはローカル専用の
  `git` 読取コマンドと `uname` だけを許す。hookのない新しいinterpreterを作るmultiprocessingの
  spawn / forkserverも拒否する（forkはhookを引き継ぐ）。Windowsのproactor loopはaudit eventを出さずに
  接続するため、子プロセス内のその接続関数だけに同じ検査を入れる（Windowsは実機未確認）。
  これは自分の依存ライブラリに対する漏洩防止であり、悪意あるコードを閉じ込めるsandboxではない。
- **環境**: 本体の `os.environ` は変更しない。子プロセス用のenvから既存の `*_PROXY` と `NO_PROXY` を除き、
  選択proxyを明示し、`MODAL_DISABLE_API_PROXY=0` を設定する（`.modal.toml` の無効化設定より優先される）。
  子プロセスは起動時にも検査し、迂回設定が残っていれば何も送信せず終了する。
- **経路の固定**: 経路は `cfg` のスナップショットに含まれ、実行中の処理は途中で選択が変わっても影響を受けない。
  加えて、標準Queueと旧互換の両方のJobについて、送信前にプロファイル名を記録する（endpointと認証情報は書かない）。
  別の要求として届く poll / 取得 / 取消と、同じJob IDの再処理（結果が手元にあるときのACKを含む）は、再起動後も
  この記録の経路を使う。`BridgeClient` は同じobjectの中でJobごとに固定する。
- **経路記録の構造** (`modal_comm/jobs.py`): `config.json` と同じ場所の `communication_jobs/` に、Jobごとの独立した
  ファイル `<Job IDのSHA-256>.json`（内容は `{"profile": "<名前>"}`）を置く。書くのはComfyUI本体のプロセスだけで、
  プロセス内のlockの中で「なければ作る」を行い、ファイルは一時ファイルからのrenameで原子的に現れる。
  - 最初の記録が優先する。以後の通常処理は再利用するだけで、同じIDの再submitや並行submitも最初の経路を使う。
    送信できなかったJobの記録も消さない。書き換えるのは、復旧先でJobを確認できた `/poll` の明示的な復旧だけ。
  - 記録がないことと、壊れていて読めないことを区別する。読めないJobの通常の poll / 取得 / 取消 / 再処理は、経路を推測
    せずエラーにする（`kind: "profile"`、何も送らない）。明示的な復旧はでき、成功すれば記録も直る。他のJobには影響しない。
  - 削除は経過時間だけで決め、書いてから30日を過ぎたものを、新しいJobの記録時に消す（Modalの1回の実行は最長24時間、
    旧互換の結果の状態は終了後1時間、引き取られない出力も8日程度で整理される）。件数や `completed` では消さない。
- **記録がないJob**: 旧版で作られたJobや別の機器から送信したJobには、守るべき開始時の経路の情報がない。
  poll / 取得 / 取消は、その時点で選択されているプロファイルを使う（未選択なら何も送らない）。
- **明示的な復旧**: 自動で別経路へ移ることはない。固定した経路がproxyの問題で使えず別の有効な
  プロファイルが選択されているとき、または経路記録が読めず有効なプロファイルが選択されているとき、`/poll` は `recovery_profile` を返し、画面が確認する。同意した場合だけ
  `recovery=1` と同意したプロファイル名（`recovery_profile`）を送り、同じJob IDを観察する。固定し直すのは、復旧先がそのJobの状態を正常に返したときだけで、
  401・5xx・`not_found`・通信エラーでは変えない（同意は有効なままなので、画面は次のpollで再び試す）。
  `/cancel` も標準Queue・旧互換とも通常は固定経路を使い、失敗時に同じ条件で `recovery_profile` を返す。
  選択中の経路を使うのは `recovery: true` のときだけで、旧互換Jobの画面は確認してから、同意した名前と一緒に送る。標準QueueのJobには
  取消カードがないので、ComfyUIの中断（実行中のJobの経路）か、APIの `/cancel` を使う。取消は固定を変えない。
  結果の回収は `Modal Recover Result`、CLIは `status` / `fetch` / `cancel` が復旧操作で、
  その時点の選択を使う。どれも新しいJobを作らない。
- **同意した名前の照合**: `/poll` と `/cancel` は、`recovery_profile` が要求処理時の選択と一致しなければ、経路記録が
  読めるかどうかに関係なく、何も送らず固定も変えずに409を返す。応答の `recovery_profile` は現在の選択（復旧先にならないときは `null`）。画面が
  送る復旧要求は1回のpoll・1回の取消操作につき最大1回で、409の後は通常のpoll間隔に戻り、次のpoll（取消は次の操作）で
  現在の名前を確認し直す。名前のない復旧要求は、APIを直接使う側が「現在の選択」を指定したものとして照合せずに受け付ける。
  画面は必ず名前を付ける。
- **Setup画面**: 選択はクリック順に1件ずつ保存し、全ての結果が出た時点のラジオは最後に確定した保存結果に等しい
  （応答が失われたときは設定を読み直す。先に始めた古い読取結果では上書きしない）。失敗時もラジオを作り直さない。
  このダイアログからModalと通信する操作（デプロイ、接続テスト、ノードの一覧・削除、版の表示の更新）は最新の保存結果を
  待ち、失敗していれば保存エラーを出して開始しない。別のモードを選ぶか、有効なままのモードをもう一度押して保存が
  成功すれば、エラーが消えて開始できる（選択済みのラジオでのSpaceキーも同じ再保存になる）。保存と、応答が失われたときの
  確認の読取にはそれぞれ15秒の期限があり、確認できなければ保存失敗として表示し、再び操作できる。
- **エラーの区別**: `CommError.kind` が `profile` / `proxy` / `proxy_auth` / `blocked`（経路）、`auth`（Modal認証）、
  `connection` / `timeout` / `lost` / `modal`（その他）。deployed version不一致は従来の照合エラーのまま。
  `sent=False` は「Modalへ何も送っていない」ことが確実な場合だけで、二重submitの判定に使う。判定は要求全体に
  対して行い、redirectや再利用した接続の再試行を含めて一度でも送信が始まれば、以後の失敗は `sent=True` になる。
  POSTのredirectは追う（Modalは長い要求に303を返し、結果をGETさせる）。応答は成功・失敗とも「redirectを追ったか」
  （`.redirected`）を持ち、追った後の4xxと `{"error": ...}` は、URLが元と同じでも結果不明としてJob IDを保持する。
  追った後の正常な応答は成功。urllibを直接使う経路（単体の `bridge_client.py`、MCP→ComfyUI）も同じ。
- **伏字**: 子プロセスのエラーとCLI出力、親が出す子のstderrから、proxyのURL・ユーザー名・パスワード（URL encodeと
  Basic認証の形を含む）とModal token id / secretを除く。4文字未満の値は、文が壊れないよう独立した語のときだけ伏せる。
- **gitの設定**: SDKが使うローカル `git` には、envで `core.fsmonitor`・hook・署名検証・資格情報helper・対話的認証・
  通信を無効にして渡す。名前が任意の `filter.<name>` とsubmodule内の設定までは対象にしない。
- **対象外のキー**: Runtime Fingerprint、deploy要否、model/asset cacheのキー、要求のdigest、`remote_identity` には入れない。
  `modal_app/` と pluginのversionは変更しない（変更するとcloud redeployが必要になる）。

## 入口と移行先

| 入口 | 以前 | 移行先 |
|---|---|---|
| `integrated_client.py` Queue / 回復 / 検証 | 本体でSDK (Function, Volume) | `modal_comm.sdk(cfg)` |
| `modal_volume.py` model同期、結果取得、`<app>-meta` | 本体でSDK (Volume, Dict)、`os.environ` 書換え | `modal_comm.sdk(cfg)`。env書換えは削除 |
| `local_nodes.py` 私有node同期 | `modal_volume.get_volume` | 同上 |
| `modal_client.py` `/run` `/health` `/cancel` | 本体のaiohttp | 渡されるsessionが `modal_comm.session(cfg)` |
| `routes.py` poll / version / health / cancel / 画像URL / 平台状態 | 本体のaiohttp | `modal_comm.session(cfg)` |
| `routes.py` deploy / Secret / node同期 | 本体のPopen | `modal_comm.run_cli()`（子プロセスが起動・管理） |
| `health_client.py`、`node_sync.fetch_cloud_nodes` | 本体のurllib | `modal_comm.open_url()` |
| `bridge_client.py`（`bridge_cli.py`、`mcp_server.py` cloud modeが使用） | urllib、system proxy | `*.modal.run` / `*.modal.com` 宛は `modal_comm.open_url()` |
| `bridge_cli.py` deploy / upload-model / endpoint照会 | subprocess、SDK | `modal_comm.run_cli()` / `sdk()` |
| `deploy.py`、`sync_models.py` | subprocess、SDK | 同上 |
| `node_sync._secret_upsert_main` | CLI用プロセス内のSDK | hookを入れたCLIプロセス内でだけ実行される |

| `modal_app/pure_gpu_probe.py`（開発用のGPU smoke test） | SDK | `modal_comm.run_cli()` で自分自身を起動し直す |

別プロセスのCLIとMCP cloud modeも、NASからの通信なので同じ経路と設定を使う。MCP local modeの通信先は
ComfyUIであり、対象外。`bridge_client.py` を**単体で別の機器へコピーした場合**（隣に `modal_comm/` がない）
だけは、本リポジトリの管理外として従来どおり動く。pluginの中で `modal_comm` をimportできない場合は
エラーになり、直接通信へは切り替わらない。端末で人が直接打つ `modal ...`（`modal token new`、
`modal app logs`、`modal run snapshot_bench.py` など）はpluginを通らないので、この保護の対象外。GitHub、Danbooru、Comfy Registryへの通信も変更しない。

この表は `tests/test_comm.py::test_no_modal_entry_point_outside_the_communication_process` が検査する。

## SDK版

`modal[api-proxy-support]==1.6.4`（stable、2026-11-12公開）に固定する。proxy対応は1.5.1以降にあり、1.6.4は
Python 3.10で使える最後の系列に属する（1.7系は3.11以上が必要で、CIと利用環境の3.10を落とすことになる）。
1.6.4のソースで確認した経路:

- gRPC: `_utils/grpc_utils.py` の `ModalChannel._open_connection` → `proxy_support.create_proxied_connection`
  （python-socksが `loop.sock_connect` でproxyへ接続し、対象名はCONNECTで渡す）。
- Blob: `_utils/blob_utils.py` と `volume.py` のHTTPは全て `_utils/http_utils.py` の `ClientSessionRegistry` を通り、
  aiohttp-socksの `ProxyConnector` を使う。
- proxyが無い、`NO_PROXY` に一致する、`disable_api_proxy` が有効、のいずれかでSDKは直接接続に**落ちる**。
  そのためenvの検査だけでなくhookで止める。
- deploy時の子プロセスはローカルの `git` だけ。multiprocessingのspawnは `modal serve` だけが使う。

版を上げるときは上の経路を読み直し、CIの `modal-sdk` jobで確認する。
