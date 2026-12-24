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
  `git` 読取コマンドと `uname` だけを許す。
- **環境**: 本体の `os.environ` は変更しない。子プロセス用のenvから既存の `*_PROXY` と `NO_PROXY` を除き、
  選択proxyを明示し、`MODAL_DISABLE_API_PROXY=0` を設定する（`.modal.toml` の無効化設定より優先される）。
  子プロセスは起動時にも検査し、迂回設定が残っていれば何も送信せず終了する。
- **経路の固定**: 経路は `cfg` のスナップショットに含まれる。標準QueueのJobは開始時の `cfg` を最後まで使う。
  HTTP要求が分かれる旧互換Jobは、Job IDとプロファイル名を `communication_jobs.json` に記録する。
- **対象外のキー**: Runtime Fingerprint、deploy要否、model/asset cacheのキー、`remote_identity` には入れない。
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

別プロセスのCLIとMCP cloud modeも、NASからの通信なので同じ経路と設定を使う。MCP local modeの通信先は
ComfyUIであり、対象外。`bridge_client.py` を**単体で別の機器へコピーした場合**（隣に `modal_comm/` がない）
だけは、本リポジトリの管理外として従来どおり動く。GitHub、Danbooru、Comfy Registryへの通信も変更しない。
