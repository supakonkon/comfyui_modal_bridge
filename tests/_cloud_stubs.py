"""requests / websocket 的替身:这两个只有云端容器装,CI 不装,而 modal_app/_comfy_ws.py 顶层就 import 它们。

各测试文件共用这一份,在文件开头调用 install()。以前各补各的:test_fix_cloud 收集时放进一个**空的** requests,
test_core 看到「已经有了」就不再补,于是它的测试在 pytest 下拿不到 requests.post / HTTPError —— 单独跑又是好的。
"""
import importlib
import sys
import types


def _unmocked(*args, **kwargs):
    raise AssertionError("Unmocked requests call")      # 漏桩要响,不能悄悄放行


def install():
    """装了真模块就用真的;没装才放替身。可重复调用。"""
    for name in ("requests", "websocket"):
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            if name == "requests":
                stub.post = _unmocked
                stub.HTTPError = type("HTTPError", (OSError,), {})
            sys.modules[name] = stub
    # _comfy_ws 的 except 子句会引用到的异常类,桩上没有的话异常路径会变成 AttributeError
    ws = sys.modules["websocket"]
    for exc in ("WebSocketTimeoutException", "WebSocketConnectionClosedException", "WebSocketException"):
        if not hasattr(ws, exc):
            setattr(ws, exc, type(exc, (Exception,), {}))
