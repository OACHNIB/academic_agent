"""
编码修复模块
统一处理Windows平台的UTF-8编码问题
"""
import sys
import io

_encoding_fixed = False


def fix_encoding():
    """
    修复Windows终端编码问题
    该函数应该只在程序入口点调用一次
    """
    global _encoding_fixed

    if _encoding_fixed:
        return

    if sys.platform == "win32":
        try:
            # 重新配置stdout和stderr使用UTF-8编码
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer,
                encoding='utf-8',
                errors='replace'
            )
            sys.stderr = io.TextIOWrapper(
                sys.stderr.buffer,
                encoding='utf-8',
                errors='replace'
            )
            _encoding_fixed = True
        except Exception:
            # 如果修复失败，忽略错误
            pass
    else:
        _encoding_fixed = True


if __name__ == "__main__":
    fix_encoding()
    print("✅ 编码修复已应用")
