"""测试CLI功能"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cli.main import ConversationalCLI


def test_cli():
    """测试CLI功能"""
    cli = ConversationalCLI()

    print("=" * 60)
    print("🧪 CLI功能测试")
    print("=" * 60)

    # 测试1: 系统状态
    print("\n【测试1】系统状态")
    print("-" * 40)
    cli._show_system_status()

    # 测试2: 意图识别
    print("\n【测试2】意图识别")
    print("-" * 40)

    test_inputs = [
        "系统状态",
        "显示论文列表",
        "什么是量子计算？",
        "搜索深度学习",
        "生成综述",
        "帮助",
    ]

    for input_text in test_inputs:
        result = cli.intent_recognizer.recognize(input_text)
        print(f"输入: {input_text}")
        print(f"  意图: {result.get('intent')}")
        print(f"  置信度: {result.get('confidence', 0):.2f}")
        print(f"  需确认: {result.get('needs_confirmation', False)}")

    # 测试3: 显示论文列表
    print("\n【测试3】显示论文列表")
    print("-" * 40)
    try:
        cli.process("显示论文列表")
    except Exception as e:
        print(f"⚠️ 错误: {e}")

    print("\n" + "=" * 60)
    print("✅ 测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_cli()
