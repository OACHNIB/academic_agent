"""测试 CLI 搜索功能（带翻译）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cli.main import ConversationalCLI


def test_chinese_search():
    """测试中文搜索翻译"""
    cli = ConversationalCLI()

    print("=" * 60)
    print("🧪 CLI 中文搜索测试")
    print("=" * 60)

    # 测试1: 检测中文
    print("\n【测试1】中文检测")
    test_cases = [
        "图神经网络",
        "graph neural networks",
        "深度学习",
        "量子计算",
    ]
    for text in test_cases:
        is_chinese = cli._is_chinese(text)
        print(f"  '{text}': {'中文' if is_chinese else '英文'}")

    # 测试2: 翻译功能
    print("\n【测试2】查询翻译")
    queries_to_translate = ["图神经网络", "深度学习"]

    for query in queries_to_translate:
        print(f"\n  原始: {query}")
        translated = cli._translate_query(query, to_english=True)
        print(f"  翻译: {translated}")

    # 测试3: 模拟搜索流程
    print("\n【测试3】模拟 ArXiv 搜索流程")
    query = "图神经网络"
    print(f"  用户查询: {query}")

    if cli._is_chinese(query):
        search_query = cli._translate_query(query, to_english=True)
        print(f"  搜索查询: {search_query}")
    else:
        search_query = query

    print(f"  将使用 '{search_query}' 搜索 ArXiv")

    print("\n" + "=" * 60)
    print("✅ 测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_chinese_search()
