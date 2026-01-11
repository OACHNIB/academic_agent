"""
反思式检索器模块
实现自我反思和优化的智能检索
"""
import re
import json
from typing import List, Dict, Optional, Any, Tuple

from core.llm import get_llm
from modules.rag.vector_store import VectorStore, get_vector_store
from config.prompts import get_prompt_template


class RetrievalResult:
    """
    检索结果数据类
    """
    def __init__(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        is_satisfactory: bool = False,
        reflection: str = "",
        iterations: int = 1,
        original_query: str = "",
    ):
        self.query = query
        self.original_query = original_query or query
        self.documents = documents
        self.is_satisfactory = is_satisfactory
        self.reflection = reflection
        self.iterations = iterations

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "query": self.query,
            "original_query": self.original_query,
            "documents": self.documents,
            "is_satisfactory": self.is_satisfactory,
            "reflection": self.reflection,
            "iterations": self.iterations,
            "document_count": len(self.documents),
        }


class ReflectiveRetriever:
    """
    反思式检索器
    通过自我反思优化检索结果
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        max_iterations: int = 3,
        top_k: int = 5,
        min_score_threshold: float = 0.7,
        enable_translation: bool = True,
    ):
        """
        初始化反思式检索器

        Args:
            vector_store: 向量存储实例
            max_iterations: 最大反思迭代次数
            top_k: 每次检索返回的结果数
            min_score_threshold: 最小相关性分数阈值
            enable_translation: 是否启用查询翻译（中英文互译）
        """
        self.vector_store = vector_store or get_vector_store()
        self.max_iterations = max_iterations
        self.top_k = top_k
        self.min_score_threshold = min_score_threshold
        self.enable_translation = enable_translation
        self.llm = get_llm(temperature=0.3)

    def _is_chinese(self, text: str) -> bool:
        """检测文本是否包含中文"""
        return bool(re.search(r'[\u4e00-\u9fff]', text))

    def _translate_query(self, query: str, to_english: bool = True) -> str:
        """
        翻译查询（中英文互译）

        Args:
            query: 原始查询
            to_english: 是否翻译为英文

        Returns:
            翻译后的查询
        """
        target_lang = "英文" if to_english else "中文"

        prompt = f"""请将以下查询翻译为{target_lang}，要求：
1. 保持原意不变
2. 使用学术专业术语
3. 简洁准确
4. 只返回翻译结果，不要解释

原始查询：{query}

翻译："""

        try:
            translated = self.llm.invoke(
                message=prompt,
                system_prompt=f"你是一个专业的学术翻译专家，擅长中英文学术术语翻译。",
            )
            return translated.strip()
        except Exception as e:
            print(f"⚠️ 翻译失败: {e}")
            return query

    def retrieve_with_reflection(
        self,
        query: str,
        context: Optional[str] = None,
    ) -> RetrievalResult:
        """
        带反思的检索

        Args:
            query: 用户查询
            context: 额外上下文信息

        Returns:
            检索结果
        """
        original_query = query
        current_query = query

        # 语言检测和翻译
        if self.enable_translation:
            is_chinese = self._is_chinese(query)
            if is_chinese:
                print(f"🌐 检测到中文查询，翻译为英文...")
                current_query = self._translate_query(query, to_english=True)
                print(f"   原始查询: {query}")
                print(f"   翻译结果: {current_query}")

        iteration = 0
        history = []

        while iteration < self.max_iterations:
            iteration += 1

            # 执行检索
            documents = self._retrieve(current_query, self.top_k)

            # 反思评估
            reflection, should_continue = self._reflect(
                original_query=original_query,
                current_query=current_query,
                documents=documents,
                context=context,
                iteration=iteration,
                history=history,
            )

            # 记录历史
            history.append({
                "iteration": iteration,
                "query": current_query,
                "document_count": len(documents),
                "reflection": reflection,
            })

            # 判断是否满意
            if not should_continue:
                return RetrievalResult(
                    query=current_query,
                    original_query=original_query,
                    documents=documents,
                    is_satisfactory=True,
                    reflection=reflection,
                    iterations=iteration,
                )

            # 生成新的查询词
            new_query = self._generate_new_query(
                original_query=original_query,
                current_query=current_query,
                reflection=reflection,
                documents=documents,
            )

            if new_query == current_query:
                # 查询没有变化，停止
                break

            current_query = new_query

        # 达到最大迭代次数
        return RetrievalResult(
            query=current_query,
            original_query=original_query,
            documents=documents,
            is_satisfactory=False,
            reflection=f"达到最大迭代次数({self.max_iterations})，停止检索",
            iterations=iteration,
        )

    def _retrieve(
        self,
        query: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        执行基础检索

        Args:
            query: 查询文本
            top_k: 返回结果数

        Returns:
            检索到的文档列表
        """
        results = self.vector_store.search(query, top_k=top_k)

        # 过滤低相关性结果
        filtered = [
            r for r in results
            if r.get('distance', 1.0) < (1 - self.min_score_threshold)
        ]

        return filtered

    def _reflect(
        self,
        original_query: str,
        current_query: str,
        documents: List[Dict[str, Any]],
        context: Optional[str],
        iteration: int,
        history: List[Dict],
    ) -> Tuple[str, bool]:
        """
        反思当前检索结果

        Args:
            original_query: 原始查询
            current_query: 当前查询
            documents: 检索到的文档
            context: 额外上下文
            iteration: 当前迭代次数
            history: 检索历史

        Returns:
            (反思内容, 是否应该继续)
        """
        # 构建文档摘要
        doc_summary = self._summarize_documents(documents)

        # 构建反思提示词
        prompt = f"""请评估以下检索结果是否能够回答用户问题。

用户问题：{original_query}
当前查询词：{current_query}
迭代次数：{iteration}

检索到的文档摘要：
{doc_summary}

检索结果数量：{len(documents)}

请评估：
1. 这些文档是否直接回答了用户问题？
2. 是否需要调整搜索策略？

回答格式：
- 相关性评分（1-10）：数字
- 是否需要重新搜索（是/否）：是或否
- 评估说明：简短说明

如果相关性评分 >= 7 或已检索3次以上，回答"否"（不需要重新搜索）。
"""

        response = self.llm.invoke(
            message=prompt,
            system_prompt="你是一个检索评估专家，负责判断检索结果的质量。",
        )

        # 解析响应
        is_satisfactory = self._parse_reflection_response(response)

        return response, not is_satisfactory

    def _generate_new_query(
        self,
        original_query: str,
        current_query: str,
        reflection: str,
        documents: List[Dict[str, Any]],
    ) -> str:
        """
        生成优化的查询词

        Args:
            original_query: 原始查询
            current_query: 当前查询
            reflection: 反思内容
            documents: 当前文档

        Returns:
            新的查询词
        """
        doc_summary = self._summarize_documents(documents)

        prompt = f"""基于以下信息，生成优化后的搜索查询词。

原始问题：{original_query}
当前查询词：{current_query}

检索评估：
{reflection}

当前检索到的内容摘要：
{doc_summary}

请生成：
1. 一个更精确的搜索查询词
2. 应该能找到更相关的内容
3. 只返回查询词本身，不要解释

查询词："""

        new_query = self.llm.invoke(
            message=prompt,
            system_prompt="你是一个搜索优化专家，擅长生成精确的搜索查询词。",
        )

        # 清理响应
        new_query = new_query.strip().strip('"\'')

        # 如果太长，截断
        if len(new_query) > 200:
            new_query = new_query[:200].rsplit(" ", 1)[0]

        return new_query if new_query else current_query

    def _summarize_documents(self, documents: List[Dict[str, Any]]) -> str:
        """
        汇总文档内容

        Args:
            documents: 文档列表

        Returns:
            文档摘要
        """
        if not documents:
            return "未找到相关文档"

        summary_parts = []
        for i, doc in enumerate(documents[:5], 1):  # 最多显示5个
            content = doc.get('content', '')[:200]
            metadata = doc.get('metadata', {})
            title = metadata.get('title', '无标题')
            summary_parts.append(f"{i}. {title}\n   内容: {content}...")

        return "\n\n".join(summary_parts)

    def _parse_reflection_response(self, response: str) -> bool:
        """
        解析反思响应，判断是否满意

        Args:
            response: LLM响应

        Returns:
            是否满意
        """
        # 查找评分
        score_match = re.search(r'相关性评分[：:]\s*(\d+)', response)
        if score_match:
            score = int(score_match.group(1))
            return score >= 7

        # 查找是否继续
        continue_match = re.search(r'是否需要重新搜索[：:]\s*(是|否)', response)
        if continue_match:
            return continue_match.group(1) == "否"

        # 查找关键词
        if any(word in response for word in ["满意", "足够", "不需要", "可以回答"]):
            return True
        if any(word in response for word in ["不满意", "需要", "不够", "重新"]):
            return False

        # 默认为满意
        return True

    def batch_retrieve(
        self,
        queries: List[str],
        context: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """
        批量检索

        Args:
            queries: 查询列表
            context: 上下文

        Returns:
            检索结果列表
        """
        results = []
        for query in queries:
            result = self.retrieve_with_reflection(query, context)
            results.append(result)
        return results


class HybridRetriever:
    """
    混合检索器
    结合向量检索和关键词检索
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        vector_weight: float = 0.7,
    ):
        """
        初始化混合检索器

        Args:
            vector_store: 向量存储
            vector_weight: 向量检索权重（0-1）
        """
        self.vector_store = vector_store or get_vector_store()
        self.vector_weight = vector_weight
        self.llm = get_llm(temperature=0.3)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数

        Returns:
            检索结果
        """
        # 向量检索
        vector_results = self.vector_store.search(query, top_k=top_k * 2)

        # 使用LLM重新排序
        reranked = self._rerank(query, vector_results, top_k)

        return reranked

    def _rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        使用LLM重新排序

        Args:
            query: 查询
            documents: 文档列表
            top_k: 返回数量

        Returns:
            重排序后的文档
        """
        if not documents:
            return []

        # 构建文档列表
        doc_list = []
        for i, doc in enumerate(documents):
            content = doc.get('content', '')[:300]
            doc_list.append(f"{i+1}. {content}")

        docs_text = "\n\n".join(doc_list)

        prompt = f"""请评估以下文档与查询的相关性，并排序。

查询：{query}

文档列表：
{docs_text}

请按相关性从高到低排序，返回文档编号（用逗号分隔），例如：1,3,5,2,4
只返回最相关的{min(top_k, len(documents))}个文档编号。"""

        response = self.llm.invoke(
            message=prompt,
            system_prompt="你是一个信息检索专家，擅长评估文档相关性。",
        )

        # 解析排序结果
        try:
            indices = self._parse_rerank_response(response)
            # 重新排序
            reranked = []
            for idx in indices:
                if 0 <= idx < len(documents):
                    reranked.append(documents[idx])
            return reranked
        except:
            # 解析失败，返回原结果
            return documents[:top_k]

    def _parse_rerank_response(self, response: str) -> List[int]:
        """解析重排序响应"""
        # 提取数字
        numbers = re.findall(r'\d+', response)
        # 转换为0-based索引
        indices = [int(n) - 1 for n in numbers if int(n) > 0]
        return indices


# ==================== 便捷函数 ====================

_retriever_cache: Optional[ReflectiveRetriever] = None


def get_reflective_retriever(
    vector_store: Optional[VectorStore] = None,
    embedding_provider: str = "huggingface",
    embedding_model_name: Optional[str] = "paraphrase-multilingual-mpnet-base-v2",
    force_new: bool = False,
) -> ReflectiveRetriever:
    """
    获取反思式检索器单例

    Args:
        vector_store: 向量存储（如果不提供，使用多语言模型创建）
        embedding_provider: 嵌入模型提供商
        embedding_model_name: 嵌入模型名称（HuggingFace）
        force_new: 是否强制创建新实例

    Returns:
        检索器实例
    """
    global _retriever_cache

    if force_new or _retriever_cache is None:
        if vector_store is None:
            # 使用多语言模型创建新的向量存储
            vector_store = get_vector_store(
                embedding_provider=embedding_provider,
                embedding_model_name=embedding_model_name,
                force_new=True,
            )
        _retriever_cache = ReflectiveRetriever(vector_store=vector_store)

    return _retriever_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试反思式检索器...")

    # 确保有向量数据
    store = get_vector_store()
    stats = store.get_stats()
    print(f"\n📊 向量库状态: {stats['total_documents']} 个文档")

    if stats['total_documents'] == 0:
        print("⚠️ 向量库为空，请先运行: python tests/test_stage2.py")
        exit(1)

    # 测试反思式检索
    print("\n📝 测试1: 反思式检索")
    retriever = get_reflective_retriever()

    query = "神经网络如何处理图结构数据"
    print(f"🔍 查询: {query}")

    result = retriever.retrieve_with_reflection(query)

    print(f"\n📊 检索结果:")
    print(f"   最终查询: {result.query}")
    print(f"   迭代次数: {result.iterations}")
    print(f"   是否满意: {result.is_satisfactory}")
    print(f"   找到文档: {len(result.documents)} 个")

    if result.reflection:
        print(f"   反思: {result.reflection[:200]}...")

    print("\n✅ 反思式检索器测试完成！")
