"""
RAG+知识图谱融合查询
结合向量检索和图谱查询，提供更智能的问答
"""
from typing import List, Dict, Any, Optional
from modules.rag.vector_store import get_vector_store
from modules.kg.query import get_graph_query
from modules.kg.graph import get_knowledge_graph
from core.llm import get_llm


class HybridRetriever:
    """
    混合检索器
    结合向量检索和图谱查询
    """

    def __init__(self):
        """初始化混合检索器"""
        self.vector_store = get_vector_store()
        self.graph_query = get_graph_query()
        self.kg = get_knowledge_graph()
        self.llm = get_llm(temperature=0.5)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_vector: bool = True,
        use_graph: bool = True,
    ) -> Dict[str, Any]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数
            use_vector: 是否使用向量检索
            use_graph: 是否使用图谱查询

        Returns:
            检索结果
        """
        results = {
            "query": query,
            "vector_results": [],
            "graph_results": [],
            "combined_results": [],
        }

        # 向量检索
        if use_vector:
            vector_results = self.vector_store.search(query, top_k=top_k)
            results["vector_results"] = vector_results

        # 图谱查询
        if use_graph:
            graph_results = self._graph_search(query)
            results["graph_results"] = graph_results

        # 融合结果
        if use_vector and use_graph:
            results["combined_results"] = self._merge_results(
                vector_results=results.get("vector_results", []),
                graph_results=results.get("graph_results", []),
            )

        return results

    def _graph_search(self, query: str) -> List[Dict[str, Any]]:
        """
        图谱搜索

        Args:
            query: 查询文本

        Returns:
            图谱查询结果
        """
        results = []

        # 尝试匹配作者查询
        author_papers = self._search_by_pattern(query, self.graph_query.get_papers_by_author)
        if author_papers:
            results.extend([
                {"type": "paper", "source": "graph", "data": p}
                for p in author_papers
            ])

        # 尝试匹配方法查询
        method_match = self._extract_method_name(query)
        if method_match:
            method_info = self.graph_query.get_method_usage(method_match)
            if method_info:
                results.append({
                    "type": "method",
                    "source": "graph",
                    "data": method_info
                })

        # 尝试匹配概念查询
        concept_match = self._extract_concept(query)
        if concept_match:
            concept_papers = self.graph_query.get_concept_papers(concept_match)
            if concept_papers:
                results.extend([
                    {"type": "paper", "source": "graph", "data": p}
                    for p in concept_papers
                ])

        return results

    def _search_by_pattern(
        self,
        query: str,
        search_func,
    ) -> Optional[List[Dict]]:
        """根据模式搜索"""
        # 尝试从查询中提取潜在的名字
        words = query.split()

        for word in words:
            if word[0].isupper():  # 可能是人名
                result = search_func(word)
                if result:
                    return result

        return None

    def _extract_method_name(self, query: str) -> Optional[str]:
        """从查询中提取方法名"""
        # 常见方法关键词
        method_keywords = ["transformer", "BERT", "GPT", "LSTM", "CNN", "RNN",
                          "attention", "neural network", "machine learning"]

        query_lower = query.lower()
        for keyword in method_keywords:
            if keyword in query_lower:
                return keyword.title()

        return None

    def _extract_concept(self, query: str) -> Optional[str]:
        """从查询中提取概念"""
        # 简化实现：返回整个查询
        return query if len(query) < 50 else None

    def _merge_results(
        self,
        vector_results: List[Dict],
        graph_results: List[Dict],
    ) -> List[Dict[str, Any]]:
        """
        融合向量检索和图谱查询结果

        Args:
            vector_results: 向量检索结果
            graph_results: 图谱查询结果

        Returns:
            融合后的结果
        """
        merged = []

        # 添加向量检索结果
        for i, result in enumerate(vector_results):
            merged.append({
                "rank": i,
                "source": "vector",
                "score": result.get("score", 0.0),
                "content": result.get("content", "")[:500],
                "metadata": result.get("metadata", {}),
            })

        # 添加图谱查询结果（去重）
        seen_ids = set(
            r.get("metadata", {}).get("paper_id", "")
            for r in vector_results
        )

        for result in graph_results:
            paper_id = result.get("data", {}).get("id", "")
            if paper_id and paper_id not in seen_ids:
                merged.append({
                    "rank": len(merged),
                    "source": "graph",
                    "score": 0.8,  # 图谱结果默认高分
                    "content": result.get("data", {}).get("title", ""),
                    "metadata": result.get("data", {}),
                })

        # 按分数排序
        merged.sort(key=lambda x: x["score"], reverse=True)

        return merged[:10]

    def answer_with_context(
        self,
        question: str,
        top_k: int = 5,
        use_hybrid: bool = True,
    ) -> str:
        """
        基于混合检索回答问题

        Args:
            question: 用户问题
            top_k: 检索结果数
            use_hybrid: 是否使用混合检索

        Returns:
            答案
        """
        # 检索相关内容
        if use_hybrid:
            retrieval = self.retrieve(question, top_k=top_k)
        else:
            vector_results = self.vector_store.search(question, top_k=top_k)
            retrieval = {
                "vector_results": vector_results,
                "combined_results": [
                    {
                        "source": "vector",
                        "score": r.get("score", 0.0),
                        "content": r.get("content", "")[:500],
                        "metadata": r.get("metadata", {}),
                    }
                    for r in vector_results
                ]
            }

        # 构建上下文
        context_parts = []

        # 添加向量检索内容
        for result in retrieval.get("vector_results", [])[:3]:
            metadata = result.get("metadata", {})
            title = metadata.get("title", "未知")
            content = result.get("content", "")[:300]
            context_parts.append(f"论文: {title}\n内容: {content}")

        # 添加图谱查询信息
        if retrieval.get("graph_results"):
            context_parts.append("\n相关知识图谱信息:")
            for result in retrieval.get("graph_results", [])[:3]:
                if result.get("type") == "method":
                    data = result.get("data", {})
                    context_parts.append(
                        f"方法: {data.get('method', 'N/A')}, "
                        f"使用次数: {data.get('usage_count', 0)}"
                    )

        context = "\n\n".join(context_parts)

        # 生成答案
        prompt = f"""基于以下检索到的信息回答用户问题。

【问题】
{question}

【检索到的信息】
{context}

请提供准确、详细的答案，如果信息不足，请如实说明。"""

        response = self.llm.invoke(
            message=prompt,
            system_prompt="你是一位学术研究助手，擅长根据检索到的论文和知识图谱信息回答问题。"
        )

        return response


# ==================== 便捷函数 ====================

_hybrid_retriever_instance: Optional[HybridRetriever] = None


def get_hybrid_retriever(force_new: bool = False) -> HybridRetriever:
    """
    获取混合检索器实例

    Args:
        force_new: 是否强制创建新实例

    Returns:
        HybridRetriever实例
    """
    global _hybrid_retriever_instance

    if force_new or _hybrid_retriever_instance is None:
        _hybrid_retriever_instance = HybridRetriever()

    return _hybrid_retriever_instance
