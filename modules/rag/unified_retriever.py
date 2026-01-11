"""
统一检索接口
整合AgenticRetriever和HybridRetriever的优势
"""
from typing import List, Dict, Any, Optional
from modules.rag.vector_store import get_vector_store
from modules.kg.query import get_graph_query


class UnifiedRetriever:
    """
    统一检索器
    结合Agentic和Hybrid的优势
    """

    def __init__(
        self,
        enable_agentic: bool = True,
        enable_graph: bool = False,
    ):
        """
        初始化统一检索器

        Args:
            enable_agentic: 是否启用自反检索
            enable_graph: 是否启用知识图谱查询
        """
        self.enable_agentic = enable_agentic
        self.enable_graph = enable_graph
        self.vector_store = get_vector_store()

        if enable_graph:
            self.graph_query = get_graph_query()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        reflect: bool = True,
    ) -> Dict[str, Any]:
        """
        统一检索接口

        Args:
            query: 查询文本
            top_k: 返回结果数
            reflect: 是否启用自反检索

        Returns:
            检索结果
        """
        results = {
            "query": query,
            "sources": [],
            "vector_results": [],
            "graph_results": [],
            "reflection": None,
        }

        # 1. 向量检索（基础）
        vector_results = self.vector_store.search(query, top_k=top_k)
        results["vector_results"] = vector_results

        # 2. 图谱检索（可选）
        if self.enable_graph:
            graph_results = self._graph_search(query)
            results["graph_results"] = graph_results

        # 3. 自反检索（可选）
        if self.enable_agentic and reflect:
            from modules.rag.retriever import ReflectiveRetriever

            # 评估检索质量
            quality_score = self._assess_quality(vector_results)

            if quality_score < 0.6:
                # 质量不足，进行自反优化
                reflective = ReflectiveRetriever(vector_store=self.vector_store)
                retrieval_result = reflective.retrieve_with_reflection(query)

                # 更新结果
                results["reflection"] = {
                    "original_query": retrieval_result.original_query,
                    "refined_query": retrieval_result.query,
                    "iterations": retrieval_result.iterations,
                    "is_satisfactory": retrieval_result.is_satisfactory,
                    "reflection_text": retrieval_result.reflection,
                }

                # 如果查询被优化了，使用新查询的结果
                if retrieval_result.query != query and retrieval_result.documents:
                    results["vector_results"] = retrieval_result.documents

        # 4. 融合结果
        results["sources"] = self._merge_results(
            vector_results=results["vector_results"],
            graph_results=results.get("graph_results", []),
        )

        return results

    def _graph_search(self, query: str) -> List[Dict[str, Any]]:
        """图谱搜索"""
        results = []

        # 查询图谱
        if query.lower().startswith("author:") or "作者" in query:
            # 作者查询
            author_name = query.replace("author:", "").replace("作者", "").strip()
            papers = self.graph_query.get_papers_by_author(author_name)
            for p in papers:
                results.append({
                    "type": "paper",
                    "source": "graph",
                    "data": p
                })

        # 方法查询
        method_keywords = ["transformer", "bert", "attention", "lstm", "cnn"]
        query_lower = query.lower()
        for keyword in method_keywords:
            if keyword in query_lower:
                method_info = self.graph_query.get_method_usage(keyword.title())
                if method_info:
                    results.append({
                        "type": "method",
                        "source": "graph",
                        "data": method_info
                    })
                break

        return results

    def _assess_quality(self, results: List[Dict]) -> float:
        """评估检索质量"""
        if not results:
            return 0.0

        # 基于相似度分数评估 (distance -> score)
        scores = []
        for r in results[:3]:
            distance = r.get("distance", 1.0)
            score = 1.0 - distance
            scores.append(max(0.0, min(1.0, score)))

        avg_score = sum(scores) / len(scores) if scores else 0.0

        return avg_score

    def _merge_results(
        self,
        vector_results: List[Dict],
        graph_results: List[Dict],
    ) -> List[Dict[str, Any]]:
        """融合检索结果"""
        merged = []

        # 添加向量结果
        seen_ids = set()
        for r in vector_results[:10]:
            paper_id = r.get("metadata", {}).get("paper_id", "")
            # 计算相关性分数 (1 - distance)
            distance = r.get("distance", 1.0)
            score = 1.0 - distance
            merged.append({
                "source": "vector",
                "score": max(0.0, min(1.0, score)),  # 限制在0-1范围
                "content": r.get("content", "")[:500],
                "metadata": r.get("metadata", {}),
            })
            if paper_id:
                seen_ids.add(paper_id)

        # 添加图谱结果（去重）
        for r in graph_results:
            paper_id = r.get("data", {}).get("id", "")
            if not paper_id or paper_id not in seen_ids:
                merged.append({
                    "source": "graph",
                    "score": 0.8,
                    "content": r.get("data", {}).get("title", ""),
                    "metadata": r.get("data", {}),
                })

        # 按分数排序
        merged.sort(key=lambda x: x["score"], reverse=True)

        return merged[:10]


def get_retriever(
    mode: str = "agentic",
    **kwargs
) -> UnifiedRetriever:
    """
    获取检索器（统一接口）

    Args:
        mode: 检索模式
            - "vector": 仅向量检索
            - "agentic": 向量+自反检索
            - "hybrid": 向量+图谱
            - "full": 向量+自反+图谱（最完整）
        **kwargs: 其他参数

    Returns:
        检索器实例
    """
    enable_agentic = mode in ["agentic", "full"]
    enable_graph = mode in ["hybrid", "full"]

    return UnifiedRetriever(
        enable_agentic=enable_agentic,
        enable_graph=enable_graph,
        **kwargs
    )
