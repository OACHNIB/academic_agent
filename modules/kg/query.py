"""
知识图谱查询功能
提供各种图谱查询和分析功能
"""
from typing import List, Dict, Any, Optional
from modules.kg.graph import get_knowledge_graph, KnowledgeGraph


class GraphQuery:
    """
    知识图谱查询类
    提供丰富的图谱查询功能
    """

    def __init__(self, kg: Optional[KnowledgeGraph] = None):
        """
        初始化查询器

        Args:
            kg: KnowledgeGraph实例，默认使用全局单例
        """
        self.kg = kg or get_knowledge_graph()

    # ==================== 论文相关查询 ====================

    def get_paper_by_id(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """
        根据ID获取论文

        Args:
            paper_id: 论文ID

        Returns:
            论文信息，不存在返回None
        """
        results = self.kg.execute_query(
            "MATCH (p:Paper {id: $paper_id}) RETURN p",
            {"paper_id": paper_id}
        )
        return results[0]["p"] if results else None

    def get_papers_by_author(self, author_name: str) -> List[Dict[str, Any]]:
        """
        获取作者的所有论文

        Args:
            author_name: 作者姓名

        Returns:
            论文列表
        """
        results = self.kg.execute_query(
            """
            MATCH (a:Author {name: $author_name})-[:WRITES]->(p:Paper)
            RETURN p
            ORDER BY p.title
            """,
            {"author_name": author_name}
        )
        return [r["p"] for r in results]

    def get_paper_citations(self, paper_id: str) -> List[Dict[str, Any]]:
        """
        获取论文引用的其他论文

        Args:
            paper_id: 论文ID

        Returns:
            被引用论文列表
        """
        results = self.kg.execute_query(
            """
            MATCH (p:Paper {id: $paper_id})-[:CITES]->(cited:Paper)
            RETURN cited
            ORDER BY cited.title
            """,
            {"paper_id": paper_id}
        )
        return [r["cited"] for r in results]

    def get_paper_cited_by(self, paper_id: str) -> List[Dict[str, Any]]:
        """
        获取引用该论文的其他论文

        Args:
            paper_id: 论文ID

        Returns:
            引用者论文列表
        """
        results = self.kg.execute_query(
            """
            MATCH (citer:Paper)-[:CITES]->(p:Paper {id: $paper_id})
            RETURN citer
            ORDER BY citer.title
            """,
            {"paper_id": paper_id}
        )
        return [r["citer"] for r in results]

    # ==================== 作者相关查询 ====================

    def get_author_info(self, author_name: str) -> Optional[Dict[str, Any]]:
        """
        获取作者信息

        Args:
            author_name: 作者姓名

        Returns:
            作者信息
        """
        results = self.kg.execute_query(
            """
            MATCH (a:Author {name: $author_name})
            OPTIONAL MATCH (a)-[:AFFILIATED_WITH]->(i:Institution)
            RETURN a, i.name as institution
            """,
            {"author_name": author_name}
        )
        return results[0] if results else None

    def get_coauthors(self, author_name: str) -> List[Dict[str, Any]]:
        """
        获取合作作者

        Args:
            author_name: 作者姓名

        Returns:
            合作作者及合作次数
        """
        results = self.kg.execute_query(
            """
            MATCH (a1:Author {name: $author_name})-[:WRITES]->(p:Paper)<-[:WRITES]-(a2:Author)
            WHERE a1 <> a2
            RETURN a2.name as coauthor, count(p) as collaboration_count
            ORDER BY collaboration_count DESC
            """,
            {"author_name": author_name}
        )
        return results

    def get_authors_by_institution(self, institution_name: str) -> List[Dict[str, Any]]:
        """
        获取机构的所有作者

        Args:
            institution_name: 机构名称

        Returns:
            作者列表
        """
        results = self.kg.execute_query(
            """
            MATCH (a:Author)-[:AFFILIATED_WITH]->(i:Institution {name: $institution_name})
            RETURN DISTINCT a.name as name
            ORDER BY name
            """,
            {"institution_name": institution_name}
        )
        return results

    # ==================== 方法相关查询 ====================

    def get_method_usage(self, method_name: str) -> Dict[str, Any]:
        """
        获取方法使用情况

        Args:
            method_name: 方法名称

        Returns:
            使用统计
        """
        results = self.kg.execute_query(
            """
            MATCH (m:Method {name: $method_name})
            OPTIONAL MATCH (p:Paper)-[:USES|PRESENTS]->(m)
            RETURN m.name as method, count(p) as usage_count,
                   collect(DISTINCT p.title)[..5] as example_papers
            """,
            {"method_name": method_name}
        )
        return results[0] if results else {}

    def get_similar_methods(self, method_name: str) -> List[Dict[str, Any]]:
        """
        获取相似方法（通过共同论文）

        Args:
            method_name: 方法名称

        Returns:
            相似方法列表
        """
        results = self.kg.execute_query(
            """
            MATCH (m1:Method {name: $method_name})<-[:USES|PRESENTS]-(p:Paper)-[:USES|PRESENTS]->(m2:Method)
            WHERE m1 <> m2
            RETURN m2.name as method, count(p) as shared_papers
            ORDER BY shared_papers DESC
            """,
            {"method_name": method_name}
        )
        return results

    def get_method_evolution(self, method_name: str) -> List[Dict[str, Any]]:
        """
        获取方法演化（通过IMPROVES关系）

        Args:
            method_name: 方法名称

        Returns:
            演化链
        """
        results = self.kg.execute_query(
            """
            MATCH path = (m:Method {name: $method_name})<-[:IMPROVES*]-(predecessor:Method)
            RETURN DISTINCT predecessor.name as predecessor_method
            """,
            {"method_name": method_name}
        )
        return results

    # ==================== 数据集相关查询 ====================

    def get_dataset_usage(self, dataset_name: str) -> List[Dict[str, Any]]:
        """
        获取使用某数据集的论文

        Args:
            dataset_name: 数据集名称

        Returns:
            使用论文列表
        """
        results = self.kg.execute_query(
            """
            MATCH (d:Dataset {name: $dataset_name})<-[:USES_DATASET]-(p:Paper)
            RETURN p.title as title, p.id as id
            ORDER BY title
            """,
            {"dataset_name": dataset_name}
        )
        return results

    # ==================== 概念相关查询 ====================

    def get_concept_papers(self, concept_name: str) -> List[Dict[str, Any]]:
        """
        获取提到某概念的论文

        Args:
            concept_name: 概念名称

        Returns:
            论文列表
        """
        results = self.kg.execute_query(
            """
            MATCH (c:Concept {name: $concept_name})<-[:MENTIONS]-(p:Paper)
            RETURN p.title as title, p.id as id
            ORDER BY title
            """,
            {"concept_name": concept_name}
        )
        return results

    # ==================== 路径查询 ====================

    def find_author_path(
        self,
        author1: str,
        author2: str,
        max_depth: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        查找两个作者间的合作路径

        Args:
            author1: 作者1姓名
            author2: 作者2姓名
            max_depth: 最大深度

        Returns:
            路径信息
        """
        results = self.kg.execute_query(
            f"""
            MATCH path = shortestPath(
                (a1:Author {{name: $author1}})-[*1..{max_depth}]-(a2:Author {{name: $author2}})
            )
            RETURN [node in nodes(path) | {{
                label: labels(node)[0],
                name: coalesce(node.name, node.title)
            }}] as nodes
            """,
            {"author1": author1, "author2": author2}
        )
        return results[0]["nodes"] if results else []

    # ==================== 统计分析 ====================

    def get_graph_analytics(self) -> Dict[str, Any]:
        """
        获取图谱分析统计

        Returns:
            统计分析结果
        """
        stats = {}

        # 论文统计
        stats["total_papers"] = self.kg.execute_query(
            "MATCH (p:Paper) RETURN count(p) as count"
        )[0]["count"]

        # 作者统计
        stats["total_authors"] = self.kg.execute_query(
            "MATCH (a:Author) RETURN count(a) as count"
        )[0]["count"]

        # 机构统计
        stats["total_institutions"] = self.kg.execute_query(
            "MATCH (i:Institution) RETURN count(i) as count"
        )[0]["count"]

        # 方法统计
        stats["total_methods"] = self.kg.execute_query(
            "MATCH (m:Method) RETURN count(m) as count"
        )[0]["count"]

        # 引用统计
        citation_stats = self.kg.execute_query(
            """
            MATCH (p:Paper)
            RETURN count{(p)-[:CITES]->()} as citations
            """
        )
        citations = [r["citations"] for r in citation_stats]
        if citations:
            stats["avg_citations_per_paper"] = sum(citations) / len(citations)
            stats["max_citations"] = max(citations)
        else:
            stats["avg_citations_per_paper"] = 0
            stats["max_citations"] = 0

        return stats


# ==================== 便捷函数 ====================

_graph_query_instance: Optional[GraphQuery] = None


def get_graph_query(force_new: bool = False) -> GraphQuery:
    """
    获取图谱查询器实例

    Args:
        force_new: 是否强制创建新实例

    Returns:
        GraphQuery实例
    """
    global _graph_query_instance

    if force_new or _graph_query_instance is None:
        _graph_query_instance = GraphQuery()

    return _graph_query_instance
