"""
知识图谱构建和管理
将抽取的实体和关系构建到Neo4j中
"""
from typing import List, Dict, Any, Optional
from modules.kg.graph import get_knowledge_graph, KnowledgeGraph
from modules.kg.extractor import (
    GraphData,
    ExtractedEntity,
    ExtractedRelation,
    get_graph_extractor,
)


class GraphBuilder:
    """
    知识图谱构建器
    负责将抽取的实体和关系构建到Neo4j中
    """

    def __init__(self, kg: Optional[KnowledgeGraph] = None):
        """
        初始化构建器

        Args:
            kg: KnowledgeGraph实例，默认使用全局单例
        """
        self.kg = kg or get_knowledge_graph()
        self.extractor = get_graph_extractor()

    def add_paper_to_graph(
        self,
        paper_id: str,
        title: str,
        content: str,
    ) -> bool:
        """
        将论文添加到知识图谱

        Args:
            paper_id: 论文ID
            title: 论文标题
            content: 论文内容

        Returns:
            是否成功
        """
        # 抽取实体和关系
        graph_data = self.extractor.extract_from_paper(
            paper_id=paper_id,
            title=title,
            content=content,
        )

        # 构建到Neo4j
        return self.build_graph_data(graph_data)

    def build_graph_data(self, graph_data: GraphData) -> bool:
        """
        将图谱数据构建到Neo4j

        Args:
            graph_data: 抽取的图谱数据

        Returns:
            是否成功
        """
        try:
            # 创建实体
            entity_ids = {}
            for entity in graph_data.entities:
                node_id = self.kg.create_node(
                    label=entity.entity_type,
                    properties=entity.properties,
                )
                if node_id:
                    entity_ids[entity.name] = entity.properties.get(
                        "id",
                        entity.properties.get("name", entity.name)
                    )

            # 创建关系
            for relation in graph_data.relations:
                from_id = entity_ids.get(relation.from_entity, relation.from_entity)
                to_id = entity_ids.get(relation.to_entity, relation.to_entity)

                # 推断节点标签
                from_label = self._infer_label(relation.from_entity)
                to_label = self._infer_label(relation.to_entity)

                self.kg.create_relationship(
                    from_label=from_label,
                    from_id=from_id,
                    rel_type=relation.relation_type,
                    to_label=to_label,
                    to_id=to_id,
                    properties=relation.properties,
                )

            return True

        except Exception as e:
            print(f"⚠ 构建图谱失败: {e}")
            return False

    def _infer_label(self, entity_name: str) -> str:
        """
        根据实体名称推断节点标签

        Args:
            entity_name: 实体名称

        Returns:
            节点标签
        """
        # ArXiv论文ID格式
        if entity_name.startswith("arXiv:") or "/" in entity_name:
            return "Paper"

        # 常见格式
        if entity_name.startswith("doc_") or entity_name.startswith("local_"):
            return "Paper"

        # 默认使用Paper
        return "Paper"

    def batch_add_papers(
        self,
        papers: List[Dict[str, Any]],
    ) -> Dict[str, int]:
        """
        批量添加论文到知识图谱

        Args:
            papers: 论文列表，每篇包含 paper_id, title, content

        Returns:
            统计信息
        """
        stats = {
            "total": len(papers),
            "success": 0,
            "failed": 0,
        }

        for paper in papers:
            paper_id = paper.get("paper_id", "")
            title = paper.get("title", "")
            content = paper.get("content", paper.get("abstract", ""))

            if not paper_id or not title:
                stats["failed"] += 1
                continue

            if self.add_paper_to_graph(paper_id, title, content):
                stats["success"] += 1
            else:
                stats["failed"] += 1

        return stats

    def get_graph_summary(self) -> Dict[str, Any]:
        """
        获取图谱摘要信息

        Returns:
            图谱统计和摘要
        """
        stats = self.kg.get_statistics()

        # 获取一些示例查询结果
        summary = {
            "statistics": stats,
            "top_authors": self.kg.execute_query("""
                MATCH (a:Author)
                RETURN a.name as name, count{(a)-[:WRITES]->()} as paper_count
                ORDER BY paper_count DESC
                LIMIT 5
            """),
            "top_methods": self.kg.execute_query("""
                MATCH (m:Method)
                RETURN m.name as name, count{()-[:USES|PRESENTS]->(m)} as usage_count
                ORDER BY usage_count DESC
                LIMIT 5
            """),
        }

        return summary

    # ==================== 增量更新功能 ====================

    def paper_exists(self, paper_id: str) -> bool:
        """
        检查论文是否已存在于图谱中

        Args:
            paper_id: 论文ID

        Returns:
            是否存在
        """
        results = self.kg.execute_query(
            "MATCH (p:Paper {id: $paper_id}) RETURN count(p) > 0 as exists",
            {"paper_id": paper_id}
        )
        return results[0]["exists"] if results else False

    def update_paper(
        self,
        paper_id: str,
        title: str,
        content: str,
    ) -> bool:
        """
        更新已存在的论文（增量更新）

        Args:
            paper_id: 论文ID
            title: 论文标题
            content: 论文内容

        Returns:
            是否成功
        """
        try:
            # 删除旧的论文节点和关系
            self.delete_paper(paper_id)

            # 重新添加
            return self.add_paper_to_graph(paper_id, title, content)

        except Exception as e:
            print(f"⚠ 更新论文失败: {e}")
            return False

    def delete_paper(self, paper_id: str) -> bool:
        """
        从图谱中删除论文

        Args:
            paper_id: 论文ID

        Returns:
            是否成功
        """
        try:
            self.kg.execute_query(
                "MATCH (p:Paper {id: $paper_id}) DETACH DELETE p",
                {"paper_id": paper_id}
            )
            return True
        except Exception as e:
            print(f"⚠ 删除论文失败: {e}")
            return False

    def sync_papers(
        self,
        papers: List[Dict[str, Any]],
        mode: str = "merge",
    ) -> Dict[str, int]:
        """
        同步论文到图谱

        Args:
            papers: 论文列表
            mode: 同步模式
                - "merge": 添加新论文，跳过已存在的
                - "update": 添加新论文，更新已存在的
                - "replace": 删除所有后重新添加

        Returns:
            统计信息
        """
        stats = {
            "total": len(papers),
            "added": 0,
            "updated": 0,
            "skipped": 0,
            "failed": 0,
        }

        if mode == "replace":
            # 清空图谱（谨慎使用）
            self.kg.delete_all()
            for paper in papers:
                if self._process_single_paper(paper):
                    stats["added"] += 1
                else:
                    stats["failed"] += 1
            return stats

        for paper in papers:
            paper_id = paper.get("paper_id", "")
            title = paper.get("title", "")
            content = paper.get("content", paper.get("abstract", ""))

            if not paper_id or not title:
                stats["failed"] += 1
                continue

            exists = self.paper_exists(paper_id)

            if exists:
                if mode == "update":
                    if self.update_paper(paper_id, title, content):
                        stats["updated"] += 1
                    else:
                        stats["failed"] += 1
                else:  # merge mode
                    stats["skipped"] += 1
            else:
                if self.add_paper_to_graph(paper_id, title, content):
                    stats["added"] += 1
                else:
                    stats["failed"] += 1

        return stats

    def _process_single_paper(self, paper: Dict[str, Any]) -> bool:
        """处理单篇论文"""
        paper_id = paper.get("paper_id", "")
        title = paper.get("title", "")
        content = paper.get("content", paper.get("abstract", ""))

        if not paper_id or not title:
            return False

        return self.add_paper_to_graph(paper_id, title, content)


# ==================== 便捷函数 ====================

_graph_builder_instance: Optional[GraphBuilder] = None


def get_graph_builder(force_new: bool = False) -> GraphBuilder:
    """
    获取图谱构建器实例

    Args:
        force_new: 是否强制创建新实例

    Returns:
        GraphBuilder实例
    """
    global _graph_builder_instance

    if force_new or _graph_builder_instance is None:
        _graph_builder_instance = GraphBuilder()

    return _graph_builder_instance
