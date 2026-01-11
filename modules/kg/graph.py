"""
Neo4j知识图谱连接和管理
提供图数据库连接、节点创建、关系管理等功能
"""
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from config.settings import settings


class KnowledgeGraph:
    """
    知识图谱管理类
    负责Neo4j连接和基础图操作
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        """
        初始化知识图谱连接

        Args:
            uri: Neo4j URI，默认从配置读取
            user: 用户名，默认从配置读取
            password: 密码，默认从配置读取
        """
        self.uri = uri or settings.NEO4J_URI
        self.user = user or settings.NEO4J_USER
        self.password = password or settings.NEO4J_PASSWORD
        self.driver: Optional[GraphDatabase.driver] = None

    def connect(self) -> bool:
        """
        连接到Neo4j数据库

        Returns:
            是否连接成功
        """
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
            # 测试连接
            self.driver.verify_connectivity()
            return True
        except Exception as e:
            print(f"❌ Neo4j连接失败: {e}")
            print(f"   URI: {self.uri}")
            print(f"   请检查Neo4j是否运行: docker-compose up -d neo4j")
            return False

    def close(self) -> None:
        """关闭数据库连接"""
        if self.driver:
            self.driver.close()

    def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        执行Cypher查询

        Args:
            query: Cypher查询语句
            parameters: 查询参数

        Returns:
            查询结果列表
        """
        if not self.driver:
            if not self.connect():
                return []

        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [record.data() for record in result]
        except Exception as e:
            print(f"⚠ 查询执行失败: {e}")
            return []

    def create_node(
        self,
        label: str,
        properties: Dict[str, Any],
    ) -> Optional[str]:
        """
        创建节点

        Args:
            label: 节点标签（如Paper, Author, Method等）
            properties: 节点属性

        Returns:
            节点ID，失败返回None
        """
        # 确保有id属性
        if "id" not in properties:
            properties = dict(properties)
            properties["id"] = properties.get("paper_id", properties.get("name", ""))

        query = f"""
        MERGE (n:{label} {{id: $id}})
        ON CREATE SET n = $properties
        ON MATCH SET n += $properties
        RETURN elementId(n) as node_id
        """

        results = self.execute_query(query, {
            "id": properties["id"],
            "properties": properties
        })
        return results[0]["node_id"] if results else None

    def create_relationship(
        self,
        from_label: str,
        from_id: str,
        rel_type: str,
        to_label: str,
        to_id: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        创建关系

        Args:
            from_label: 起始节点标签
            from_id: 起始节点ID
            rel_type: 关系类型（如CITES, USES, WRITES等）
            to_label: 目标节点标签
            to_id: 目标节点ID
            properties: 关系属性

        Returns:
            是否成功
        """
        query = f"""
        MATCH (a:{from_label} {{id: $from_id}})
        MATCH (b:{to_label} {{id: $to_id}})
        MERGE (a)-[r:{rel_type}]->(b)
        """

        if properties:
            query += " ON CREATE SET r = $props ON MATCH SET r += $props"

        results = self.execute_query(query, {
            "from_id": from_id,
            "to_id": to_id,
            "props": properties or {}
        })
        return len(results) > 0

    def delete_all(self) -> bool:
        """
        清空数据库（谨慎使用）

        Returns:
            是否成功
        """
        query = "MATCH (n) DETACH DELETE n"
        results = self.execute_query(query)
        return len(results) >= 0

    def get_statistics(self) -> Dict[str, int]:
        """
        获取图谱统计信息

        Returns:
            统计信息字典
        """
        stats = {}

        # 统计各类型节点数量
        label_counts = self.execute_query("""
            MATCH (n)
            RETURN labels(n)[0] as label, count(n) as count
            ORDER BY count DESC
        """)

        for row in label_counts:
            stats[f"{row['label']}_count"] = row['count']

        # 统计关系总数
        rel_count = self.execute_query("MATCH ()-[r]->() RETURN count(r) as count")
        stats['relationship_count'] = rel_count[0]['count'] if rel_count else 0

        return stats

    def find_shortest_path(
        self,
        from_label: str,
        from_id: str,
        to_label: str,
        to_id: str,
        max_depth: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        查找两个节点间的最短路径

        Args:
            from_label: 起始节点标签
            from_id: 起始节点ID
            to_label: 目标节点标签
            to_id: 目标节点ID
            max_depth: 最大深度

        Returns:
            路径节点列表
        """
        query = f"""
        MATCH path = shortestPath(
            (a:{from_label} {{id: $from_id}})-[*1..{max_depth}]-(b:{to_label} {{id: $to_id}})
        )
        RETURN [node in nodes(path) | {{
            label: labels(node)[0],
            id: node.id,
            name: coalesce(node.name, node.title, node.id)
        }}] as nodes
        """

        results = self.execute_query(query, {
            "from_id": from_id,
            "to_id": to_id,
        })

        return results[0]["nodes"] if results else []


# ==================== 全局单例 ====================

_kg_instance: Optional[KnowledgeGraph] = None


def get_knowledge_graph(
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    force_new: bool = False,
) -> KnowledgeGraph:
    """
    获取知识图谱实例（单例模式）

    Args:
        uri: Neo4j URI
        user: 用户名
        password: 密码
        force_new: 是否强制创建新实例

    Returns:
        KnowledgeGraph实例
    """
    global _kg_instance

    if force_new or _kg_instance is None:
        _kg_instance = KnowledgeGraph(uri=uri, user=user, password=password)
        _kg_instance.connect()

    return _kg_instance
