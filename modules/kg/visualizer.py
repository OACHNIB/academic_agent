"""
知识图谱可视化
提供图谱可视化功能，生成HTML可交互图表
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime


class GraphVisualizer:
    """
    知识图谱可视化器
    生成HTML交互式可视化
    """

    def __init__(self):
        """初始化可视化器"""

    def generate_html(
        self,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        title: str = "Knowledge Graph",
    ) -> str:
        """
        生成可视化HTML

        Args:
            nodes: 节点列表，每项包含 id, label, type 等
            edges: 边列表，每项包含 from, to, label 等
            title: 图表标题

        Returns:
            HTML字符串
        """
        # 准备节点数据
        nodes_json = []
        for node in nodes:
            nodes_json.append({
                "id": node.get("id", node.get("name", "")),
                "label": node.get("label", node.get("name", ""))[:20],
                "title": node.get("label", node.get("name", "")),
                "group": node.get("type", "unknown"),
            })

        # 准备边数据
        edges_json = []
        for edge in edges:
            edges_json.append({
                "from": edge.get("from", ""),
                "to": edge.get("to", ""),
                "title": edge.get("relation", edge.get("label", "")),
                "label": edge.get("label", ""),
            })

        # 生成HTML
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style type="text/css">
        #mynetwork {{
            width: 100%;
            height: 800px;
            border: 1px solid lightgray;
        }}
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
        }}
        h1 {{
            color: #333;
        }}
        .info {{
            margin: 10px 0;
            padding: 10px;
            background: #f5f5f5;
            border-radius: 5px;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="info">
        <strong>节点数量:</strong> {len(nodes_json)} |
        <strong>关系数量:</strong> {len(edges_json)} |
        <strong>生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    </div>
    <div id="mynetwork"></div>
    <script type="text/javascript">
        var nodes = new vis.DataSet({str(nodes_json).replace("'", '"')});
        var edges = new vis.DataSet({str(edges_json).replace("'", '"')});

        var container = document.getElementById('mynetwork');
        var data = {{
            nodes: nodes,
            edges: edges
        }};

        var options = {{
            nodes: {{
                shape: 'dot',
                size: 16,
                font: {{
                    size: 14
                }},
                borderWidth: 2,
                shadow: true
            }},
            edges: {{
                width: 2,
                smooth: {{
                    type: 'continuous'
                }},
                arrows: {{
                    to: {{
                        enabled: true,
                        scaleFactor: 1
                    }}
                }}
            }},
            groups: {{
                Paper: {{ color: '#4CAF50', shape: 'box' }},
                Author: {{ color: '#2196F3', shape: 'ellipse' }},
                Institution: {{ color: '#FF9800', shape: 'diamond' }},
                Method: {{ color: '#9C27B0', shape: 'hexagon' }},
                Dataset: {{ color: '#F44336', shape: 'star' }},
                Concept: {{ color: '#00BCD4', shape: 'triangle' }},
                Venue: {{ color: '#795548', shape: 'square' }},
                unknown: {{ color: '#9E9E9E' }}
            }},
            physics: {{
                stabilization: true,
                barnesHut: {{
                    gravitationalConstant: -2000,
                    springConstant: 0.04,
                    springLength: 95
                }}
            }},
            interaction: {{
                hover: true,
                tooltipDelay: 200,
                zoomInView: 0.5
            }}
        }};

        var network = new vis.Network(container, data, options);
    </script>
</body>
</html>"""
        return html

    def save_visualization(
        self,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        filepath: Optional[str] = None,
        title: str = "Knowledge Graph",
    ) -> str:
        """
        保存可视化为HTML文件

        Args:
            nodes: 节点列表
            edges: 边列表
            filepath: 保存路径，None则自动生成
            title: 图表标题

        Returns:
            保存的文件路径
        """
        from config.settings import settings

        # 生成文件路径
        if not filepath:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"graph_viz_{timestamp}.html"
            viz_dir = Path(settings.BASE_DIR) / "data" / "viz"
            viz_dir.mkdir(parents=True, exist_ok=True)
            filepath = str(viz_dir / filename)

        # 生成HTML
        html = self.generate_html(nodes, edges, title)

        # 保存文件
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)

        return filepath

    def visualize_from_graph(
        self,
        center_node: Optional[str] = None,
        depth: int = 2,
        max_nodes: int = 100,
        save_path: Optional[str] = None,
    ) -> str:
        """
        从知识图谱生成可视化

        Args:
            center_node: 中心节点ID，None则显示整个图谱
            depth: 深度（当指定中心节点时）
            max_nodes: 最大节点数
            save_path: 保存路径

        Returns:
            保存的文件路径
        """
        from modules.kg.graph import get_knowledge_graph

        kg = get_knowledge_graph()

        # 获取节点和边
        if center_node:
            nodes_data, edges_data = self._get_subgraph(kg, center_node, depth, max_nodes)
        else:
            nodes_data, edges_data = self._get_full_graph(kg, max_nodes)

        # 转换格式
        nodes = []
        edges = []

        for node in nodes_data:
            nodes.append({
                "id": node.get("id", ""),
                "label": node.get("title", node.get("name", node.get("id", ""))),
                "type": node.get("labels", ["unknown"])[0] if isinstance(node.get("labels"), list) else "unknown",
            })

        for edge in edges_data:
            edges.append({
                "from": edge.get("from", ""),
                "to": edge.get("to", ""),
                "relation": edge.get("type", ""),
                "label": edge.get("type", ""),
            })

        title = f"Knowledge Graph: {center_node}" if center_node else "Knowledge Graph Overview"

        return self.save_visualization(nodes, edges, save_path, title)

    def _get_full_graph(
        self,
        kg,
        max_nodes: int,
    ) -> tuple:
        """获取完整图谱数据"""
        # 获取所有节点
        nodes_result = kg.execute_query(
            f"MATCH (n) RETURN n.id as id, n.title as title, n.name as name, labels(n) as labels LIMIT {max_nodes}"
        )

        # 获取所有关系
        edges_result = kg.execute_query(
            "MATCH (a)-[r]->(b) RETURN elementId(a) as from, elementId(b) as to, type(r) as type LIMIT 500"
        )

        return nodes_result, edges_result

    def _get_subgraph(
        self,
        kg,
        center_node: str,
        depth: int,
        max_nodes: int,
    ) -> tuple:
        """获取子图数据"""
        query = f"""
        MATCH path = (n {{id: $center_node}})-[*1..{depth}]-(connected)
        RETURN DISTINCT connected.id as id, connected.title as title, connected.name as name, labels(connected) as labels
        LIMIT {max_nodes}
        """

        nodes_result = kg.execute_query(query, {"center_node": center_node})

        # 获取这些节点之间的关系
        node_ids = [n.get("id", "") for n in nodes_result if n.get("id")]

        if node_ids:
            # 获取关系
            edges_query = """
            MATCH (a)-[r]->(b)
            WHERE a.id in $node_ids AND b.id in $node_ids
            RETURN a.id as from, b.id as to, type(r) as type
            LIMIT 500
            """
            edges_result = kg.execute_query(edges_query, {"node_ids": node_ids})
        else:
            edges_result = []

        return nodes_result, edges_result


# ==================== 便捷函数 ====================

_graph_visualizer_instance: Optional[GraphVisualizer] = None


def get_graph_visualizer(force_new: bool = False) -> GraphVisualizer:
    """
    获取图谱可视化器实例

    Args:
        force_new: 是否强制创建新实例

    Returns:
        GraphVisualizer实例
    """
    global _graph_visualizer_instance

    if force_new or _graph_visualizer_instance is None:
        _graph_visualizer_instance = GraphVisualizer()

    return _graph_visualizer_instance


def visualize_quick(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    title: str = "Graph",
    auto_open: bool = False,
) -> str:
    """
    快速可视化

    Args:
        nodes: 节点列表
        edges: 边列表
        title: 标题
        auto_open: 是否自动打开浏览器

    Returns:
        保存的文件路径
    """
    visualizer = get_graph_visualizer()
    filepath = visualizer.save_visualization(nodes, edges, title=title)

    if auto_open:
        import os
        os.startfile(filepath)  # Windows

    return filepath
