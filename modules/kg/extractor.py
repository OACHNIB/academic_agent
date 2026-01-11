"""
知识图谱实体和关系抽取
从论文内容中提取实体和关系，构建知识图谱
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from core.llm import get_llm
import json
import re


@dataclass
class ExtractedEntity:
    """提取的实体"""
    entity_type: str  # Paper, Author, Institution, Method, Dataset, Concept
    name: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedRelation:
    """提取的关系"""
    from_entity: str  # 源实体名称
    relation_type: str  # 关系类型
    to_entity: str  # 目标实体名称
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphData:
    """提取的图谱数据"""
    entities: List[ExtractedEntity] = field(default_factory=list)
    relations: List[ExtractedRelation] = field(default_factory=list)


# 实体抽取系统提示词
ENTITY_EXTRACTION_SYSTEM_PROMPT = """你是一位专业的学术知识图谱构建专家，负责从论文中提取实体和关系。

你的任务是：
1. 识别论文中的关键实体（作者、机构、方法、数据集、概念）
2. 提取实体之间的关系
3. 以JSON格式输出结果

实体类型：
- Author: 作者姓名
- Institution: 机构/大学/公司名称
- Method: 方法/算法/模型名称
- Dataset: 数据集名称
- Concept: 概念/术语

关系类型：
- WRITES: 作者撰写论文
- AFFILIATED_WITH: 作者隶属于机构
- USES: 论文使用某方法
- PRESENTS: 论文提出某方法
- USES_DATASET: 论文使用某数据集
- MENTIONS: 论文提到某概念
"""


def get_entity_extraction_prompt(
    paper_id: str,
    title: str,
    content: str,
) -> str:
    """
    生成实体抽取提示词（JSON格式）

    Args:
        paper_id: 论文ID
        title: 论文标题
        content: 论文内容

    Returns:
        提示词字符串
    """
    # 限制内容长度
    content = content[:6000] if len(content) > 6000 else content

    prompt = f"""请从以下论文中提取实体和关系，输出JSON格式。

论文信息：
- ID: {paper_id}
- 标题: {title}
- 内容摘要: {content}

请提取以下信息，输出纯JSON格式（不要markdown标记）：

{{
    "entities": [
        {{"type": "Author", "name": "作者姓名"}},
        {{"type": "Institution", "name": "机构名称"}},
        {{"type": "Method", "name": "方法名称", "description": "简要描述"}},
        {{"type": "Dataset", "name": "数据集名称"}},
        {{"type": "Concept", "name": "概念名称"}}
    ],
    "relations": [
        {{"from": "作者名", "relation": "WRITES", "to": "{paper_id}"}},
        {{"from": "作者名", "relation": "AFFILIATED_WITH", "to": "机构名"}},
        {{"from": "{paper_id}", "relation": "USES", "to": "方法名"}},
        {{"from": "{paper_id}", "relation": "PRESENTS", "to": "方法名"}},
        {{"from": "{paper_id}", "relation": "USES_DATASET", "to": "数据集名"}},
        {{"from": "{paper_id}", "relation": "MENTIONS", "to": "概念名"}}
    ]
}}

注意：
1. 只输出JSON，不要有其他文字
2. 如果某个类别没有找到，返回空数组
3. 作者姓名只提取主要作者（前3-5位）
4. 方法名要具体，不要用泛泛的词
"""
    return prompt


class GraphExtractor:
    """
    知识图谱实体抽取器
    使用LLM从论文中提取实体和关系
    """

    def __init__(self):
        """初始化抽取器"""
        self.llm = get_llm(temperature=0.3)

    def extract_from_paper(
        self,
        paper_id: str,
        title: str,
        content: str,
    ) -> GraphData:
        """
        从论文中提取实体和关系

        Args:
            paper_id: 论文ID
            title: 论文标题
            content: 论文内容

        Returns:
            提取的图谱数据
        """
        prompt = get_entity_extraction_prompt(
            paper_id=paper_id,
            title=title,
            content=content,
        )

        try:
            response = self.llm.invoke(
                message=prompt,
                system_prompt=ENTITY_EXTRACTION_SYSTEM_PROMPT,
            )

            # 尝试多种解析方式
            graph_data = self.parse_extraction_response(
                response=response,
                paper_id=paper_id,
                title=title,
            )

            # 如果没有提取到任何实体，使用简单规则作为fallback
            if len(graph_data.entities) <= 1:  # 只有Paper实体
                graph_data = self._simple_extraction(content, paper_id, title)

            return graph_data

        except Exception as e:
            print(f"⚠ 实体抽取失败: {e}")
            # 使用简单规则提取作为fallback
            return self._simple_extraction(content, paper_id, title)

    def parse_extraction_response(
        self,
        response: str,
        paper_id: str,
        title: str,
    ) -> GraphData:
        """
        解析LLM抽取响应

        Args:
            response: LLM响应文本
            paper_id: 论文ID
            title: 论文标题

        Returns:
            结构化的图谱数据
        """
        graph_data = GraphData()

        # 先添加论文节点
        graph_data.entities.append(ExtractedEntity(
            entity_type="Paper",
            name=title,
            properties={"id": paper_id, "title": title}
        ))

        # 尝试解析JSON
        json_data = self._extract_json(response)

        if json_data:
            # 解析实体
            for entity_data in json_data.get("entities", []):
                entity_type = entity_data.get("type", "Unknown")
                name = entity_data.get("name", "")

                if not name:
                    continue

                # 构建属性
                properties = {"name": name}
                if "description" in entity_data:
                    properties["description"] = entity_data["description"]

                graph_data.entities.append(ExtractedEntity(
                    entity_type=entity_type,
                    name=name,
                    properties=properties
                ))

            # 解析关系
            for rel_data in json_data.get("relations", []):
                from_entity = rel_data.get("from", "")
                relation_type = rel_data.get("relation", "")
                to_entity = rel_data.get("to", "")

                if from_entity and relation_type and to_entity:
                    graph_data.relations.append(ExtractedRelation(
                        from_entity=from_entity,
                        relation_type=relation_type,
                        to_entity=to_entity,
                    ))

        return graph_data

    def _extract_json(self, response: str) -> Optional[Dict]:
        """从响应中提取JSON"""
        # 尝试直接解析
        try:
            return json.loads(response.strip())
        except json.JSONDecodeError:
            pass

        # 尝试提取markdown代码块中的JSON
        json_block_match = re.search(r'```(?:json)?\s*\n?(.+?)\n?```', response, re.DOTALL)
        if json_block_match:
            try:
                return json.loads(json_block_match.group(1))
            except json.JSONDecodeError:
                pass

        # 尝试找到JSON对象的起始和结束
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        if start_idx >= 0 and end_idx > start_idx:
            try:
                json_str = response[start_idx:end_idx + 1]
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

        return None

    def _simple_extraction(
        self,
        content: str,
        paper_id: str,
        title: str,
    ) -> GraphData:
        """
        简单规则提取（fallback方案）

        Args:
            content: 论文内容
            paper_id: 论文ID
            title: 论文标题

        Returns:
            基础图谱数据
        """
        graph_data = GraphData()

        # 添加论文节点
        graph_data.entities.append(ExtractedEntity(
            entity_type="Paper",
            name=title,
            properties={"id": paper_id, "title": title}
        ))

        # 简单规则：提取常见的关键词作为概念
        concepts = []

        # 常见AI/ML关键词
        ai_keywords = [
            "neural network", "deep learning", "machine learning",
            "transformer", "attention", "BERT", "GPT",
            "reinforcement learning", "supervised learning",
            "unsupervised learning", "convolutional",
            "recurrent", "LSTM", "CNN", "RNN",
            "graph neural network", "knowledge graph"
        ]

        content_lower = content.lower()
        for keyword in ai_keywords:
            if keyword in content_lower:
                concepts.append(keyword.title())

        # 去重并添加
        for concept in set(concepts):
            graph_data.entities.append(ExtractedEntity(
                entity_type="Concept",
                name=concept,
                properties={"name": concept}
            ))
            # 添加关系
            graph_data.relations.append(ExtractedRelation(
                from_entity=paper_id,
                relation_type="MENTIONS",
                to_entity=concept,
            ))

        return graph_data


# ==================== 便捷函数 ====================

_graph_extractor_instance: Optional[GraphExtractor] = None


def get_graph_extractor(force_new: bool = False) -> GraphExtractor:
    """
    获取图谱抽取器实例

    Args:
        force_new: 是否强制创建新实例

    Returns:
        GraphExtractor实例
    """
    global _graph_extractor_instance

    if force_new or _graph_extractor_instance is None:
        _graph_extractor_instance = GraphExtractor()

    return _graph_extractor_instance
