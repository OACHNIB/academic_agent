"""
工作流提示词模板
定义SOP各阶段使用的提示词
"""
from typing import Dict, Any, Optional


# ==================== 筛选阶段提示词 ====================

SCREENING_SYSTEM_PROMPT = """你是一位经验丰富的学术研究员，负责评估论文是否值得深入阅读。

你的任务是：
1. 评估论文与研究主题的相关性
2. 评估论文的学术质量
3. 提取关键贡献和方法
4. 做出筛选决策：接受（深读）、拒绝（跳过）或需要更多信息

评估标准：
- 相关性：论文是否直接涉及研究主题
- 创新性：是否有新的观点或方法
- 可信度：方法和实验是否严谨
- 完整性：摘要是否包含足够信息"""


def get_screening_prompt(
    topic: str,
    title: str,
    abstract: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    生成筛选阶段的用户提示词

    Args:
        topic: 研究主题
        title: 论文标题
        abstract: 论文摘要
        metadata: 论文元数据（作者、年份等）

    Returns:
        提示词字符串
    """
    authors = metadata.get("authors", []) if metadata else []
    authors_str = ", ".join(authors[:5]) if authors else "未知"
    year = metadata.get("year", "未知") if metadata else "未知"

    prompt = f"""请评估以下论文是否值得深入阅读。

【研究主题】
{topic}

【论文信息】
标题: {title}
作者: {authors_str}
年份: {year}

【摘要】
{abstract}

请按以下格式回答：

## 评估结果

### 相关性评分 (0-1)
[给出0到1之间的分数]

### 质量评分 (0-1)
[给出0到1之间的分数]

### 关键贡献
- [提取1-3个关键贡献点]

### 关键方法
- [提取1-3个关键方法]

### 研究问题
- [提取1-3个研究问题]

### 筛选决策
请从以下选项中选择一个：[接受 / 拒绝 / 需要更多信息]

### 决策理由
[简要说明做出该决策的理由，2-3句话]"""
    return prompt


# ==================== 深读阶段提示词 ====================

DEEP_READ_SYSTEM_PROMPT = """你是一位专业的学术分析师，负责深入分析论文内容。

你的任务是：
1. 总结论文的核心内容和贡献
2. 提取方法论细节
3. 分析实验结果
4. 识别局限性
5. 评估创新性、技术质量和可复现性
6. 提取结构化信息（作者、机构、数据集、指标等）"""


def get_deep_read_prompt(
    topic: str,
    title: str,
    content: str,
    sections: Optional[Dict[str, str]] = None,
) -> str:
    """
    生成深读阶段的用户提示词

    Args:
        topic: 研究主题
        title: 论文标题
        content: 论文完整内容
        sections: 论文各章节内容

    Returns:
        提示词字符串
    """
    if sections:
        # 使用分节内容
        sections_text = "\n\n".join([
            f"## {section_name}\n{section_content[:1000]}..."
            for section_name, section_content in sections.items()
            if section_content
        ])
    else:
        # 使用完整内容（截取前5000字符）
        sections_text = content[:5000]

    prompt = f"""请深入分析以下论文。

【研究主题】
{topic}

【论文标题】
{title}

【论文内容】
{sections_text}

请按以下格式进行分析：

## 论文总结
[用3-5句话概括论文的核心内容和主要贡献]

## 方法论
[详细描述论文使用的方法、技术或算法]

## 研究结果
[总结主要实验结果和发现]

## 局限性
[指出论文的局限性和不足之处]

## 结构化信息
### 作者
- [列出所有作者]

### 机构
- [列出所属机构]

### 数据集
- [列出使用的数据集]

### 评估指标
- [列出使用的评估指标]

## 质量评估
### 创新性评分 (0-1)
[评估论文的创新性]

### 技术质量评分 (0-1)
[评估技术方法和实验的严谨性]

### 可复现性评分 (0-1)
[评估结果的可复现性]

## 关联工作
### 相关论文
- [列出论文中提到的重要相关工作]

### 引用文献
- [列出关键引用文献]"""
    return prompt


# ==================== 综述阶段提示词 ====================

SURVEY_SYSTEM_PROMPT = """你是一位领域专家，负责综合多篇论文生成学术综述。

你的任务是：
1. 综合多篇论文的核心发现
2. 对比不同方法
3. 总结领域现状
4. 识别研究空白和开放问题
5. 提出未来研究方向

综述要求：
- 客观准确，基于论文内容
- 结构清晰，逻辑连贯
- 突出创新点和差异
- 指出研究趋势和空白"""


def get_survey_prompt(
    topic: str,
    deep_read_summaries: list,
) -> str:
    """
    生成综述阶段的用户提示词

    Args:
        topic: 研究主题
        deep_read_summaries: 深读分析结果列表

    Returns:
        提示词字符串
    """
    # 构建论文摘要汇总
    papers_text = ""
    for i, summary in enumerate(deep_read_summaries, 1):
        paper_id = summary.get("paper_id", f"Paper {i}")
        paper_summary = summary.get("summary", "")[:500]
        methodology = summary.get("methodology", "")[:300]
        results = summary.get("results", "")[:300]

        papers_text += f"""

### 论文 {i}: {paper_id}
**总结**: {paper_summary}
**方法**: {methodology}
**结果**: {results}
"""

    prompt = f"""请基于以下论文分析结果，生成领域综述。

【研究主题】
{topic}

【论文数量】
{len(deep_read_summaries)} 篇

【论文分析汇总】
{papers_text}

请按以下格式生成综述：

## 引言
[介绍研究主题的背景和重要性，1-2段]

## 研究背景
[概述该领域的发展历程和现状，2-3段]

## 方法论对比
[对比不同论文使用的方法，指出各自的优缺点和创新点]

## 研究结果汇总
[综合各论文的主要发现和结论]

## 讨论
[分析当前研究的热点、趋势和争议点]

## 研究空白
[指出当前研究中尚未解决的问题]

## 未来工作
[提出未来可能的研究方向]

## 结论
[总结综述的核心观点，1-2段]

## 附录：结构化信息
### 常用方法
- [列出各论文共同使用的方法]

### 关键数据集
- [列出重要的数据集]

### 开放问题
- [列出尚未解决的关键问题]"""
    return prompt


# ==================== 辅助函数 ====================

def parse_screening_response(response: str) -> Dict[str, Any]:
    """
    解析筛选阶段的LLM响应

    Args:
        response: LLM返回的原始响应

    Returns:
        解析后的结构化数据
    """
    import re

    result = {
        "relevance_score": 0.5,  # 默认中等评分，而不是0
        "quality_score": 0.5,
        "key_contributions": [],
        "key_methods": [],
        "research_questions": [],
        "decision": "need_more_info",
        "decision_reason": "",
    }

    # 多种模式提取相关性评分
    # 使用行匹配策略：找到"相关性评分"后的第一个独立数字行
    relevance_found = False
    lines = response.split('\n')
    for i, line in enumerate(lines):
        if '相关性' in line or 'relevance' in line.lower():
            # 在接下来的几行中查找纯数字行
            for j in range(i+1, min(i+5, len(lines))):
                next_line = lines[j].strip()
                # 检查是否是纯数字（可能带小数点）
                if next_line and re.match(r'^\d+\.?\d*$', next_line):
                    score = float(next_line)
                    if score > 1:
                        score = score / 10
                    result["relevance_score"] = min(1.0, max(0.0, score))
                    relevance_found = True
                    break
            if relevance_found:
                break

    # 如果行匹配失败，使用正则表达式作为后备
    if not relevance_found:
        relevance_patterns = [
            r'相关性[^\d]+(\d+\.?\d*)',
            r'relevance[^\d]+(\d+\.?\d*)',
        ]
        for pattern in relevance_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                if score > 1:
                    score = score / 10
                # 避免匹配到 0.x 中的 0（范围说明）
                if score < 0.2:
                    # 尝试提取所有数字，取平均值
                    all_numbers = re.findall(r'(\d+\.?\d*)', response)
                    if len(all_numbers) > 2:  # 至少有范围说明和实际分数
                        scores = [float(n) for n in all_numbers[2:4]]  # 取第3-4个数字
                        if scores:
                            score = sum(s if s <= 1 else s/10 for s in scores) / len(scores)
                result["relevance_score"] = min(1.0, max(0.0, score))
                break

    # 多种模式提取质量评分
    quality_found = False
    for i, line in enumerate(lines):
        if '质量' in line or 'quality' in line.lower():
            for j in range(i+1, min(i+5, len(lines))):
                next_line = lines[j].strip()
                if next_line and re.match(r'^\d+\.?\d*$', next_line):
                    score = float(next_line)
                    if score > 1:
                        score = score / 10
                    result["quality_score"] = min(1.0, max(0.0, score))
                    quality_found = True
                    break
            if quality_found:
                break

    # 如果行匹配失败，使用正则表达式作为后备
    if not quality_found:
        quality_patterns = [
            r'质量[^\d]+(\d+\.?\d*)',
            r'quality[^\d]+(\d+\.?\d*)',
        ]
        for pattern in quality_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                if score > 1:
                    score = score / 10
                result["quality_score"] = min(1.0, max(0.0, score))
                break

    # 提取决策 - 支持多种语言和格式
    response_lower = response.lower()
    if any(word in response_lower for word in ["accept", "接受", "通过", "录用"]):
        result["decision"] = "accept"
    elif any(word in response_lower for word in ["reject", "拒绝", "不通过", "不适合"]):
        result["decision"] = "reject"

    # 提取决策理由
    reason_patterns = [
        r'决策理由\s*\n+(.+?)(?:\n\n|\Z)',
        r'理由\s*[:：]\s*(.+?)(?:\n\n|\Z)',
        r'reason\s*[:：]\s*(.+?)(?:\n\n|\Z)',
    ]

    for pattern in reason_patterns:
        match = re.search(pattern, response, re.DOTALL)
        if match:
            reason = match.group(1).strip()
            # 清理多余空白
            reason = re.sub(r'\s+', ' ', reason)
            result["decision_reason"] = reason[:300]
            break

    # 如果还是没有理由，使用响应的前200个字符作为理由
    if not result["decision_reason"]:
        # 找到第一个实际内容的句子
        lines = [l.strip() for l in response.split('\n') if l.strip()]
        if lines:
            # 跳过标题行
            content_lines = [l for l in lines if not l.startswith('#')]
            if content_lines:
                result["decision_reason"] = content_lines[0][:200]

    return result


def parse_deep_read_response(response: str) -> Dict[str, Any]:
    """
    解析深读阶段的LLM响应

    Args:
        response: LLM返回的原始响应

    Returns:
        解析后的结构化数据
    """
    import re

    result = {
        "summary": "",
        "methodology": "",
        "results": "",
        "limitations": "",
        "authors": [],
        "institutions": [],
        "datasets": [],
        "metrics": [],
        "novelty_score": 0.0,
        "technical_quality": 0.0,
        "reproducibility": 0.0,
        "related_works": [],
        "citations": [],
    }

    # 提取总结
    summary_match = re.search(r'## 论文总结\s*\n+(.+?)(?:##|\Z)', response, re.DOTALL)
    if summary_match:
        result["summary"] = summary_match.group(1).strip()

    # 提取方法论
    method_match = re.search(r'## 方法论\s*\n+(.+?)(?:##|\Z)', response, re.DOTALL)
    if method_match:
        result["methodology"] = method_match.group(1).strip()

    # 提取结果
    results_match = re.search(r'## 研究结果\s*\n+(.+?)(?:##|\Z)', response, re.DOTALL)
    if results_match:
        result["results"] = results_match.group(1).strip()

    # 提取局限性
    limitations_match = re.search(r'## 局限性\s*\n+(.+?)(?:##|\Z)', response, re.DOTALL)
    if limitations_match:
        result["limitations"] = limitations_match.group(1).strip()

    return result
