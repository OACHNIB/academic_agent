"""
RAG Agent模块
整合检索和生成的智能问答Agent
"""
import re
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

from core.llm import get_llm
from modules.rag.unified_retriever import (
    UnifiedRetriever,
    get_retriever,
)
from modules.rag.vector_store import VectorStore, get_vector_store
from modules.rag.retriever import RetrievalResult
from config.prompts import get_prompt_template


@dataclass
class RAGResponse:
    """
    RAG响应数据类
    """
    answer: str
    sources: List[Dict[str, Any]]
    retrieval_result: Optional[RetrievalResult] = None
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "answer": self.answer,
            "sources": self.sources,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "retrieval_iterations": self.retrieval_result.iterations if self.retrieval_result else 0,
        }


class RAGAgent:
    """
    RAG问答Agent
    整合检索增强生成
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        retriever: Optional[UnifiedRetriever] = None,
        retriever_mode: str = "agentic",
        temperature: float = 0.7,
    ):
        """
        初始化RAG Agent

        Args:
            vector_store: 向量存储
            retriever: 检索器（如果不提供则根据mode创建）
            retriever_mode: 检索器模式 (vector/agentic/hybrid/full)
            temperature: LLM温度参数
        """
        self.vector_store = vector_store or get_vector_store()
        self.retriever = retriever or get_retriever(mode=retriever_mode)
        self.retriever_mode = retriever_mode
        self.llm = get_llm(temperature=temperature)
        self.temperature = temperature

    def query(
        self,
        question: str,
        context: Optional[str] = None,
        use_reflection: bool = True,
    ) -> RAGResponse:
        """
        处理用户查询

        Args:
            question: 用户问题
            context: 额外上下文
            use_reflection: 是否使用反思式检索

        Returns:
            RAG响应
        """
        # 步骤1：检索相关文档
        if use_reflection and self.retriever_mode in ["agentic", "full"]:
            # 使用自反检索
            retrieval_result = self.retriever.retrieve(
                query=question,
                top_k=5,
                reflect=True,
            )
            documents = retrieval_result.get("vector_results", [])
            reflection = retrieval_result.get("reflection", {})

            # 构建RetrievalResult（向后兼容）
            retrieval_result_obj = RetrievalResult(
                query=question,
                documents=documents,
                is_satisfactory=reflection.get("is_satisfactory", True),
                reflection=reflection.get("reflection_text", ""),
                iterations=reflection.get("iterations", 1),
            )
        else:
            # 简单检索
            documents = self.vector_store.search(question, top_k=5)
            retrieval_result_obj = RetrievalResult(
                query=question,
                documents=documents,
                is_satisfactory=True,
            )

        # 步骤2：生成回答
        response = self._generate_answer(
            question=question,
            retrieval_result=retrieval_result_obj,
            context=context,
        )

        return response

    def _generate_answer(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        context: Optional[str] = None,
    ) -> RAGResponse:
        """
        基于检索结果生成回答

        Args:
            question: 用户问题
            retrieval_result: 检索结果
            context: 额外上下文

        Returns:
            RAG响应
        """
        # 检测问题语言
        is_chinese_question = self._is_chinese(question)

        # 构建上下文
        context_text = self._build_context(
            question=question,
            documents=retrieval_result.documents,
        )

        # 构建提示词（根据语言调整）
        if is_chinese_question:
            system_prompt = """你是一个专业的学术研究助手。

请基于提供的英文文档内容回答用户的中文问题。注意：
1. 只使用文档中的信息回答
2. 如果文档中没有相关信息，明确说明
3. 回答要准确、客观，使用中文回答
4. 使用专业的学术语言"""
        else:
            system_prompt = """你是一个专业的学术研究助手。

请基于提供的文档内容回答用户问题。注意：
1. 只使用文档中的信息回答
2. 如果文档中没有相关信息，明确说明
3. 回答要准确、客观、引用来源
4. 使用专业的学术语言"""

        # 构建用户提示词
        if is_chinese_question:
            user_prompt = f"""请基于以下英文文档内容，用中文回答用户的问题。

用户问题：{question}

相关文档（英文）：
{context_text}

请提供详细、准确的中文回答。如果文档中没有相关信息，请明确说明。"""
        else:
            user_prompt = f"""基于以下文档内容回答问题。

问题：{question}

相关文档：
{context_text}

请提供详细、准确的回答。如果文档中没有相关信息，请明确说明。"""

        # 生成回答
        answer = self.llm.invoke(
            message=user_prompt,
            system_prompt=system_prompt,
        )

        # 计算置信度
        confidence = self._calculate_confidence(
            answer=answer,
            document_count=len(retrieval_result.documents),
        )

        # 提取推理过程
        reasoning = self._extract_reasoning(answer)

        # 提取来源
        sources = self._extract_sources(retrieval_result.documents)

        return RAGResponse(
            answer=answer,
            sources=sources,
            retrieval_result=retrieval_result,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _is_chinese(self, text: str) -> bool:
        """检测文本是否包含中文"""
        import re
        return bool(re.search(r'[\u4e00-\u9fff]', text))

    def _build_context(
        self,
        question: str,
        documents: List[Dict[str, Any]],
    ) -> str:
        """
        构建上下文文本

        Args:
            question: 用户问题
            documents: 文档列表

        Returns:
            上下文文本
        """
        if not documents:
            return "未找到相关文档。"

        context_parts = []
        for i, doc in enumerate(documents[:5], 1):  # 最多使用5个文档
            content = doc.get('content', '')
            metadata = doc.get('metadata', {})

            # 提取标题
            title = metadata.get('title', '无标题')
            paper_id = metadata.get('paper_id', '未知')

            context_parts.append(
                f"[文档{i}] 来源: {title} (ID: {paper_id})\n"
                f"内容: {content}\n"
            )

        return "\n".join(context_parts)

    def _calculate_confidence(
        self,
        answer: str,
        document_count: int,
    ) -> float:
        """
        计算回答的置信度

        Args:
            answer: 生成的回答
            document_count: 使用的文档数量

        Returns:
            置信度分数 (0-1)
        """
        # 基础分数（基于文档数量）
        base_score = min(document_count / 5, 1.0) * 0.6

        # 回答质量分数
        quality_score = 0.0

        # 检查是否有明确的回答
        if len(answer) > 100:
            quality_score += 0.2

        # 检查是否引用了来源
        if any(word in answer for word in ["根据", "文档", "文档中", "来源", "研究表明"]):
            quality_score += 0.1

        # 检查是否有不确定性表达
        if any(word in answer for word in ["可能", "或许", "不确定", "不清楚"]):
            quality_score -= 0.1

        # 检查是否说没有信息
        if any(word in answer for word in ["文档中未提及", "没有相关信息", "无法从文档中得出"]):
            # 这种情况说明诚实地表示没有信息
            quality_score += 0.1

        confidence = base_score + quality_score
        return max(0.0, min(1.0, confidence))

    def _extract_reasoning(self, answer: str) -> str:
        """
        从回答中提取推理过程

        Args:
            answer: 生成的回答

        Returns:
            推理过程
        """
        # 查找推理相关的句子
        reasoning_patterns = [
            r"根据.*?[，。](.{10,100})",
            r"文档.*?[，。](.{10,100})",
            r"研究表明.*?[，。](.{10,100})",
        ]

        reasoning_parts = []
        for pattern in reasoning_patterns:
            matches = re.findall(pattern, answer)
            reasoning_parts.extend(matches)

        if reasoning_parts:
            return " ".join(reasoning_parts[:3])  # 最多3句

        return ""

    def _extract_sources(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        提取来源信息

        Args:
            documents: 文档列表

        Returns:
            来源列表
        """
        sources = []
        seen_titles = set()

        for doc in documents:
            metadata = doc.get('metadata', {})
            title = metadata.get('title', '')
            paper_id = metadata.get('paper_id', '')

            if title and title not in seen_titles:
                sources.append({
                    "title": title,
                    "paper_id": paper_id,
                    "relevance": 1.0 - doc.get('distance', 1.0),  # 转换距离为相关性
                })
                seen_titles.add(title)

        # 按相关性排序
        sources.sort(key=lambda x: x['relevance'], reverse=True)
        return sources[:5]  # 最多返回5个来源

    def batch_query(
        self,
        questions: List[str],
        context: Optional[str] = None,
    ) -> List[RAGResponse]:
        """
        批量查询

        Args:
            questions: 问题列表
            context: 上下文

        Returns:
            响应列表
        """
        responses = []
        for question in questions:
            response = self.query(question, context)
            responses.append(response)
        return responses

    def chat(
        self,
        message: str,
        history: List[Dict[str, str]] = None,
    ) -> str:
        """
        聊天模式（简化版）

        Args:
            message: 用户消息
            history: 对话历史

        Returns:
            回答文本
        """
        response = self.query(message)
        return response.answer


# ==================== 便捷函数 ====================

_rag_agent_cache: Optional[RAGAgent] = None


def get_rag_agent(
    vector_store: Optional[VectorStore] = None,
    temperature: float = 0.7,
    force_new: bool = False,
) -> RAGAgent:
    """
    获取RAG Agent单例

    Args:
        vector_store: 向量存储
        temperature: LLM温度
        force_new: 是否强制创建新实例

    Returns:
        RAG Agent实例
    """
    global _rag_agent_cache

    if force_new or _rag_agent_cache is None:
        _rag_agent_cache = RAGAgent(
            vector_store=vector_store,
            temperature=temperature,
        )

    return _rag_agent_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试RAG Agent...")

    # 确保有向量数据
    store = get_vector_store()
    stats = store.get_stats()
    print(f"\n📊 向量库状态: {stats['total_documents']} 个文档")

    if stats['total_documents'] == 0:
        print("⚠️ 向量库为空，请先运行: python tests/test_stage2.py")
        exit(1)

    # 创建RAG Agent
    agent = get_rag_agent()

    # 测试查询
    print("\n📝 测试查询")
    question = "什么是深度学习？它和机器学习有什么关系？"
    print(f"❓ 问题: {question}")

    response = agent.query(question)

    print(f"\n🤖 回答:")
    print(response.answer)

    print(f"\n📊 信息:")
    print(f"   置信度: {response.confidence:.2f}")
    print(f"   检索迭代: {response.retrieval_result.iterations if response.retrieval_result else 0}")
    print(f"   来源数量: {len(response.sources)}")

    if response.sources:
        print(f"\n📚 来源:")
        for i, source in enumerate(response.sources, 1):
            print(f"   {i}. {source['title'][:60]}...")
            print(f"      相关性: {source['relevance']:.2f}")

    print("\n✅ RAG Agent测试完成！")
