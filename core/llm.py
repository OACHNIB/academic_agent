"""
LLM客户端封装模块
提供统一的LLM访问接口，支持DeepSeek等多种模型
"""
from typing import Optional, List, Dict, Any
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

from config.settings import settings


class LLMClient:
    """
    LLM客户端封装类
    提供统一的LLM访问接口，屏蔽底层模型差异
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        初始化LLM客户端

        Args:
            model_name: 模型名称，默认使用配置文件中的模型
            temperature: 温度参数，控制输出随机性
            api_key: API密钥，默认使用配置文件中的密钥
            base_url: API基础URL，默认使用配置文件中的URL
        """
        self.model_name = model_name or settings.DEEPSEEK_MODEL
        self.temperature = temperature
        self.api_key = api_key or settings.DEEPSEEK_API_KEY
        self.base_url = base_url or settings.DEEPSEEK_BASE_URL

        # 初始化LangChain ChatOpenAI
        self._llm: Optional[BaseChatModel] = None
        self._initialize_llm()

    def _initialize_llm(self):
        """初始化LangChain LLM实例"""
        if not self.api_key:
            raise ValueError("❌ 缺少API密钥，请在.env文件中配置DEEPSEEK_API_KEY")

        self._llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            api_key=self.api_key,
            base_url=self.base_url,
            request_timeout=60.0,  # 设置超时时间
        )

    @property
    def llm(self) -> BaseChatModel:
        """获取底层LangChain LLM实例"""
        if self._llm is None:
            self._initialize_llm()
        return self._llm

    def invoke(
        self,
        message: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        简单调用LLM

        Args:
            message: 用户消息
            system_prompt: 系统提示词
            temperature: 温度参数（覆盖初始化时的值）

        Returns:
            LLM的回复文本
        """
        messages: List[BaseMessage] = []

        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))

        messages.append(HumanMessage(content=message))

        # 如果指定了温度，临时覆盖
        if temperature is not None:
            original_temp = self.llm.temperature
            self.llm.temperature = temperature
            response = self.llm.invoke(messages)
            self.llm.temperature = original_temp
        else:
            response = self.llm.invoke(messages)

        return response.content

    def invoke_with_history(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
    ) -> str:
        """
        带历史记录的LLM调用

        Args:
            messages: 消息历史列表，每个消息包含 role 和 content
                     role可以是 "system", "user", "assistant"
            temperature: 温度参数

        Returns:
            LLM的回复文本
        """
        lc_messages: List[BaseMessage] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))

        response = self.llm.invoke(lc_messages)
        return response.content

    def stream(
        self,
        message: str,
        system_prompt: Optional[str] = None,
    ):
        """
        流式调用LLM

        Args:
            message: 用户消息
            system_prompt: 系统提示词

        Yields:
            LLM的回复片段
        """
        messages: List[BaseMessage] = []

        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))

        messages.append(HumanMessage(content=message))

        for chunk in self.llm.stream(messages):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content

    def batch(
        self,
        messages: List[str],
        system_prompt: Optional[str] = None,
    ) -> List[str]:
        """
        批量调用LLM

        Args:
            messages: 多个用户消息
            system_prompt: 系统提示词（应用于所有消息）

        Returns:
            多个LLM回复
        """
        lc_messages_list: List[List[BaseMessage]] = []

        base_messages: List[BaseMessage] = []
        if system_prompt:
            base_messages.append(SystemMessage(content=system_prompt))

        for msg in messages:
            lc_messages = base_messages + [HumanMessage(content=msg)]
            lc_messages_list.append(lc_messages)

        responses = self.llm.batch(lc_messages_list)
        return [r.content for r in responses]

    def get_token_count(self, text: str) -> int:
        """
        估算文本的token数量（粗略估算）

        Args:
            text: 输入文本

        Returns:
            估算的token数量
        """
        # 简单估算：中文约1.5字符=1token，英文约4字符=1token
        # 这里使用更通用的估算方法
        return len(text) // 3

    def __repr__(self) -> str:
        return f"LLMClient(model={self.model_name}, temperature={self.temperature})"


# ==================== 便捷函数 ====================

_llm_cache: Optional[LLMClient] = None


def get_llm(
    temperature: float = 0.7,
    model_name: Optional[str] = None,
    force_new: bool = False,
) -> LLMClient:
    """
    获取LLM客户端单例

    Args:
        temperature: 温度参数
        model_name: 模型名称
        force_new: 是否强制创建新实例

    Returns:
        LLM客户端实例
    """
    global _llm_cache

    if force_new or _llm_cache is None:
        _llm_cache = LLMClient(
            model_name=model_name,
            temperature=temperature,
        )

    return _llm_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("🧪 测试LLM客户端...")

    try:
        # 测试配置
        is_valid, missing = settings.validate()
        if not is_valid:
            print(f"❌ 配置验证失败，缺少: {missing}")
            print("请在.env文件中配置后重试")
            exit(1)

        # 创建客户端
        llm_client = get_llm(temperature=0.7)
        print(f"✅ LLM客户端创建成功: {llm_client}")

        # 测试简单调用
        print("\n📝 测试简单调用...")
        response = llm_client.invoke(
            message="请用一句话介绍你自己",
            system_prompt="你是一个学术研究助手。",
        )
        print(f"回复: {response}")

        # 测试流式调用
        print("\n🌊 测试流式调用...")
        print("回复: ", end="", flush=True)
        for chunk in llm_client.stream(
            message="请用10个字以内介绍你自己",
            system_prompt="你是一个学术研究助手。",
        ):
            print(chunk, end="", flush=True)
        print()

        print("\n✅ LLM客户端测试通过！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        print("\n请检查:")
        print("1. .env文件是否存在且配置正确")
        print("2. API密钥是否有效")
        print("3. 网络连接是否正常")
