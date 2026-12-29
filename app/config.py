from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "mysql+pymysql://app_user:app_dev_pass@127.0.0.1:3306/after_sales"
    redis_url: str = "redis://127.0.0.1:6379/0"
    qdrant_url: str = "http://127.0.0.1:6333"

    llm_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    rerank_model: str = "gte-rerank-v2"
    rerank_url: str = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"

    gateway_url: str = ""
    gateway_key: SecretStr = SecretStr("")
    # 短期练习凭据由后端映射为买家编号或客服身份。空配置时拒绝访问。
    sales_access: SecretStr = SecretStr("{}")
    sales_offline: bool = False
    # hybrid 将明确的步骤交给后端。model 保留作逐步询问的对照。
    sales_consult_mode: Literal["model", "hybrid"] = "hybrid"
    sales_plan_mode: Literal["semantic", "legacy", "rules"] = "semantic"
    sales_lab_tests: bool = False
    sales_history_budget: int = Field(default=2200, ge=128, le=32000)
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    @model_validator(mode="after")
    def route_ready(self):
        if bool(self.gateway_url) != bool(self.gateway_key.get_secret_value()):
            raise ValueError("网关地址与虚拟 Key 必须一起配置")
        return self

    @property
    def chat_model(self) -> str:
        return "gateway-chat" if self.gateway_url else self.llm_model

    def chat_options(self) -> dict:
        # 这里只配置对话。向量检索和重排保留原有专用服务地址。
        if self.gateway_url:
            return {
                "api_key": self.gateway_key.get_secret_value(),
                "base_url": self.gateway_url,
                "max_retries": 0,
                "timeout": 125.0,
            }
        return {"api_key": self.llm_api_key, "base_url": self.llm_base_url}


settings = Settings()
