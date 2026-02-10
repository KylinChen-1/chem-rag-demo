# Console 配置面板

这个文件夹包含了 `optimize_mineru_md.py` 脚本的配置文件和 Prompt 模板。

## 文件说明

### `config.yaml`
配置文件，包含所有可配置的参数：
- API 配置（OpenAI、Ollama 等）
- LLM 配置（后端、模型、重试次数等）
- 路径配置（输入/输出目录）
- 默认行为配置
- MinerU 解析配置

**使用方法：**
1. 直接编辑 `config.yaml` 文件
2. 运行 `optimize_mineru_md.py` 时会自动读取配置
3. 命令行参数会覆盖配置文件中的设置

**示例：**
```yaml
api:
  openai:
    api_key: "sk-xxx"  # 或留空，从环境变量读取
    api_base: "https://api.siliconflow.cn/v1"  # 可选

llm:
  backend: "openai"
  model: "gpt-4o-mini"

defaults:
  use_llm: true
  use_llm_for_text: false
  regenerate: true
```

### `panel.py`
Prompt 模板文件，包含所有 LLM 相关的 prompt：
- 文本修复 Prompt（`TEXT_CORRECTION_PROMPT_TEMPLATE`）
- 图片标题修复 Prompt（`CAPTION_CORRECTION_PROMPT_TEMPLATE`）
- 文档类型识别 Prompt（`DOCUMENT_TYPE_IDENTIFICATION_PROMPT_TEMPLATE`）
- 对应的 System Prompt

**使用方法：**
1. 直接编辑 `panel.py` 中的 prompt 模板
2. 运行 `optimize_mineru_md.py` 时会自动使用新的 prompt
3. 支持使用 `{text}`、`{caption}` 和 `{file_list}` 占位符

**示例：**
```python
TEXT_CORRECTION_PROMPT_TEMPLATE = """请修复以下文本中的 OCR 错误。
文本可能包含单词合并、空格缺失或拼写错误。
请恢复正确的空格，纠正拼写错误，修复明显的 OCR 错误，同时保留原始含义和科学术语。

原始文本: {text}

修正后的文本:"""
```

## 配置优先级

1. **命令行参数**（最高优先级）
2. **配置文件** (`config.yaml`)
3. **环境变量**（如 `OPENAI_API_KEY`）
4. **代码默认值**（最低优先级）

## 注意事项

1. **API 密钥安全**：建议将敏感信息（如 API 密钥）通过环境变量设置，而不是直接写在配置文件中
2. **配置文件格式**：确保 YAML 格式正确，缩进使用空格（不是 Tab）
3. **Prompt 修改**：修改 prompt 后无需重启，每次运行脚本都会重新加载

## 依赖

确保已安装 `pyyaml`：
```bash
pip install pyyaml
```

