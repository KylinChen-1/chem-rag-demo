#!/usr/bin/env python3
"""
单独生成中文翻译脚本

从已有的对齐图谱中读取节点，只生成/更新 name_zh 字段
不需要重新跑语义对齐
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Dict, Optional
from collections import Counter
import networkx as nx
import yaml
from tqdm import tqdm

# LLM相关导入
try:
    from lightrag.llm.openai import openai_complete_if_cache
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("⚠️  警告: 无法导入 lightrag.llm.openai，LLM功能将不可用")


def load_llm_config(config_path: Path) -> Optional[Dict]:
    """从YAML配置文件加载LLM配置（支持console和console_kg格式）"""
    if not config_path.exists():
        return None
    
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        
        # 支持 console_kg/config.yaml 格式
        if "llm" in config and "build_stage" in config["llm"]:
            llm_build = config["llm"]["build_stage"]
            api_config = config.get("api", {}).get("openai", {})
            
            api_key = llm_build.get("api_key") or api_config.get("api_key") or os.getenv("OPENAI_API_KEY", "")
            api_base = llm_build.get("api_base") or api_config.get("api_base") or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
            model = llm_build.get("model") or llm_build.get("model_name", "gpt-4o-mini")
            
            if not api_key:
                return None
            
            return {
                "api_key": api_key,
                "api_base": api_base,
                "model": model,
            }
        else:
            # 兼容 console/config.yaml 格式 (api.openai + llm)
            if "api" in config and "openai" in config["api"]:
                openai_config = config["api"]["openai"]
                api_key = openai_config.get("api_key", "") or os.getenv("OPENAI_API_KEY", "")
                api_base = openai_config.get("api_base", "https://api.openai.com/v1") or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
                
                if "llm" in config:
                    model = config["llm"].get("model", "gpt-4o-mini")
                else:
                    model = "gpt-4o-mini"
                
                if not api_key:
                    return None
                
                return {
                    "api_key": api_key,
                    "api_base": api_base,
                    "model": model,
                }
    except Exception as e:
        print(f"⚠️  加载配置失败: {e}")
        return None
    
    return None


def is_valid_chinese_name(name_zh: str) -> bool:
    """检查中文名是否有效"""
    if not name_zh or not name_zh.strip():
        return False
    # 检查是否包含中文字符
    return any('\u4e00' <= char <= '\u9fff' for char in name_zh)


async def generate_chinese_name(
    canonical_id: str,
    entity_type: str,
    description: str,
    api_key: str,
    api_base: str,
    model: str
) -> str:
    """
    为单个实体生成中文名
    
    返回: 中文名（如果失败返回空字符串）
    """
    if not LLM_AVAILABLE:
        return ""
    
    prompt = f"""Role: Expert Chemist specializing in Chinese translation of scientific terms.

Task: Translate the following scientific entity name to Chinese with appropriate detail and accuracy.

Entity: {canonical_id}
Type: {entity_type}
Description: {description[:300] if description else "无"}

Requirements:
- Return ONLY the Chinese translation, no other text
- Provide complete and detailed translations, not overly simplified
- For chemical formulas (e.g., CH4, H2, CO2), use standard Chinese names (甲烷, 氢气, 二氧化碳)
- For catalyst names (e.g., Ni/Al2O3), use standard format (镍/氧化铝)
- For concepts, provide full and accurate translations:
  * "Conversion" → "转化" (not just "转")
  * "Conversion Efficiency" → "转化效率" (not just "效率")
  * "Flow Rate" → "流率" or "流量" (not just "流")
  * "Temperature" → "温度" (not just "温")
  * "Pressure" → "压力" (not just "压")
  * "Activation Energy" → "活化能" (not just "能")
  * "Reaction Rate" → "反应速率" (not just "速率")
- For compound concepts, preserve all meaningful parts:
  * "CH4 Conversion Rate" → "甲烷转化速率" (完整翻译)
  * "CO2 Conversion Efficiency" → "二氧化碳转化效率" (完整翻译)
  * "Catalyst Performance" → "催化剂性能" (完整翻译)
- Keep translations accurate, complete, and professional

Example translations (complete and detailed):
- CH4 → 甲烷
- H2 → 氢气
- CO2 → 二氧化碳
- Ni/Al2O3 → 镍/氧化铝
- CH4 Conversion → 甲烷转化
- CH4 Conversion Rate → 甲烷转化速率
- Conversion Efficiency → 转化效率
- CO2 Conversion Efficiency → 二氧化碳转化效率
- Temperature → 温度
- Pressure → 压力
- Activation Energy → 活化能
- Catalyst Performance → 催化剂性能
- Reaction Rate → 反应速率
- Flow Rate → 流率
- Molar Flow Rate → 摩尔流率

Return only the Chinese name (complete and detailed):"""

    try:
        response = await openai_complete_if_cache(
            model,
            prompt,
            system_prompt="你是一个专业的化学术语翻译专家，擅长将英文科学术语准确翻译成中文。",
            history_messages=[],
            api_key=api_key,
            base_url=api_base,
            temperature=0,
            max_tokens=100,
        )
        
        # 清理响应
        name_zh = response.strip()
        # 移除可能的引号
        if name_zh.startswith('"') and name_zh.endswith('"'):
            name_zh = name_zh[1:-1]
        if name_zh.startswith("'") and name_zh.endswith("'"):
            name_zh = name_zh[1:-1]
        
        return name_zh
    
    except Exception as e:
        print(f"  ⚠️  生成中文名失败 ({canonical_id}): {str(e)[:100]}")
        return ""


async def batch_generate_chinese_names(
    graph: nx.Graph,
    llm_config: Dict,
    max_workers: int = 2,  # 降低并发数，避免429错误
    batch_size: int = 20,  # 减小批次大小
    timeout: int = 30,
    force_regenerate: bool = False
) -> Dict[str, str]:
    """
    批量生成中文名
    
    返回: {node_id: name_zh}
    """
    if not LLM_AVAILABLE:
        print("⚠️  LLM不可用，无法生成中文名")
        return {}
    
    # 找出需要生成中文名的节点
    nodes_to_process = []
    for node_id, node_data in graph.nodes(data=True):
        canonical_id = node_data.get("canonical_id", node_id)
        name_zh = node_data.get("name_zh", "")
        
        # 如果需要强制重新生成，或者没有有效的中文名
        if force_regenerate or not is_valid_chinese_name(name_zh):
            entity_type = node_data.get("entity_type", "")
            description = node_data.get("description", "")
            nodes_to_process.append((node_id, canonical_id, entity_type, description))
    
    if not nodes_to_process:
        print("✅ 所有节点都有有效的中文名，无需生成")
        return {}
    
    print(f"\n📝 需要生成中文名的节点数: {len(nodes_to_process)}")
    
    results = {}
    semaphore = asyncio.Semaphore(max_workers)
    
    async def generate_one(node_info):
        node_id, canonical_id, entity_type, description = node_info
        
        async with semaphore:
            # 添加速率限制
            await asyncio.sleep(0.2)  # 200ms延迟
            
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    name_zh = await asyncio.wait_for(
                        generate_chinese_name(
                            canonical_id, entity_type, description,
                            llm_config["api_key"],
                            llm_config["api_base"],
                            llm_config["model"]
                        ),
                        timeout=timeout
                    )
                    if name_zh:
                        return node_id, name_zh
                    return node_id, ""
                except asyncio.TimeoutError:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay * (attempt + 1))
                        continue
                    return node_id, ""
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "rate limit" in error_str.lower():
                        if attempt < max_retries - 1:
                            wait_time = retry_delay * (2 ** attempt)
                            await asyncio.sleep(wait_time)
                            continue
                    if attempt == max_retries - 1:
                        return node_id, ""
                    await asyncio.sleep(retry_delay)
            
            return node_id, ""
    
    # 分批处理
    total_batches = (len(nodes_to_process) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(nodes_to_process), batch_size), desc="生成中文名", total=total_batches):
        batch = nodes_to_process[i:i+batch_size]
        batch_num = i // batch_size + 1
        
        tasks = [generate_one(node_info) for node_info in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        success_count = 0
        for result in batch_results:
            if isinstance(result, Exception):
                print(f"  ⚠️  批次异常: {str(result)[:100]}")
            else:
                node_id, name_zh = result
                if name_zh:
                    results[node_id] = name_zh
                    success_count += 1
        
        print(f"  ✅ 批次 {batch_num}/{total_batches} 完成: {success_count}/{len(batch)} 个成功")
    
    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="单独生成中文翻译")
    parser.add_argument(
        "--input",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned_fixed.graphml",
        help="输入GraphML文件（对齐后的图谱）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出GraphML文件（默认覆盖输入文件）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="LLM配置文件路径（默认: console_kg/config.yaml）",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="最大并发数（默认5）",
    )
    parser.add_argument(
        "--no-force",
        action="store_true",
        help="只生成缺失的中文名（默认: 强制重新生成所有中文名）",
    )
    
    args = parser.parse_args()
    
    # 默认强制重新生成，除非指定了--no-force
    args.force = not args.no_force
    
    if not LLM_AVAILABLE:
        print("❌ LLM功能不可用，无法生成中文名")
        return
    
    input_path = Path(args.input)
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path  # 默认覆盖输入文件
    
    config_path = Path(args.config)
    
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        return
    
    print("=" * 80)
    print("生成中文翻译")
    print("=" * 80)
    print()
    
    # 加载LLM配置
    llm_config = load_llm_config(config_path)
    if not llm_config:
        print(f"❌ 无法加载LLM配置: {config_path}")
        return
    
    print(f"✅ LLM配置加载成功:")
    print(f"   Model: {llm_config['model']}")
    print(f"   API Base: {llm_config['api_base']}")
    print()
    
    # 加载图谱
    print(f"📖 加载图谱: {input_path}")
    graph = nx.read_graphml(input_path)
    print(f"✅ 成功加载: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    print()
    
    # 统计当前中文名情况
    nodes_with_zh = 0
    nodes_without_zh = 0
    for node_id, node_data in graph.nodes(data=True):
        name_zh = node_data.get("name_zh", "")
        if is_valid_chinese_name(name_zh):
            nodes_with_zh += 1
        else:
            nodes_without_zh += 1
    
    print(f"📊 当前中文名统计:")
    print(f"   有有效中文名: {nodes_with_zh}")
    print(f"   无/无效中文名: {nodes_without_zh}")
    print()
    
    # 批量生成中文名
    async def run_generation():
        return await batch_generate_chinese_names(
            graph,
            llm_config,
            max_workers=args.max_workers,
            force_regenerate=args.force
        )
    
    print("🚀 开始生成中文名...")
    name_zh_results = asyncio.run(run_generation())
    
    # 更新图谱
    updated_count = 0
    for node_id, name_zh in name_zh_results.items():
        if name_zh:
            graph.nodes[node_id]["name_zh"] = name_zh
            updated_count += 1
    
    # 保存图谱
    print(f"\n💾 保存图谱: {output_path}")
    nx.write_graphml(graph, output_path)
    print(f"✅ 完成！更新了 {updated_count} 个节点的中文名")
    
    # 最终统计
    final_nodes_with_zh = sum(1 for n in graph.nodes() 
                              if is_valid_chinese_name(graph.nodes[n].get("name_zh", "")))
    print(f"\n📊 最终统计:")
    print(f"   有有效中文名: {final_nodes_with_zh}/{len(graph.nodes)} ({final_nodes_with_zh/len(graph.nodes)*100:.1f}%)")


if __name__ == "__main__":
    main()

