#!/usr/bin/env python3
"""
逻辑提取脚本 - 将 MENTIONS 关系转换为科学逻辑关系

Pipeline步骤4: 知识生产（Logic Extraction / Causal Discovery）

功能：
1. 读取已对齐和修正的图谱（节点已干净）
2. 遍历所有边，使用LLM判断科学逻辑关系
3. 将原始 MENTIONS 关系转换为：
   - PROMOTES (促进/提升)
   - INHIBITS (抑制/防止)
   - TRIGGERS (诱发/导致)
   - CHARACTERIZED_BY (表征/观测)
   - NONE (无明确逻辑，保持MENTIONS)

输出：
- 带有科学逻辑关系的图谱（有向图）
- 关系类型统计报告

使用示例：
    python 04_produce_knowledge.py
    python 04_produce_knowledge.py --max-workers 10 --batch-size 50
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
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


# ============ 科学逻辑关系类型 ============
LOGIC_RELATION_TYPES = {
    "PROMOTES",      # 促进/提升
    "INHIBITS",      # 抑制/防止
    "TRIGGERS",      # 诱发/导致
    "CHARACTERIZED_BY",  # 表征/观测
    "NONE"           # 无明确逻辑（保持MENTIONS）
}

# 有效的科学实体类型（用于过滤边）
# 注意：步骤 02 已经将所有类型映射到这些类型，所以这里只需要包含最终类型
VALID_ENTITY_TYPES = {
    "Catalyst", "Support", "Chemical", "Phenomenon", "Metric", "Condition"
}


# ============ LLM配置加载 ============
def load_llm_config(config_path: Path) -> Optional[Dict]:
    """从YAML配置文件加载LLM配置"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        # 支持 console_kg/config.yaml 格式
        if "llm" in config and "build_stage" in config["llm"]:
            llm_build = config["llm"]["build_stage"]
            api_config = config.get("api", {}).get("openai", {})
            
            return {
                "api_key": llm_build.get("api_key") or api_config.get("api_key") or os.getenv("OPENAI_API_KEY", ""),
                "api_base": llm_build.get("api_base") or api_config.get("api_base") or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
                "model": llm_build.get("model") or llm_build.get("model_name", "gpt-4o-mini"),
            }
        else:
            # 兼容旧格式
            api_config = config.get("api", {}).get("openai", {})
            llm_config = config.get("llm", {})
            
            return {
                "api_key": api_config.get("api_key") or os.getenv("OPENAI_API_KEY", ""),
                "api_base": api_config.get("api_base") or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
                "model": llm_config.get("model", "gpt-4o-mini"),
            }
    except Exception as e:
        print(f"⚠️  加载配置失败: {e}")
        return None


# ============ 科学逻辑提取 Prompt ============
def build_logic_prompt(source: str, source_type: str, target: str, target_type: str, description: str) -> str:
    """构建科学逻辑提取的Prompt"""
    prompt = f"""You are a Senior Catalyst Chemist. Analyze the relationship between two scientific entities based on the context.

Subject: "{source}" (Type: {source_type})
Object: "{target}" (Type: {target_type})
Context: "{description}"

Task: Classify the relationship into ONE of the following Scientific Logics:

1. PROMOTES (Positive): Subject increases, enhances, or facilitates Object. 
   Examples: Promoter improves Dispersion, Catalyst increases Conversion, Support enhances Stability.

2. INHIBITS (Negative/Solution): Subject reduces, prevents, or suppresses Object. 
   Examples: Mg suppresses Coking, Support prevents Sintering, Additive reduces Poisoning.

3. TRIGGERS (Causal/Problem): Subject causes or leads to Object (usually negative). 
   Examples: High Temperature causes Sintering, Sulfur causes Poisoning, Carbon causes Deactivation.

4. CHARACTERIZED_BY (Evidence): Object is a measurement or observation method of Subject. 
   Examples: Coking is observed by TEM, Conversion is measured by GC, Dispersion is characterized by XRD.

5. NONE: No clear causal logic, just mentioned together or co-occurrence.

Output JSON ONLY (no other text):
{{
    "relation": "PROMOTES" | "INHIBITS" | "TRIGGERS" | "CHARACTERIZED_BY" | "NONE",
    "reason": "Very brief scientific explanation (max 15 words)"
}}"""
    return prompt


# ============ 单个边的逻辑提取 ============
async def extract_logic_for_edge(
    source: str,
    source_type: str,
    target: str,
    target_type: str,
    description: str,
    api_key: str,
    api_base: str,
    model: str,
    timeout: int = 30
) -> Tuple[str, str]:
    """
    使用LLM提取单个边的科学逻辑关系
    
    返回: (relation_type, reason)
    """
    try:
        prompt = build_logic_prompt(source, source_type, target, target_type, description)
        
        # 调用LLM
        response = await asyncio.wait_for(
            openai_complete_if_cache(
                model,
                prompt,
                system_prompt="你是一个专业的催化剂化学家，擅长分析科学实体之间的逻辑关系。",
                history_messages=[],
                api_key=api_key,
                base_url=api_base,
                temperature=0.0,
                max_tokens=200
            ),
            timeout=timeout
        )
        
        if not response:
            return "NONE", "LLM返回空"
        
        # 解析JSON响应
        response_text = response.strip()
        # 尝试提取JSON（可能包含markdown代码块）
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        try:
            result = json.loads(response_text)
            relation = result.get("relation", "NONE").upper()
            reason = result.get("reason", "")
            
            # 验证关系类型
            if relation not in LOGIC_RELATION_TYPES:
                relation = "NONE"
            
            return relation, reason
        except json.JSONDecodeError:
            # 如果JSON解析失败，尝试直接匹配关键词
            response_lower = response_text.lower()
            if "promotes" in response_lower or '"relation": "promotes"' in response_lower:
                return "PROMOTES", "从响应中提取"
            elif "inhibits" in response_lower or '"relation": "inhibits"' in response_lower:
                return "INHIBITS", "从响应中提取"
            elif "triggers" in response_lower or '"relation": "triggers"' in response_lower:
                return "TRIGGERS", "从响应中提取"
            elif "characterized" in response_lower or '"relation": "characterized_by"' in response_lower:
                return "CHARACTERIZED_BY", "从响应中提取"
            else:
                return "NONE", "无法解析响应"
    
    except asyncio.TimeoutError:
        return "NONE", "超时"
    except Exception as e:
        error_str = str(e)
        if "429" in error_str or "rate limit" in error_str.lower():
            raise  # 让上层处理429错误
        return "NONE", f"错误: {type(e).__name__}"


# ============ 批量提取逻辑关系 ============
async def batch_extract_logic(
    candidate_edges: List[Tuple],
    graph: nx.Graph,
    llm_config: Dict,
    max_workers: int = 5,
    batch_size: int = 50,
    timeout: int = 30
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """
    批量提取边的科学逻辑关系
    
    参数:
        candidate_edges: [(source, target, edge_data, source_type, target_type), ...]
    
    返回: {(source, target): (relation_type, reason)}
    """
    results = {}
    semaphore = asyncio.Semaphore(max_workers)
    
    async def extract_one(edge_info):
        source, target, edge_data, source_type, target_type = edge_info
        
        # 再次检查是否已经有逻辑关系（双重保险）
        existing_relation = edge_data.get("relation_type", "MENTIONS")
        if existing_relation in LOGIC_RELATION_TYPES and existing_relation != "NONE":
            # 已经有逻辑关系，直接返回，不调用LLM
            return (source, target), (existing_relation, "已存在，跳过")
        
        description = str(edge_data.get("description", ""))
        
        async with semaphore:
            # 速率限制：每个请求之间延迟（降低延迟以提高速度）
            await asyncio.sleep(0.1)  # 100ms延迟，提高到10 req/s
            
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    relation, reason = await asyncio.wait_for(
                        extract_logic_for_edge(
                            source, source_type, target, target_type, description,
                            llm_config["api_key"],
                            llm_config["api_base"],
                            llm_config["model"]
                        ),
                        timeout=timeout
                    )
                    return (source, target), (relation, reason)
                except asyncio.TimeoutError:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay * (attempt + 1))
                        continue
                    return (source, target), ("NONE", "超时")
                except Exception as e:
                    error_str = str(e)
                    # 如果是429错误，等待后重试
                    if "429" in error_str or "rate limit" in error_str.lower():
                        if attempt < max_retries - 1:
                            wait_time = retry_delay * (2 ** attempt)  # 指数退避：2s, 4s, 8s
                            await asyncio.sleep(wait_time)
                            continue
                    # 其他错误或重试次数用完
                    if attempt == max_retries - 1:
                        return (source, target), ("NONE", f"错误: {type(e).__name__}")
                    await asyncio.sleep(retry_delay)
            
            return (source, target), ("NONE", "重试失败")
    
    print(f"\n🔬 开始批量提取科学逻辑关系...")
    print(f"   候选边数: {len(candidate_edges)}")
    print(f"   并发数: {max_workers}, 批处理大小: {batch_size}, 超时: {timeout}秒")
    print(f"   ⚠️  已添加速率限制（100ms延迟）和429错误重试机制")
    
    success_count = 0
    error_count = 0
    
    # 分批处理，显示进度
    total_batches = (len(candidate_edges) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(candidate_edges), batch_size), desc="  提取逻辑批次", total=total_batches):
        batch = candidate_edges[i:i+batch_size]
        batch_num = i // batch_size + 1
        print(f"  📦 处理批次 {batch_num}/{total_batches} ({len(batch)} 条边)...")
        
        tasks = [extract_one(edge_info) for edge_info in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        batch_success = 0
        for j, result in enumerate(batch_results):
            edge_info = batch[j]
            source, target = edge_info[0], edge_info[1]
            
            # 确保source和target都是有效的字符串
            if not source or not target:
                error_count += 1
                if error_count <= 5:
                    print(f"  ⚠️  边 ({source}, {target}) 节点ID无效，跳过")
                continue
            
            if isinstance(result, Exception):
                error_count += 1
                results[(source, target)] = ("NONE", f"异常: {str(result)[:100]}")
                if error_count <= 5:  # 只显示前5个错误
                    print(f"  ⚠️  边 ({source[:30]}, {target[:30]}) 处理异常: {str(result)[:100]}")
            else:
                edge_key, (relation, reason) = result
                # 验证edge_key中的节点ID
                if edge_key and len(edge_key) == 2:
                    key_source, key_target = edge_key
                    if key_source and key_target:
                        results[edge_key] = (relation, reason)
                        if relation != "NONE":
                            success_count += 1
                            batch_success += 1
                    else:
                        error_count += 1
                        if error_count <= 5:
                            print(f"  ⚠️  边键无效: {edge_key}，使用原始边信息")
                        results[(source, target)] = (relation, reason)
                else:
                    error_count += 1
                    if error_count <= 5:
                        print(f"  ⚠️  边键格式错误: {edge_key}，使用原始边信息")
                    results[(source, target)] = (relation, reason)
        
        print(f"  ✅ 批次 {batch_num} 完成: {batch_success}/{len(batch)} 条边提取到逻辑关系")
    
    if error_count > 0:
        print(f"  ⚠️  总失败数: {error_count}")
    
    print(f"  ✅ 成功提取 {success_count} 条逻辑关系（非NONE）")
    
    return results


# ============ 主处理函数 ============
def produce_knowledge(
    graph: nx.Graph,
    llm_config: Optional[Dict] = None,
    max_workers: int = 5,
    batch_size: int = 50
) -> nx.DiGraph:
    """
    将图谱中的 MENTIONS 关系转换为科学逻辑关系
    
    返回: 带有逻辑关系的有向图
    """
    print(f"\n🔬 开始知识生产（逻辑提取）...")
    print(f"   原始图谱: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    
    # 创建新的有向图
    logic_graph = nx.DiGraph()
    
    # 复制节点信息（节点已经干净了）
    for node_id, node_data in graph.nodes(data=True):
        logic_graph.add_node(node_id, **node_data)
    
    # 筛选：只处理科学实体之间的边（跳过已有逻辑关系的边）
    candidate_edges = []
    skipped_existing = 0
    for u, v, edge_data in graph.edges(data=True):
        u_type = graph.nodes[u].get("entity_type", "Unknown")
        v_type = graph.nodes[v].get("entity_type", "Unknown")
        
        # 只处理有效科学实体类型之间的边
        if u_type in VALID_ENTITY_TYPES and v_type in VALID_ENTITY_TYPES:
            # 检查是否已经有逻辑关系（不是 MENTIONS）
            existing_relation = edge_data.get("relation_type", "MENTIONS")
            if existing_relation in LOGIC_RELATION_TYPES and existing_relation != "NONE":
                # 已经有逻辑关系，跳过
                skipped_existing += 1
                continue
            
            candidate_edges.append((u, v, edge_data, u_type, v_type))
    
    print(f"  ✅ 筛选出 {len(candidate_edges)} 条科学实体之间的边")
    if skipped_existing > 0:
        print(f"  ⏭️  跳过 {skipped_existing} 条已有逻辑关系的边（避免重复处理）")
    
    # 如果没有LLM配置，使用规则匹配（增强版）
    if not llm_config or not LLM_AVAILABLE:
        print("  ⚠️  未配置LLM，使用规则匹配（关键词 + 逻辑增强）")
        logic_results = {}
        inhibits_count = 0
        
        # 定义有效的源和目标类型（更严格的过滤）
        valid_sources = {'Catalyst', 'Support', 'Condition', 'Chemical'}
        valid_targets = {'Phenomenon', 'Metric', 'Chemical'}
        
        for u, v, edge_data, u_type, v_type in candidate_edges:
            # 确保u和v都是有效的节点ID
            if not u or not v or u == "" or v == "":
                continue
            
            # 检查是否已经有逻辑关系（规则匹配也跳过已存在的）
            existing_relation = edge_data.get("relation_type", "MENTIONS")
            if existing_relation in LOGIC_RELATION_TYPES and existing_relation != "NONE":
                # 已经有逻辑关系，跳过
                logic_results[(u, v)] = (existing_relation, "已存在，跳过")
                continue
            
            # 更严格的类型过滤：只看 催化剂/载体/条件 -> 现象/指标
            if u_type not in valid_sources or v_type not in valid_targets:
                continue
            
            description = str(edge_data.get("description", "")).lower()
            relation = "NONE"
            
            # === 逻辑增强规则 (Logic Boosting) ===
            
            # 1. 抑制/防止 (最重要，优先匹配)
            if any(word in description for word in ["suppress", "prevent", "inhibit", "reduce coke", "reduce sintering", "anti-", "decrease", "avoid"]):
                relation = "INHIBITS"
                inhibits_count += 1
            
            # 2. 促进/提升 (包含 Stability -> Inhibits 的隐式转换)
            elif any(word in description for word in ["improve", "increase", "enhance", "promote", "boost", "facilitate", "high"]):
                # 特殊规则：提升稳定性 = 抑制失活
                if "stability" in description and ("catalyst" in str(u).lower() or "support" in str(u).lower()):
                    relation = "INHIBITS"
                    inhibits_count += 1
                else:
                    relation = "PROMOTES"
            
            # 3. 诱发/导致 (负面)
            elif any(word in description for word in ["cause", "lead to", "trigger", "induce", "result in", "formation of coke"]):
                relation = "TRIGGERS"
            
            # 4. 表征/证据
            elif any(word in description for word in ["shown by", "observed", "measured", "characteriz", "analysis", "detect"]):
                relation = "CHARACTERIZED_BY"
            
            # 只保存有逻辑关系的边
            if relation != "NONE":
                logic_results[(u, v)] = (relation, "规则匹配+逻辑增强")
        
        print(f"  ✅ 规则匹配完成，其中 INHIBITS (高价值) 边数: {inhibits_count}")
    else:
        # 使用LLM提取
        async def run_extraction():
            return await batch_extract_logic(
                candidate_edges,
                graph,
                llm_config,
                max_workers=max_workers,
                batch_size=batch_size
            )
        
        logic_results = asyncio.run(run_extraction())
    
    # 构建新的逻辑图谱（修复：确保u和v正确传递）
    relation_stats = Counter()
    skipped_edges = 0
    
    for edge_key, (relation, reason) in logic_results.items():
        # 验证边键格式
        if not edge_key or not isinstance(edge_key, tuple) or len(edge_key) != 2:
            skipped_edges += 1
            if skipped_edges <= 5:
                print(f"  ⚠️  跳过无效边键: {edge_key}")
            continue
        
        # 解包边键，确保u和v都是有效的节点ID
        source_node, target_node = edge_key
        
        # 严格验证节点ID（不能是空字符串或None）
        if not source_node or not target_node:
            skipped_edges += 1
            if skipped_edges <= 5:
                print(f"  ⚠️  跳过无效节点ID的边: source=\"{source_node}\", target=\"{target_node}\"")
            continue
        
        # 转换为字符串并去除空白
        source_node = str(source_node).strip()
        target_node = str(target_node).strip()
        
        if not source_node or not target_node:
            skipped_edges += 1
            if skipped_edges <= 5:
                print(f"  ⚠️  跳过空节点ID的边: source=\"{source_node}\", target=\"{target_node}\"")
            continue
        
        # 确保节点存在于图中
        if source_node not in graph.nodes or target_node not in graph.nodes:
            skipped_edges += 1
            if skipped_edges <= 5:
                print(f"  ⚠️  跳过节点不存在的边: {source_node} -> {target_node}")
            continue
        
        # 获取原始边数据
        edge_data = graph[source_node][target_node] if graph.has_edge(source_node, target_node) else {}
        
        # 获取源节点和目标节点的原始描述（三元组：source description, relation, target description）
        source_node_data = graph.nodes[source_node]
        target_node_data = graph.nodes[target_node]
        source_description = str(source_node_data.get("description", "")).strip()
        target_description = str(target_node_data.get("description", "")).strip()
        
        # 如果关系是NONE，保持MENTIONS；否则使用逻辑关系
        if relation == "NONE":
            relation_type = "MENTIONS"
        else:
            relation_type = relation
        
        # 构建边属性（避免重复参数）
        edge_attrs = {
            "relation_type": relation_type,
            "logic_type": relation,  # 原始逻辑类型（包括NONE）
            "reason": reason,
            "original_description": edge_data.get("description", ""),  # 边的原始描述
            "source_description": source_description,  # 源节点的描述（三元组的一部分）
            "target_description": target_description,  # 目标节点的描述（三元组的一部分）
            "weight": edge_data.get("weight", 1.0),
        }
        
        # 添加其他属性（排除已设置的，注意：这里用val避免覆盖target_node）
        excluded_keys = {"relation_type", "description", "weight"}
        for k, attr_val in edge_data.items():
            if k not in excluded_keys:
                edge_attrs[k] = attr_val
        
        # 添加边（确保使用正确的source_node和target_node）
        logic_graph.add_edge(source_node, target_node, **edge_attrs)
        relation_stats[relation_type] += 1
    
    if skipped_edges > 0:
        print(f"\n⚠️  跳过了 {skipped_edges} 条无效边")
    
    print(f"\n📊 逻辑关系统计:")
    for rel_type, count in relation_stats.most_common():
        print(f"  {rel_type}: {count}")
    
    return logic_graph


# ============ 主函数 ============
def main():
    parser = argparse.ArgumentParser(
        description="逻辑提取 - 将MENTIONS关系转换为科学逻辑关系",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认配置
  python 04_produce_knowledge.py

  # 自定义参数
  python 04_produce_knowledge.py --max-workers 10 --batch-size 50

  # 指定输入输出文件
  python 04_produce_knowledge.py --input rag_storage/graph_aligned.graphml --output rag_storage/graph_logic.graphml
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned_fixed.graphml",
        help="输入GraphML文件（已对齐和修正的图谱）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出GraphML文件（带逻辑关系的图谱，默认与输入同目录）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="LLM配置文件路径",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="最大并发数（默认10，可提高速度）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="批处理大小（默认50）",
    )
    
    args = parser.parse_args()
    
    if not LLM_AVAILABLE:
        print("⚠️  警告: LLM功能不可用，将使用规则匹配（关键词）")
    
    input_path = Path(args.input)
    
    # 如果未指定输出路径，使用输入文件同目录
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}_logic.graphml"
    
    config_path = Path(args.config)
    
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        return
    
    print("=" * 80)
    print("逻辑提取 - 知识生产（Logic Extraction）")
    print("=" * 80)
    print()
    print("目标：")
    print("  - 将 MENTIONS 关系转换为科学逻辑关系")
    print("  - PROMOTES: 促进/提升")
    print("  - INHIBITS: 抑制/防止")
    print("  - TRIGGERS: 诱发/导致")
    print("  - CHARACTERIZED_BY: 表征/观测")
    print()
    
    # 加载LLM配置
    llm_config = None
    if LLM_AVAILABLE:
        llm_config = load_llm_config(config_path)
        if llm_config:
            print(f"✅ LLM配置加载成功:")
            print(f"   Model: {llm_config['model']}")
            print(f"   API Base: {llm_config['api_base']}")
        else:
            print(f"⚠️  无法加载LLM配置: {config_path}")
            print("   将使用规则匹配（关键词）")
    print()
    
    # 加载图谱
    print(f"📖 加载图谱: {input_path}")
    graph = nx.read_graphml(input_path)
    print(f"✅ 成功加载: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    print()
    
    # 执行逻辑提取
    logic_graph = produce_knowledge(
        graph,
        llm_config=llm_config,
        max_workers=args.max_workers,
        batch_size=args.batch_size
    )
    
    # 保存结果
    print(f"\n💾 保存逻辑图谱: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(logic_graph, output_path)
    print("✅ 保存完成")
    
    # 打印统计
    print("\n" + "=" * 80)
    print("📊 逻辑提取统计:")
    print("=" * 80)
    print(f"  原始边数: {len(graph.edges)}")
    print(f"  逻辑边数: {len(logic_graph.edges)}")
    
    # 统计关系类型
    relation_types = Counter()
    for u, v, data in logic_graph.edges(data=True):
        rel_type = data.get("relation_type", "MENTIONS")
        relation_types[rel_type] += 1
    
    print(f"\n  关系类型分布:")
    for rel_type, count in relation_types.most_common():
        percentage = count / len(logic_graph.edges) * 100 if logic_graph.edges else 0
        print(f"    {rel_type}: {count} ({percentage:.1f}%)")
    
    print("\n" + "=" * 80)
    print("✅ 逻辑提取完成！")
    print("=" * 80)
    print()
    print("💡 结果说明:")
    print(f"  - 逻辑图谱: {output_path}")
    print("  - 图谱现在包含科学逻辑关系（PROMOTES, INHIBITS, TRIGGERS, CHARACTERIZED_BY）")
    print("  - 可以用于因果发现和知识可视化")
    print()
    print("💡 下一步:")
    print("  1. 检查逻辑关系是否正确")
    print("  2. 导入Neo4j进行可视化")
    print("  3. 生成Sankey图展示失活机理")


if __name__ == "__main__":
    main()

