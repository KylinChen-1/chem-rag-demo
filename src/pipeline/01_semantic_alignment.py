#!/usr/bin/env python3
"""
语义对齐脚本 - 化学实体统一对齐（极简版）

功能：
1. 过滤科学实体，去除chunk/document等非科学实体
2. 使用宽相似度阈值（0.7-0.9）筛选候选实体对
3. 使用LLM精确判断复杂化学概念是否为同一实体
4. 生成极简"化学物性卡片"（Minimalist Representation）- 只保留3个字段

极简卡片格式（Gold Standard）：
- canonical_id: 唯一标识符（逻辑层用，如 Ni/Al2O3, H2, Coking）
- name_zh: 中文标签（展示层用，如 镍/氧化铝, 氢气, 积碳）
- entity_type: 实体类型（筛选层用，只分5类：Catalyst, Support, Condition, Phenomenon, Metric）

LLM处理复杂概念：
- "Ni/gamma-Al2O3" = "Nickel supported on alumina" → canonical: "Ni/Al2O3"
- "Coke formation" = "Coking" → canonical: "Coking"
- 自动去除噪音词（fresh, calcined, synthesized等）

效果：
- 无论原文是 H2 还是 Hydrogen，都指向同一个 canonical_id
- 消除文本噪音，确保实体唯一性
- 图谱轻量化，查询速度快

使用示例：
    python semantic_alignment.py
    python semantic_alignment.py --similarity-threshold 0.85 --llm-threshold 0.70
"""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, Counter
import networkx as nx
import yaml
from tqdm import tqdm
import difflib

# LLM相关导入
try:
    from lightrag.llm.openai import openai_complete_if_cache
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("⚠️  警告: 无法导入 lightrag.llm.openai，LLM功能将不可用")


# ============ 科学实体类型定义 ============
SCIENTIFIC_ENTITY_TYPES = {
    "equation",
    "thermodynamic equation",
    "chemical equation",
    "reaction equation",
    "chemical",
    "chemicalelement",
    "concept",
    "method",
    "naturalobject",
    "artifact",  # 人造物（载体、催化剂等）
    "equipment",  # 设备（反应器等）
    # 以下可能是科学实体的一部分
    "variable",
    "constant",
    "catalyst",
    "compound",
    "chemicalcompound",
    "material",
    "element",
    "gas",
    "measurement",
    "metric",
    "process",
    "reaction",
    "product",
}

# 非科学实体类型（需要过滤）
NON_SCIENTIFIC_ENTITY_TYPES = {
    "chunk",
    "document",
    "file",
    "text",
    "paragraph",
    "section",
    "page",
}

# 实体类型黑名单（需要明确排除的类型）
ENTITY_TYPE_BLACKLIST = {
    "mathematical equation",
    "equation",
    "figure",
    "table",
    "section",
    "study",
    "result",
    "metadata",
    "reference",
}

# 实体名称黑名单（需要明确排除的实体名称，不区分大小写）
ENTITY_NAME_BLACKLIST = {
    "mathematical equation",
    "equation",
    "figure",
    "table",
    "section",
    "study",
    "result",
    "metadata",
    "reference",
}

# 实体名称关键词黑名单（如果名称包含这些关键词，也会被过滤）
ENTITY_NAME_KEYWORD_BLACKLIST = {
    "belong to",
    "belongs to",
}


def is_scientific_entity(entity_type: str, entity_name: str = "") -> bool:
    """
    判断是否是科学实体
    
    参数:
        entity_type: 实体类型
        entity_name: 实体名称（可选，用于名称黑名单检查）
    """
    if not entity_type:
        return False
    entity_type_lower = entity_type.lower()
    
    # 明确排除非科学实体类型
    if entity_type_lower in NON_SCIENTIFIC_ENTITY_TYPES:
        return False
    
    # 检查实体类型黑名单
    if entity_type_lower in ENTITY_TYPE_BLACKLIST:
        return False
    
    # 检查实体名称黑名单（如果提供了名称）
    if entity_name:
        entity_name_lower = entity_name.lower().strip()
        if entity_name_lower in ENTITY_NAME_BLACKLIST:
            return False
        # 检查名称是否以黑名单中的词开头或包含
        for blacklisted in ENTITY_NAME_BLACKLIST:
            if entity_name_lower.startswith(blacklisted + " ") or \
               entity_name_lower == blacklisted:
                return False
        # 检查名称是否包含关键词黑名单
        for keyword in ENTITY_NAME_KEYWORD_BLACKLIST:
            if keyword in entity_name_lower:
        return False
    
    # 检查是否是科学实体类型
    return entity_type_lower in SCIENTIFIC_ENTITY_TYPES


def filter_scientific_entities(graph: nx.Graph) -> nx.Graph:
    """
    过滤出只包含科学实体的子图
    
    返回: 只包含科学实体的图
    """
    print("\n🔬 过滤科学实体...")
    
    scientific_nodes = []
    blacklisted_count = 0
    for node_id, node_data in graph.nodes(data=True):
        entity_type = node_data.get("entity_type", "unknown")
        entity_name = node_id  # 使用节点ID作为实体名称
        # 如果有 canonical_id，优先使用
        if "canonical_id" in node_data:
            entity_name = node_data.get("canonical_id", node_id)
        
        if is_scientific_entity(entity_type, entity_name):
            scientific_nodes.append(node_id)
        else:
            # 统计被黑名单过滤的节点
            entity_type_lower = entity_type.lower()
            entity_name_lower = entity_name.lower()
            if entity_type_lower in ENTITY_TYPE_BLACKLIST or \
               entity_name_lower in ENTITY_NAME_BLACKLIST:
                blacklisted_count += 1
    
    # 创建子图（只包含科学实体及其之间的边）
    scientific_graph = graph.subgraph(scientific_nodes).copy()
    
    print(f"  ✅ 原始节点数: {len(graph.nodes)}")
    print(f"  ✅ 科学实体数: {len(scientific_nodes)}")
    print(f"  ✅ 过滤掉: {len(graph.nodes) - len(scientific_nodes)} 个非科学实体")
    if blacklisted_count > 0:
        print(f"  ⚠️  其中黑名单过滤: {blacklisted_count} 个实体")
    print(f"  ✅ 原始边数: {len(graph.edges)}")
    print(f"  ✅ 科学实体边数: {len(scientific_graph.edges)}")
    
    return scientific_graph


# ============ 化学知识验证（硬规则，防止误合并）============
def should_not_merge_chemically(name1: str, name2: str, desc1: str = "", desc2: str = "") -> bool:
    """
    【化学硬约束 V2.0】返回 True 表示绝对不能合并
    
    覆盖：金属成分、氧化物、晶型、载体类型、反应编号、吸附物种
    这是 KDD 论文里可以大书特书的 "Chemical-Constraint Entity Alignment (CC-EA)" 算法
    
    返回 True 表示绝对不能合并（化学成分冲突）
    """
    n1, n2 = name1.lower(), name2.lower()
    
    # ================= 1. 核心成分指纹 (Metal Fingerprint) =================
    # 解决 Ni vs NiCo, Pt vs PtSn
    # 使用非单词边界匹配，支持连续金属元素（如 nico, nipt, copt）
    metal_pattern = r'(ni|co|fe|cu|pt|pd|ru|rh|ir|au|ag|sn|mn|zn|mg|ca)'
    metals1 = set(re.findall(metal_pattern, n1))
    metals2 = set(re.findall(metal_pattern, n2))
    # 集合不相等则拦截 (如 {ni} != {ni, co})
    if metals1 and metals2 and metals1 != metals2:
        return True

    # ================= 2. 载体/氧化物互斥 (Support Mismatch) =================
    # 解决 Al2O3 vs SiO2 vs MgO vs TiO2
    # 提取所有常见的氧化物/载体关键词
    support_keywords = ['al2o3', 'alumina', 'sio2', 'silica', 'mgo', 'magnesia', 
                       'tio2', 'titania', 'zro2', 'zirconia', 'ceo2', 'ceria', 'zeolite', 'cnt']
    
    # 载体同义词映射（归一化处理）
    support_synonyms = {
        'al2o3': {'al2o3', 'alumina'},
        'alumina': {'al2o3', 'alumina'},
        'sio2': {'sio2', 'silica'},
        'silica': {'sio2', 'silica'},
        'mgo': {'mgo', 'magnesia'},
        'magnesia': {'mgo', 'magnesia'},
    }
    
    sup1 = {s for s in support_keywords if s in n1}
    sup2 = {s for s in support_keywords if s in n2}
    
    # 归一化：将同义词合并
    sup1_normalized = set()
    for s in sup1:
        if s in support_synonyms:
            sup1_normalized.update(support_synonyms[s])
        else:
            sup1_normalized.add(s)
    
    sup2_normalized = set()
    for s in sup2:
        if s in support_synonyms:
            sup2_normalized.update(support_synonyms[s])
        else:
            sup2_normalized.add(s)
    
    # 如果两者都明确提到了载体，但载体不同 -> 拦截
    # 例如：Ni/Al2O3 vs Ni/SiO2 -> 归一化后仍不相交 -> True
    if sup1_normalized and sup2_normalized and not sup1_normalized.intersection(sup2_normalized):
        return True

    # ================= 3. 晶型/形态冲突 (Phase/Morphology) =================
    # 解决 gamma-Al2O3 vs alpha-Al2O3, Filamentous vs Amorphous
    phases = ['gamma', 'alpha', 'beta', 'theta', 'delta', 'amorphous', 'filamentous', 'graphitic', 'bulk', 'nanoparticle']
    p1 = {p for p in phases if p in n1}
    p2 = {p for p in phases if p in n2}
    
    # 如果两个都提到了晶型/形态，且完全没有交集 -> 拦截
    if p1 and p2 and not p1.intersection(p2):
        return True

    # ================= 4. 反应编号/方程式冲突 (Reaction ID) =================
    # 解决 H Adsorption (R1) vs H Adsorption (R25)
    # 提取 Rx, R-x, Reaction x, (R1), [R1] 等格式
    r_nums1 = set(re.findall(r'(?:reaction|rxn|eq|equation)[\s\-]*r?(\d+)|[\(\[]\s*r?(\d+)\s*[\)\]]', n1))
    r_nums2 = set(re.findall(r'(?:reaction|rxn|eq|equation)[\s\-]*r?(\d+)|[\(\[]\s*r?(\d+)\s*[\)\]]', n2))
    
    # 展平元组（因为 findall 可能返回元组）
    r_nums1_flat = {num for tup in r_nums1 for num in tup if num}
    r_nums2_flat = {num for tup in r_nums2 for num in tup if num}
    
    # 如果都有编号，且编号不同 -> 拦截
    if r_nums1_flat and r_nums2_flat and r_nums1_flat != r_nums2_flat:
        return True

    # ================= 5. 吸附质冲突 (Adsorbate Mismatch) =================
    # 解决 H Adsorption vs CO Adsorption
    # 提取 "X Adsorption" 中的 X
    ads_pattern = r'\b(h|co|co2|ch4|h2o|o2|n2)\s+adsorption'
    ads1 = set(re.findall(ads_pattern, n1))
    ads2 = set(re.findall(ads_pattern, n2))
    
    if ads1 and ads2 and ads1 != ads2:
        return True

    # ================= 6. 不同氧化物价态 (NiO != Ni2O3, CoO != Co3O4) =================
    # 恢复氧化物价态检测（V2.0 补充）
    oxide_patterns = [
        (r'ni\s*o\b(?!\d)', r'ni\s*2\s*o\s*3'),  # NiO vs Ni2O3
        (r'ni\s*2\s*o\s*3', r'ni\s*o\b(?!\d)'),  # Ni2O3 vs NiO
        (r'co\s*o\b(?!\d)', r'co\s*3\s*o\s*4'),  # CoO vs Co3O4
        (r'co\s*3\s*o\s*4', r'co\s*o\b(?!\d)'),  # Co3O4 vs CoO
    ]
    for pattern1, pattern2 in oxide_patterns:
        if (re.search(pattern1, n1) and re.search(pattern2, n2)) or \
           (re.search(pattern1, n2) and re.search(pattern2, n1)):
            return True

    return False


# ============ 相似度计算 ============
def calculate_similarity(name1: str, name2: str) -> float:
    """计算两个实体名称的相似度"""
    if not name1 or not name2:
        return 0.0
    
    # 精确匹配
    if name1 == name2:
        return 1.0
    
    # 归一化后匹配
    norm1 = name1.lower().strip()
    norm2 = name2.lower().strip()
    if norm1 == norm2:
        return 1.0
    
    # SequenceMatcher 相似度
    similarity = difflib.SequenceMatcher(None, norm1, norm2).ratio()
    
    return similarity


# ============ LLM配置加载 ============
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


# ============ 实体类型分类（极简4-5类）============
ENTITY_TYPE_MAPPING = {
    "Catalyst": ["catalyst", "catalytic", "metal", "element", "compound"],
    "Support": ["support", "carrier", "substrate", "material"],
    "Condition": ["temperature", "pressure", "condition", "process", "reaction"],
    "Phenomenon": ["phenomenon", "effect", "deactivation", "sintering", "coking", "poisoning"],
    "Metric": ["metric", "measurement", "performance", "efficiency", "conversion", "selectivity"]
}

# 物质类实体（需要提取化学式）
MATERIAL_ENTITY_TYPES = {"Catalyst", "Support", "Chemical", "Material", "Compound", "Element"}

# 概念类实体（需要保留物理意义）
CONCEPT_ENTITY_TYPES = {"Metric", "Phenomenon", "Condition", "Equation", "Process", "Reaction"}

def normalize_entity_type(entity_type: str) -> str:
    """将实体类型归一化为4-5类"""
    if not entity_type:
        return "Metric"  # 默认
    
    entity_type_lower = entity_type.lower()
    
    for canonical_type, keywords in ENTITY_TYPE_MAPPING.items():
        if any(kw in entity_type_lower for kw in keywords):
            return canonical_type
    
    # 特殊规则
    if "equation" in entity_type_lower:
        return "Metric"
    if "chemical" in entity_type_lower or "compound" in entity_type_lower:
        return "Catalyst"
    
    return "Metric"  # 默认


# ============ LLM判断是否为同一实体（极简版）============
async def check_same_entity_with_llm(
    entity1: str,
    entity2: str,
    entity_type1: str,
    entity_type2: str,
    description1: str,
    description2: str,
    similarity: float,
    api_key: str,
    api_base: str,
    model: str
) -> Tuple[bool, str, Dict]:
    """
    使用LLM判断两个实体是否为同一化学实体（极简输出）
    
    返回: (是否同一实体, 判断原因, 极简卡片数据 {canonical_id, name_zh, entity_type})
    """
    if not LLM_AVAILABLE:
        return False, "LLM不可用", {}
    
    # 判断实体类型，使用不同的Prompt策略
    type1_normalized = normalize_entity_type(entity_type1)
    type2_normalized = normalize_entity_type(entity_type2)
    
    # 确定使用哪种策略（如果两个都是物质类，用物质策略；否则用概念策略）
    is_material_type = (type1_normalized in MATERIAL_ENTITY_TYPES and 
                       type2_normalized in MATERIAL_ENTITY_TYPES)
    
    if is_material_type:
        # === 物质类 Prompt：提取化学式 ===
        task_instruction = """
Rules for Material Entities (Catalyst, Support, Chemical):
1. **Unify Complex Synonyms:** 
   - "Ni supported on alumina" IS "Ni/Al2O3"
   - "Ni/gamma-Al2O3" IS "Ni/Al2O3" (ignore crystal phase unless critical)
   - "H2" = "Hydrogen" → canonical: "H2"
   - "CO2" = "Carbon Dioxide" → canonical: "CO2"

2. **Strip Noise Words:** Remove modifiers like "fresh", "calcined", "synthesized", "spent" unless they define identity.

3. **Extract Core Formula:** Focus on the essential chemical composition/formula.
"""
    else:
        # === 概念类 Prompt：保留物理意义 ===
        task_instruction = """
Rules for Concept Entities (Metric, Phenomenon, Condition, Equation):
1. **KEEP Physical Meaning:** Do NOT reduce a property/process to just the chemical.
   - "CH4 Conversion Rate" → "CH4 Conversion" (NOT "CH4")
   - "Adsorption Free Energy" → "Adsorption Free Energy" (NOT "Ni/C")
   - "Temperature 800K" → "800 K"
   - "Coke Formation Rate" → "Coking Rate" (NOT "Coking" alone)

2. **Standardize Chemical Names:** Convert full names to formulas when appropriate.
   - "Methane Conversion" → "CH4 Conversion"
   - "Carbon Dioxide Flow" → "CO2 Flow"

3. **Preserve Key Concepts:** Keep words like Conversion, Energy, Rate, Efficiency, Temperature, Pressure.
"""
    
    prompt = f"""Role: Expert Chemist specializing in Knowledge Graph normalization.

Task: Determine if two entities refer to the same concept, and provide minimal canonical representation.

Entity A: {entity1} (type: {entity_type1})
Entity B: {entity2} (type: {entity_type2})
Similarity: {similarity:.3f}

{task_instruction}

Return JSON format:
{{
    "is_same_entity": true/false,
    "reason": "brief reason",
    "canonical_id": "shortest standard ID (e.g., Ni/Al2O3, H2, CH4 Conversion, Adsorption Energy)",
    "name_zh": "Chinese name (e.g., 镍/氧化铝, 氢气, 甲烷转化率, 吸附能)",
    "entity_type": "one of: Catalyst, Support, Condition, Phenomenon, Metric"
}}

Requirements:
- ONLY return JSON, no other text
- For materials: canonical_id should be chemical formula (e.g., H2, Ni/Al2O3)
- For concepts: canonical_id should keep physical meaning (e.g., CH4 Conversion, Adsorption Energy)
- If is_same_entity=false, canonical_id/name_zh can be empty
- entity_type must be one of the 5 categories only"""

    try:
        response = await openai_complete_if_cache(
            model,
            prompt,
            system_prompt="你是一个专业的化学知识图谱专家，擅长实体对齐和术语归一化。",
            history_messages=[],
            api_key=api_key,
            base_url=api_base,
            temperature=0,
            max_tokens=800,
        )
        
        # 解析响应
        response_text = response.strip()
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(response_text)
        
        is_same = bool(result.get("is_same_entity", False))
        reason = result.get("reason", "")
        
        # 极简卡片：只保留3个字段
        card_data = {}
        if is_same:
            card_data = {
                "canonical_id": result.get("canonical_id", ""),
                "name_zh": result.get("name_zh", ""),
                "entity_type": normalize_entity_type(result.get("entity_type", ""))
            }
        
        return is_same, reason, card_data
    
    except Exception as e:
        return False, f"LLM错误: {str(e)[:100]}", {}


# ============ 批量LLM判断 ============
async def batch_check_entities_with_llm(
    candidate_pairs: List[Tuple],
    graph: nx.Graph,
    llm_config: Dict,
    max_workers: int = 20,  # 增加默认并发数
    batch_size: int = 50,
    timeout: int = 30
) -> Dict[Tuple, Tuple[bool, str, Dict]]:
    """
    批量使用LLM判断实体对是否为同一实体
    
    返回: {(entity1, entity2): (is_same, reason, chemical_card)}
    """
    results = {}
    semaphore = asyncio.Semaphore(max_workers)
    
    async def check_one(pair_info):
        entity1, entity2, entity_type1, entity_type2, similarity = pair_info
        
        node1 = graph.nodes[entity1]
        node2 = graph.nodes[entity2]
        desc1 = str(node1.get("description", ""))
        desc2 = str(node2.get("description", ""))
        
        async with semaphore:
            # 添加速率限制：每个请求之间延迟（优化：从200ms降到50ms）
            await asyncio.sleep(0.05)  # 50ms延迟，约20 req/s
            
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    # 添加超时保护
                    is_same, reason, chemical_card = await asyncio.wait_for(
                        check_same_entity_with_llm(
                            entity1, entity2, entity_type1, entity_type2,
                            desc1, desc2, similarity,
                            llm_config["api_key"],
                            llm_config["api_base"],
                            llm_config["model"]
                        ),
                        timeout=timeout
                    )
                    return (entity1, entity2), (is_same, reason, chemical_card)
                except asyncio.TimeoutError:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay * (attempt + 1))
                        continue
                    return (entity1, entity2), (False, "超时", {})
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
                        return (entity1, entity2), (False, f"异常: {error_str[:50]}", {})
                    await asyncio.sleep(retry_delay)
            
            return (entity1, entity2), (False, "重试失败", {})
    
    print(f"\n🤖 使用LLM判断 {len(candidate_pairs)} 对候选实体...")
    print(f"   并发数: {max_workers}, 批处理大小: {batch_size}, 超时: {timeout}秒")
    print(f"   ⚠️  已添加速率限制（50ms延迟，约20 req/s）和429错误重试机制")
    
    # 分批处理，显示进度
    total_batches = (len(candidate_pairs) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(candidate_pairs), batch_size), desc="  LLM判断批次", total=total_batches):
        batch = candidate_pairs[i:i+batch_size]
        batch_num = i // batch_size + 1
        print(f"  📦 处理批次 {batch_num}/{total_batches} ({len(batch)} 对实体)...")
        
        tasks = [check_one(pair_info) for pair_info in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        success_count = 0
        for result in batch_results:
            if isinstance(result, Exception):
                print(f"  ⚠️  批次异常: {str(result)[:100]}")
            else:
                key, value = result
                results[key] = value
                if value[0]:  # is_same
                    success_count += 1
        
        print(f"  ✅ 批次 {batch_num} 完成: {success_count}/{len(batch)} 对判断为同一实体")
    
    return results


# ============ 选择代表实体 ============
def select_representative_entity(
    entities: List[str],
    graph: nx.Graph,
    chemical_cards: Dict[str, Dict] = None
) -> str:
    """
    从一组实体中选择代表实体
    
    优先级：
    1. 有化学物性卡片的（标准名称）
    2. 度（连接数）最高的
    3. 名称最短的（最简洁）
    """
    if not entities:
        return ""
    
    if len(entities) == 1:
        return entities[0]
    
    # 优先选择有化学物性卡片的
    if chemical_cards:
        for entity in entities:
            if entity in chemical_cards:
                return entity
    
    # 计算每个实体的得分
    scores = []
    for entity_id in entities:
        node_data = graph.nodes[entity_id]
        
        # 度（连接数）
        degree = graph.degree(entity_id)
        
        # 名称长度（越短越好）
        name_len = len(entity_id)
        
        # 综合得分：度 * 1000 - 名称长度
        score = degree * 1000 - name_len
        
        scores.append((score, entity_id))
    
    # 返回得分最高的
    scores.sort(reverse=True)
    return scores[0][1]


# ============ 为单个实体生成极简卡片 ============
async def generate_card_for_single_entity(
    entity_id: str,
    entity_type: str,
    description: str,
    api_key: str,
    api_base: str,
    model: str
) -> Dict:
    """
    为单个科学实体生成极简卡片（只保留3个字段）
    
    返回: {canonical_id, name_zh, entity_type}
    """
    if not LLM_AVAILABLE:
        return {}
    
    # 判断实体类型，使用不同的Prompt策略
    entity_type_normalized = normalize_entity_type(entity_type)
    is_material = entity_type_normalized in MATERIAL_ENTITY_TYPES
    
    if is_material:
        # === 物质类 Prompt：提取化学式 ===
        task_instruction = """
Rules for Material Entities (Catalyst, Support, Chemical):
1. **Extract Core Formula:** Focus on essential chemical composition
   - "Ni supported on alumina" → "Ni/Al2O3"
   - "Hydrogen" → "H2"
   - "Carbon Dioxide" → "CO2"

2. **Strip Noise:** Remove words like "fresh", "calcined", "synthesized" unless critical

3. **Minimal Output:** ONLY 3 fields needed
"""
    else:
        # === 概念类 Prompt：保留物理意义 ===
        task_instruction = """
Rules for Concept Entities (Metric, Phenomenon, Condition, Equation):
1. **KEEP Physical Meaning:** Do NOT reduce a property/process to just the chemical
   - "CH4 Conversion Rate" → "CH4 Conversion" (NOT "CH4")
   - "Adsorption Free Energy" → "Adsorption Free Energy" (NOT just "Ni/C")
   - "Temperature 800K" → "800 K"
   - "Methane Flow Rate" → "CH4 Flow Rate" (standardize "Methane" to "CH4" but keep "Flow Rate")

2. **Standardize Chemical Names:** Convert full names to formulas when appropriate
   - "Methane Conversion" → "CH4 Conversion"
   - "Carbon Dioxide Flow" → "CO2 Flow"

3. **Preserve Key Concepts:** Keep words like Conversion, Energy, Rate, Efficiency, Temperature, Pressure, Equation

4. **Minimal Output:** ONLY 3 fields needed
"""
    
    prompt = f"""Role: Expert Chemist specializing in Knowledge Graph normalization.

Task: Generate minimal canonical representation for a scientific entity.

Entity: {entity_id}
Type: {entity_type}
Description: {description[:200] if description else "无"}

{task_instruction}

Return JSON format:
{{
    "canonical_id": "shortest standard ID (e.g., Ni/Al2O3, H2, CH4 Conversion, Adsorption Energy)",
    "name_zh": "Chinese name (e.g., 镍/氧化铝, 氢气, 甲烷转化率, 吸附能)",
    "entity_type": "one of: Catalyst, Support, Condition, Phenomenon, Metric"
}}

Requirements:
- ONLY return JSON, no other text
- For materials: canonical_id should be chemical formula (e.g., H2, Ni/Al2O3)
- For concepts: canonical_id should keep physical meaning (e.g., CH4 Conversion, Adsorption Energy)
- entity_type must be one of the 5 categories only"""

    try:
        response = await openai_complete_if_cache(
            model,
            prompt,
            system_prompt="你是一个专业的化学知识图谱专家，擅长实体标准化和术语归一化。",
            history_messages=[],
            api_key=api_key,
            base_url=api_base,
            temperature=0,
            max_tokens=600,
        )
        
        if not response:
            print(f"  ⚠️  LLM返回为空 ({entity_id})")
            return {}
        
        response_text = response.strip()
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(response_text)
        
        # 极简卡片：只保留3个字段
        canonical_id = result.get("canonical_id", entity_id)
        if not canonical_id:
            canonical_id = entity_id
        
        return {
            "canonical_id": canonical_id,
            "name_zh": result.get("name_zh", ""),
            "entity_type": normalize_entity_type(result.get("entity_type", entity_type))
        }
    
    except json.JSONDecodeError as e:
        print(f"  ⚠️  JSON解析失败 ({entity_id}): {str(e)[:100]}")
        if 'response_text' in locals():
            print(f"     响应内容: {response_text[:200]}")
        return {}
    except Exception as e:
        print(f"  ⚠️  生成卡片失败 ({entity_id}): {type(e).__name__}: {str(e)[:100]}")
        return {}


# ============ 批量生成单个实体的化学物性卡片 ============
async def batch_generate_cards_for_entities(
    entities: List[str],
    graph: nx.Graph,
    llm_config: Dict,
    max_workers: int = 20,  # 增加默认并发数
    batch_size: int = 100,  # 增加批次大小
    timeout: int = 30
) -> Dict[str, Dict]:
    """
    为所有科学实体生成化学物性卡片（即使没有匹配的实体）
    
    返回: {entity_id: chemical_card_data}
    """
    results = {}
    semaphore = asyncio.Semaphore(max_workers)
    
    async def generate_one(entity_id):
        node_data = graph.nodes[entity_id]
        entity_type = node_data.get("entity_type", "unknown")
        description = str(node_data.get("description", ""))
        
        async with semaphore:
            # 添加速率限制：每个请求之间延迟（优化：从200ms降到50ms）
            await asyncio.sleep(0.05)  # 50ms延迟，约20 req/s
            
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    # 添加超时保护
                    card = await asyncio.wait_for(
                        generate_card_for_single_entity(
                            entity_id,
                            entity_type,
                            description,
                            llm_config["api_key"],
                            llm_config["api_base"],
                            llm_config["model"]
                        ),
                        timeout=timeout
                    )
                    return entity_id, card
                except asyncio.TimeoutError:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay * (attempt + 1))
                        continue
                    return entity_id, {}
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
                        return entity_id, {}
                    await asyncio.sleep(retry_delay)
            
            return entity_id, {}
    
    print(f"\n📇 为所有科学实体生成化学物性卡片...")
    print(f"   实体数: {len(entities)}, 并发数: {max_workers}, 批处理大小: {batch_size}, 超时: {timeout}秒")
    print(f"   ⚠️  已添加速率限制（50ms延迟，约20 req/s）和429错误重试机制")
    
    success_count = 0
    error_count = 0
    
    # 分批处理，显示进度
    total_batches = (len(entities) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(entities), batch_size), desc="  生成卡片批次", total=total_batches):
        batch = entities[i:i+batch_size]
        batch_num = i // batch_size + 1
        print(f"  📦 处理批次 {batch_num}/{total_batches} ({len(batch)} 个实体)...")
        
        tasks = [generate_one(entity_id) for entity_id in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        batch_success = 0
        for j, result in enumerate(batch_results):
            entity_id = batch[j]
            if isinstance(result, Exception):
                error_count += 1
                if error_count <= 5:  # 只显示前5个错误
                    print(f"  ⚠️  实体 {entity_id} 处理异常: {str(result)[:100]}")
            else:
                entity_id_result, card = result
                if card and card.get("canonical_id"):  # 只保存成功生成的卡片
                    results[entity_id_result] = card
                    success_count += 1
                    batch_success += 1
                else:
                    error_count += 1
        
        print(f"  ✅ 批次 {batch_num} 完成: {batch_success}/{len(batch)} 个实体成功生成卡片")
    
    if error_count > 0:
        print(f"  ⚠️  总失败数: {error_count}")
    
    return results


# ============ 生成化学物性卡片 ============
def generate_chemical_card(
    entity_id: str,
    entity_type: str,
    description: str,
    chemical_card_data: Dict = None,
    aliases: List[str] = None
) -> Dict:
    """
    生成极简化学物性卡片（只保留3个字段）
    
    返回: {
        "canonical_id": str,  # 唯一标识符（逻辑层用）
        "name_zh": str,       # 中文标签（展示层用）
        "entity_type": str,   # 实体类型（筛选层用）
        "original_names": List[str]  # 所有原始名称（用于追踪）
    }
    """
    if chemical_card_data:
        # 使用LLM生成的极简卡片数据
        canonical_id = chemical_card_data.get("canonical_id", entity_id)
        name_zh = chemical_card_data.get("name_zh", "")
        entity_type_normalized = normalize_entity_type(chemical_card_data.get("entity_type", entity_type))
    else:
        # 使用原始数据
        canonical_id = entity_id
        name_zh = ""
        entity_type_normalized = normalize_entity_type(entity_type)
    
    # 确保canonical_id不为空
    if not canonical_id:
        canonical_id = entity_id
    
    return {
        "canonical_id": canonical_id,
        "name_zh": name_zh,
        "entity_type": entity_type_normalized,
        "original_names": [entity_id]  # 初始只有一个原始名称
    }


# ============ 语义对齐主函数 ============
async def semantic_alignment(
    graph: nx.Graph,
    similarity_threshold: float = 0.95,  # 高相似度直接合并（更保守，确保准确性）
    llm_threshold: float = 0.70,  # LLM判断的相似度下限
    llm_config: Optional[Dict] = None,
    max_workers: int = 20,  # 增加默认并发数
    checkpoint_path: Optional[Path] = None  # 检查点保存路径（可选）
) -> Tuple[nx.Graph, Dict, Dict]:
    """
    执行语义对齐
    
    返回: (对齐后的图, 合并映射, 化学物性卡片字典)
    """
    print(f"\n🔬 开始语义对齐...")
    print(f"   高相似度阈值（直接合并）: {similarity_threshold}")
    print(f"   LLM判断阈值范围: {llm_threshold} - {similarity_threshold}")
    
    # 第一步：Blocking (分块) + 找出候选实体对
    print("\n📊 第一步：Blocking (分块) + 找出候选实体对...")
    entities = list(graph.nodes())
    entity_types = {e: graph.nodes[e].get("entity_type", "unknown") for e in entities}
    
    # ============ Blocking (分块策略) ============
    # 按类型分组，减少不必要的比较
    blocks = defaultdict(list)
    for entity in entities:
        etype = entity_types[entity].lower()
        
        # 归一化类型分组
        if "catalyst" in etype or "metal" in etype or "naturalobject" in etype:
            group = "CAT"
        elif "support" in etype or "artifact" in etype or "material" in etype:
            group = "SUP"
        elif "phenom" in etype or "coke" in etype or "process" in etype or "reaction" in etype or "equation" in etype:
            group = "PHE"
        elif "metric" in etype or "measurement" in etype:
            group = "MET"
        elif "condition" in etype or "equipment" in etype:
            group = "CON"
        else:
            group = "OTH"
        
        # 对于大组（CAT, SUP），可以进一步按首字母分块（可选优化）
        # 这里先不分，因为可能量不大
        blocks[group].append(entity)
    
    print(f"  📦 数据分块完成: 共 {len(blocks)} 个桶")
    for group, nodes in blocks.items():
        print(f"      {group}: {len(nodes)} 个实体")
    
    # 高相似度直接合并的候选（使用图结构存储，支持传递性）
    similarity_graph = nx.Graph()  # 相似度图，边表示"可能是同一实体"
    similarity_graph.add_nodes_from(entities)
    
    # LLM判断的候选
    llm_candidate_pairs = []
    
    processed = set()
    
    # 在桶内进行比较（大幅减少比较次数）
    total_comparisons = 0
    for group, block_entities in blocks.items():
        if len(block_entities) < 2:
            continue
        
        # 桶内两两比较
        for i, entity1 in enumerate(block_entities):
        if entity1 in processed:
            continue
        
        entity_type1 = entity_types[entity1]
            desc1 = graph.nodes[entity1].get("description", "")
        
            for entity2 in block_entities[i+1:]:
            if entity2 in processed:
                continue
            
            entity_type2 = entity_types[entity2]
                desc2 = graph.nodes[entity2].get("description", "")
                
                total_comparisons += 1
                
                # 🔥 0. 化学硬约束检查 (免费且高效，在源头拦截错误合并)
                # 这是 "Chemical-Constraint Entity Alignment (CC-EA)" 算法的核心
                if should_not_merge_chemically(entity1, entity2, desc1, desc2):
                    # print(f"🚫 化学规则拦截: {entity1} vs {entity2}")  # 调试时可打开
                    continue  # 直接跳过，不计算相似度，不问 LLM
                
                # 1. 计算相似度
            similarity = calculate_similarity(entity1, entity2)
            
                # 2. 高相似度：直接合并（在图中加边）
                # 建议使用更保守的阈值（0.95）以确保准确性
            if similarity >= similarity_threshold:
                    similarity_graph.add_edge(entity1, entity2, similarity=similarity, method="auto")
                # 3. LLM判断范围
            elif similarity >= llm_threshold:
                llm_candidate_pairs.append((entity1, entity2, entity_type1, entity_type2, similarity))
    
    print(f"  ✅ 总比较次数: {total_comparisons} (Blocking 优化后)")
    print(f"  ✅ 高相似度边数: {similarity_graph.number_of_edges()}")
    print(f"  ✅ LLM判断候选对: {len(llm_candidate_pairs)}")
    
    # 第二步：使用LLM判断候选对
    llm_results = {}
    chemical_cards = {}  # {entity_id: chemical_card}
    
    if llm_candidate_pairs and llm_config:
        llm_results = await batch_check_entities_with_llm(
            llm_candidate_pairs,
            graph,
            llm_config,
            max_workers=max_workers
        )
        
        # 处理LLM结果，生成化学物性卡片，并在相似度图中加边
        for (entity1, entity2), (is_same, reason, chemical_card_data) in llm_results.items():
            if is_same:
                # 再次化学验证（双重保险）
                desc1 = graph.nodes[entity1].get("description", "")
                desc2 = graph.nodes[entity2].get("description", "")
                if should_not_merge_chemically(entity1, entity2, desc1, desc2):
                    print(f"  ⚠️  LLM判断为同一实体，但化学规则禁止合并: {entity1} vs {entity2}")
                    continue
                
                # 在相似度图中加边（支持传递性）
                similarity_graph.add_edge(entity1, entity2, similarity=0.0, method="llm", card=chemical_card_data)
                
                # 生成化学物性卡片（临时存储，后续会在连通分量中选择最佳代表）
                node1 = graph.nodes[entity1]
                node2 = graph.nodes[entity2]
                
                # 选择代表实体
                representative = select_representative_entity([entity1, entity2], graph)
                merged_entity = entity2 if representative == entity1 else entity1
                
                # 生成极简卡片
                rep_node = graph.nodes[representative]
                card = generate_chemical_card(
                    representative,
                    rep_node.get("entity_type", "unknown"),
                    rep_node.get("description", ""),
                    chemical_card_data,
                    aliases=[entity1, entity2]
                )
                
                # 安全检查：确保卡片有效
                if card and "canonical_id" in card:
                    # 更新原始名称列表
                    card["original_names"] = [entity1, entity2]
                    
                    # 临时存储卡片（后续会在连通分量中选择最佳代表）
                    chemical_cards[representative] = card
                    chemical_cards[merged_entity] = card  # 两个实体共享同一卡片
    
    # 第三步：Graph Clustering (连通分量合并) - 自动处理传递性
    print("\n🔗 第三步：Graph Clustering (连通分量合并)...")
    
    # 使用连通分量自动合并（解决传递性问题：A=B, B=C -> A=C）
    components = list(nx.connected_components(similarity_graph))
    
    # 过滤掉单节点组件（没有合并的）
    merge_components = [comp for comp in components if len(comp) > 1]
    
    print(f"  ✅ 连通分量数: {len(components)}")
    print(f"  ✅ 需要合并的组件: {len(merge_components)}")
    
    merge_map = {}  # {被合并实体: 代表实体}
    merge_groups = defaultdict(list)  # {代表实体: [被合并实体列表]}
    all_merge_records = []
    
    # 处理每个连通分量
    for comp in tqdm(merge_components, desc="  处理连通分量"):
        comp = list(comp)
        
        # 在连通分量里找一个最好的名字作为代表 (canonical_id)
        # 优先找有 LLM 卡片的，其次找最短的
        best_node = None
        best_card = None
        
        # 遍历边寻找 LLM 生成的卡片
        subg = similarity_graph.subgraph(comp)
        for u, v, d in subg.edges(data=True):
            card = d.get("card")
            if card and card.get("canonical_id"):
                best_card = card
                # 优先使用卡片中的 canonical_id 作为代表节点
                canonical_id = card.get("canonical_id")
                if canonical_id in comp:
                    best_node = canonical_id
                else:
                    # 如果 canonical_id 不在组件中，选择 u 或 v
                    best_node = u if u in comp else v
                break
        
        # 如果没有找到卡片，选择最佳代表节点
        if not best_node:
            # 优先选择有卡片的节点
            candidates_with_card = [n for n in comp if n in chemical_cards]
            if candidates_with_card:
                best_node = min(candidates_with_card, key=len)
            else:
                best_node = min(comp, key=len)
        
        # 如果找到了卡片，更新卡片信息
        if best_card:
            chemical_cards[best_node] = best_card
        
        # 记录合并映射
        for node in comp:
            if node != best_node:
                merge_map[node] = best_node
                merge_groups[best_node].append(node)
        
        # 记录合并记录
        all_merge_records.append({
            "type": "graph_clustering",
            "representative": best_node,
            "merged": [n for n in comp if n != best_node],
            "component_size": len(comp),
            "reason": f"连通分量合并 (传递性: A=B, B=C -> A=C)"
        })
    
    print(f"  ✅ 合并组数: {len(merge_groups)}")
    print(f"  ✅ 被合并实体数: {len(merge_map)}")
    
    # 第四步：为所有剩余的科学实体生成卡片（即使没有匹配的）
    print("\n📇 第四步：为所有科学实体生成化学物性卡片...")
    # 找出所有还没有卡片的实体（包括合并后的代表实体和单独实体）
    entities_without_cards = []
    for e in entities:
        if e not in chemical_cards and e not in merge_map:  # 不是被合并的实体，且还没有卡片
            entities_without_cards.append(e)
    
    # 还要包括合并后的代表实体（如果它们还没有卡片）
    for rep in merge_groups.keys():
        if rep not in chemical_cards:
            entities_without_cards.append(rep)
    
    if entities_without_cards and llm_config:
        print(f"  📝 需要为 {len(entities_without_cards)} 个实体生成卡片...")
        # 使用原始并发数（已优化延迟和重试机制）
        single_entity_cards = await batch_generate_cards_for_entities(
            entities_without_cards,
            graph,
            llm_config,
            max_workers=max_workers,  # 使用原始并发数（默认20）
            batch_size=100,  # 增加批次大小
            timeout=30
        )
        
        # 合并到chemical_cards
        for entity_id, card_data in single_entity_cards.items():
            # 安全检查：确保card_data有效
            if not card_data or not isinstance(card_data, dict) or "canonical_id" not in card_data:
                continue  # 跳过无效的卡片数据
            
            node_data = graph.nodes[entity_id]
            card = generate_chemical_card(
                entity_id,
                node_data.get("entity_type", "unknown"),
                node_data.get("description", ""),
                card_data,
                aliases=[entity_id]
            )
            # 再次检查生成的卡片是否有效
            if card and "canonical_id" in card:
                chemical_cards[entity_id] = card
        
        print(f"  ✅ 为 {len(chemical_cards)} 个实体生成了有效卡片（原始生成: {len(single_entity_cards)}）")
    elif not llm_config:
        print("  ⚠️  未配置LLM，跳过卡片生成")
    elif not entities_without_cards:
        print("  ℹ️  所有实体已有卡片，无需生成")
    
    # 第五步：执行合并
    print("\n🔗 第五步：执行实体合并...")
    aligned_graph = graph.copy()
    
    # 先为所有节点应用卡片（包括没有合并的）
    for node_id in tqdm(aligned_graph.nodes(), desc="  应用卡片"):
        node_data = aligned_graph.nodes[node_id]
        
        if node_id in chemical_cards:
            card = chemical_cards[node_id]
            # 极简卡片：只保留3个字段
            # 安全检查：确保card有canonical_id字段
            if card and isinstance(card, dict) and "canonical_id" in card:
                node_data["canonical_id"] = card["canonical_id"]
                if card.get("name_zh"):
                    node_data["name_zh"] = card["name_zh"]
                node_data["entity_type"] = card.get("entity_type", normalize_entity_type(node_data.get("entity_type", "Metric")))
                if "original_names" in card:
                    node_data["original_names"] = json.dumps(card["original_names"], ensure_ascii=False)
                node_data["has_chemical_card"] = "true"
            else:
                # 卡片格式不正确，使用原始数据
                node_data["canonical_id"] = node_id
                node_data["entity_type"] = normalize_entity_type(node_data.get("entity_type", "Metric"))
                node_data["has_chemical_card"] = "false"
        else:
            # 没有卡片，使用原始数据
            node_data["canonical_id"] = node_id
            node_data["entity_type"] = normalize_entity_type(node_data.get("entity_type", "Metric"))
            node_data["has_chemical_card"] = "false"
    
    # 合并节点属性
    for representative, merged_list in tqdm(merge_groups.items(), desc="  合并节点"):
        rep_node = aligned_graph.nodes[representative]
        
        # 合并描述和其他属性
        for merged_entity in merged_list:
            merged_node = aligned_graph.nodes[merged_entity]
            
            # 合并描述
            rep_desc = str(rep_node.get("description", ""))
            merged_desc = str(merged_node.get("description", ""))
            if merged_desc and merged_desc not in rep_desc:
                rep_node["description"] = f"{rep_desc}<SEP>{merged_desc}" if rep_desc else merged_desc
            
            # 更新原始名称列表
            if "original_names" in rep_node:
                try:
                    orig_names = json.loads(rep_node["original_names"])
                except:
                    orig_names = [representative]
            else:
                orig_names = [representative]
            
            if merged_entity not in orig_names:
                orig_names.append(merged_entity)
            rep_node["original_names"] = json.dumps(orig_names, ensure_ascii=False)
    
    # 重定向边
    edges_to_add = []
    edges_to_remove = []
    
    for u, v, data in tqdm(aligned_graph.edges(data=True), desc="  重定向边"):
        new_u = merge_map.get(u, u)
        new_v = merge_map.get(v, v)
        
        if new_u != u or new_v != v:
            edges_to_remove.append((u, v))
            
            # 检查新边是否已存在
            if aligned_graph.has_edge(new_u, new_v):
                # 合并边属性
                existing_edge = aligned_graph[new_u][new_v]
                existing_weight = existing_edge.get("weight", 0.0)
                new_weight = data.get("weight", 0.0)
                existing_edge["weight"] = float(existing_weight) + float(new_weight)
            else:
                # 创建新边
                edges_to_add.append((new_u, new_v, data))
    
    # 执行边操作
    for u, v in edges_to_remove:
        aligned_graph.remove_edge(u, v)
    
    for u, v, data in edges_to_add:
        aligned_graph.add_edge(u, v, **data)
    
    # 删除被合并的节点
    nodes_to_remove = set(merge_map.keys())
    aligned_graph.remove_nodes_from(nodes_to_remove)
    
    # 第六步：物理合并 - 使用canonical_id重命名节点（关键修复！）
    print("\n🔄 第六步：物理合并节点（使用canonical_id重命名）...")
    
    # 构建重命名映射：node_id -> canonical_id（只有当canonical_id有效且不同时才重命名）
    rename_map = {}
    canonical_id_to_nodes = defaultdict(list)  # 用于检测冲突
    
    for node_id in aligned_graph.nodes():
        node_data = aligned_graph.nodes[node_id]
        canonical_id = node_data.get("canonical_id", "")
        
        # 只有当canonical_id存在、有效、且与node_id不同时才考虑重命名
        if canonical_id and canonical_id != node_id and canonical_id.strip():
            canonical_id_to_nodes[canonical_id].append(node_id)
    
    # 处理重命名：对于每个canonical_id，选择代表节点，其他节点映射到它
    for canonical_id, node_list in canonical_id_to_nodes.items():
        if len(node_list) == 1:
            # 只有一个节点，直接重命名
            rename_map[node_list[0]] = canonical_id
        else:
            # 多个节点想用同一个canonical_id：选择代表节点，其他映射到它
            # 选择度最高的节点作为代表
            representative = max(node_list, key=lambda n: aligned_graph.degree(n))
            for node_id in node_list:
                if node_id != representative:
                    # 将其他节点合并到代表节点
                    rep_node = aligned_graph.nodes[representative]
                    other_node = aligned_graph.nodes[node_id]
                    
                    # 合并属性
                    if "original_names" in other_node:
                        try:
                            other_orig = json.loads(other_node["original_names"])
                        except:
                            other_orig = [node_id]
                    else:
                        other_orig = [node_id]
                    
                    if "original_names" in rep_node:
                        try:
                            rep_orig = json.loads(rep_node["original_names"])
                        except:
                            rep_orig = [representative]
                    else:
                        rep_orig = [representative]
                    
                    # 合并原始名称
                    all_orig = list(set(rep_orig + other_orig))
                    rep_node["original_names"] = json.dumps(all_orig, ensure_ascii=False)
                    
                    # 重定向边
                    edges_to_redirect = []
                    for neighbor in list(aligned_graph.neighbors(node_id)):
                        edge_data = aligned_graph[node_id][neighbor]
                        edges_to_redirect.append((neighbor, edge_data))
                    
                    for neighbor, edge_data in edges_to_redirect:
                        aligned_graph.remove_edge(node_id, neighbor)
                        if not aligned_graph.has_edge(representative, neighbor):
                            aligned_graph.add_edge(representative, neighbor, **edge_data)
                        else:
                            # 合并边权重
                            existing_edge = aligned_graph[representative][neighbor]
                            existing_weight = existing_edge.get("weight", 0.0)
                            new_weight = edge_data.get("weight", 0.0)
                            existing_edge["weight"] = float(existing_weight) + float(new_weight)
                    
                    # 标记删除
                    nodes_to_remove.add(node_id)
            
            # 代表节点重命名为canonical_id
            # 在重命名前，确保 original_names 包含重命名前的节点名称
            if "original_names" in rep_node:
                try:
                    rep_orig = json.loads(rep_node["original_names"])
                except:
                    rep_orig = [representative]
            else:
                rep_orig = [representative]
            
            # 确保重命名前的节点名称也在 original_names 中
            if representative not in rep_orig:
                rep_orig.append(representative)
            rep_node["original_names"] = json.dumps(rep_orig, ensure_ascii=False)
            
            rename_map[representative] = canonical_id
    
    # 删除需要合并的节点
    if nodes_to_remove:
        aligned_graph.remove_nodes_from(nodes_to_remove)
    
    # 执行节点重命名（物理合并）
    if rename_map:
        # 先保存检查点（重命名前的状态）- 防止重命名失败导致前功尽弃
        if checkpoint_path:
            print(f"  💾 保存检查点（重命名前）: {checkpoint_path}")
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            nx.write_graphml(aligned_graph, checkpoint_path)
            print(f"  ✅ 检查点已保存（包含 {len(aligned_graph.nodes)} 个节点，{len(aligned_graph.edges)} 条边）")
        
        print(f"  📝 准备重命名 {len(rename_map)} 个节点...")
        
        # 执行节点重命名前，确保所有被重命名的节点的 original_names 包含重命名前的名称
        for old_name, new_name in rename_map.items():
            if old_name in aligned_graph.nodes:
                node_data = aligned_graph.nodes[old_name]
                if "original_names" in node_data:
                    try:
                        orig_names = json.loads(node_data["original_names"])
                    except:
                        orig_names = [old_name]
                else:
                    orig_names = [old_name]
                
                # 确保重命名前的名称在列表中
                if old_name not in orig_names:
                    orig_names.append(old_name)
                node_data["original_names"] = json.dumps(orig_names, ensure_ascii=False)
        
        # 检查是否有冲突：新名称是否已经存在于图中（且不是自己）
        conflicts = []
        for old_name, new_name in rename_map.items():
            if new_name in aligned_graph.nodes and new_name != old_name:
                conflicts.append((old_name, new_name))
        
        # 如果有冲突，使用分阶段重命名（避免循环依赖）
        if conflicts:
            print(f"  ⚠️  检测到 {len(conflicts)} 个重命名冲突，使用分阶段重命名...")
            # 分阶段重命名：先重命名到临时名称，再重命名到最终名称
            temp_rename_map = {}
            final_rename_map = {}
            temp_counter = 0
            
            for old_name, new_name in rename_map.items():
                if new_name in aligned_graph.nodes and new_name != old_name:
                    # 需要临时名称（避免冲突）
                    temp_name = f"__TEMP_RENAME_{temp_counter}__"
                    temp_counter += 1
                    temp_rename_map[old_name] = temp_name
                    final_rename_map[temp_name] = new_name
            else:
                    # 可以直接重命名
                    final_rename_map[old_name] = new_name
            
            # 第一阶段：重命名到临时名称（使用 copy=True 避免原地修改问题）
            if temp_rename_map:
                aligned_graph = nx.relabel_nodes(aligned_graph, temp_rename_map, copy=True)
            
            # 第二阶段：重命名到最终名称
            aligned_graph = nx.relabel_nodes(aligned_graph, final_rename_map, copy=True)
        else:
            # 没有冲突，直接重命名（使用 copy=True 更安全，避免循环依赖）
            aligned_graph = nx.relabel_nodes(aligned_graph, rename_map, copy=True)
        
        print(f"  ✅ 成功重命名 {len(rename_map)} 个节点")
    
    print(f"  ✅ 合并完成:")
    print(f"      原始节点数: {len(graph.nodes)}")
    print(f"      对齐后节点数: {len(aligned_graph.nodes)}")
    print(f"      合并节点数: {len(merge_map)}")
    print(f"      物理重命名节点数: {len(rename_map)}")
    print(f"      原始边数: {len(graph.edges)}")
    print(f"      对齐后边数: {len(aligned_graph.edges)}")
    
    # 统计化学物性卡片
    cards_count = sum(1 for n in aligned_graph.nodes() if aligned_graph.nodes[n].get("has_chemical_card") == "true")
    print(f"      化学物性卡片数: {cards_count}")
    
    return aligned_graph, merge_map, chemical_cards


# ============ 保存结果 ============
def save_aligned_graph(graph: nx.Graph, output_path: Path) -> None:
    """保存对齐后的图谱"""
    print(f"\n💾 保存对齐后的图谱: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, output_path)
    print("✅ 保存完成")


def save_chemical_cards(chemical_cards: Dict, output_path: Path) -> None:
    """保存化学物性卡片"""
    print(f"\n💾 保存化学物性卡片: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chemical_cards, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 保存了 {len(chemical_cards)} 个化学物性卡片")


# ============ 主函数 ============
def main():
    parser = argparse.ArgumentParser(
        description="语义对齐 - 化学实体统一对齐",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认阈值
  python semantic_alignment.py

  # 自定义阈值
  python semantic_alignment.py --similarity-threshold 0.85 --llm-threshold 0.70

  # 跳过对齐，只保留科学实体（当LLM不可用或余额不足时）
  python semantic_alignment.py --skip-alignment

  # 指定输入输出文件
  python semantic_alignment.py --input rag_storage/graph.graphml --output rag_storage/graph_aligned.graphml
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        default="data/sample_graphml/sample.graphml",
        help="输入GraphML文件",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出GraphML文件（对齐后的图谱，默认与输入同目录）",
    )
    parser.add_argument(
        "--cards-output",
        type=str,
        default=None,
        help="化学物性卡片JSON文件（默认与输入同目录）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="LLM配置文件路径（默认: console_kg/config.yaml）",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.95,  # 更保守的阈值，确保准确性
        help="高相似度阈值（直接合并，默认0.95）",
    )
    parser.add_argument(
        "--llm-threshold",
        type=float,
        default=0.70,
        help="LLM判断的相似度下限（默认0.70）",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=20,
        help="最大并发数（默认20，建议10-30）",
    )
    parser.add_argument(
        "--skip-alignment",
        action="store_true",
        help="跳过语义对齐，只保留科学实体（当LLM不可用或余额不足时使用）",
    )
    
    args = parser.parse_args()
    
    if not LLM_AVAILABLE:
        print("⚠️  警告: LLM功能不可用")
        if not args.skip_alignment:
            print("   将只进行高相似度合并（如需跳过对齐，使用 --skip-alignment）")
    
    input_path = Path(args.input)
    
    # 如果未指定输出路径，使用输入文件同目录
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}_semantic_aligned.graphml"
    
    if args.cards_output:
        cards_output_path = Path(args.cards_output)
    else:
        cards_output_path = input_path.parent / "chemical_cards.json"
    
    config_path = Path(args.config)
    
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        return
    
    print("=" * 80)
    print("语义对齐 - 化学实体统一对齐")
    print("=" * 80)
    print()
    print("目标：")
    print("  - 无论原文是 H2 还是 Hydrogen，都指向同一个 Unique ID")
    print("  - 消除文本噪音，确保每个节点代表唯一的化学实体")
    print("  - 生成标准化的化学物性卡片")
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
            print("   将只进行高相似度合并")
    print()
    
    # 加载图谱
    print(f"📖 加载图谱: {input_path}")
    original_graph = nx.read_graphml(input_path)
    print(f"✅ 成功加载: {len(original_graph.nodes)} 个节点, {len(original_graph.edges)} 条边")
    print()
    
    # 第一步：过滤科学实体
    scientific_graph = filter_scientific_entities(original_graph)
    print()
    
    # 如果指定跳过对齐，直接保存科学实体图谱
    if args.skip_alignment:
        print("⏭️  跳过语义对齐，直接保存科学实体图谱...")
        
        # 为所有节点添加canonical_id（使用节点ID本身）
        for node_id in scientific_graph.nodes():
            node_data = scientific_graph.nodes[node_id]
            if "canonical_id" not in node_data:
                node_data["canonical_id"] = node_id
            if "has_chemical_card" not in node_data:
                node_data["has_chemical_card"] = "false"
        
        aligned_graph = scientific_graph
        merge_map = {}
        chemical_cards = {}
        
        # 保存结果
        save_aligned_graph(aligned_graph, output_path)
        print("✅ 已保存科学实体图谱（未对齐）")
    else:
        # 执行语义对齐（只处理科学实体）
        async def run_alignment():
            # 设置检查点路径（在输出文件同目录）
            checkpoint_path = output_path.parent / f"{output_path.stem}_checkpoint_before_rename.graphml"
            return await semantic_alignment(
                scientific_graph,
                similarity_threshold=args.similarity_threshold,
                llm_threshold=args.llm_threshold,
                llm_config=llm_config,
                max_workers=args.max_workers,
                checkpoint_path=checkpoint_path
            )
        
        try:
            aligned_graph, merge_map, chemical_cards = asyncio.run(run_alignment())
        except Exception as e:
            error_str = str(e)
            # 如果是API余额不足或其他API错误，提示用户使用--skip-alignment
            if "401" in error_str or "Balance is insufficient" in error_str or "429" in error_str:
                print(f"\n❌ LLM API错误: {error_str[:200]}")
                print("\n💡 建议:")
                print("  使用 --skip-alignment 参数跳过对齐步骤，直接保留科学实体")
                print("  例如: python 01_semantic_alignment.py --skip-alignment")
                return
            else:
                # 其他错误，直接抛出
                raise
        
        # 保存结果
        save_aligned_graph(aligned_graph, output_path)
        if chemical_cards:
            save_chemical_cards(chemical_cards, cards_output_path)
    
    # 打印统计
    print("\n" + "=" * 80)
    print("📊 对齐统计:")
    print("=" * 80)
    print(f"  原始节点数（全部）: {len(original_graph.nodes)}")
    print(f"  科学实体节点数: {len(scientific_graph.nodes)}")
    print(f"  对齐后节点数: {len(aligned_graph.nodes)}")
    print(f"  合并节点数: {len(merge_map)}")
    if len(scientific_graph.nodes) > 0:
        print(f"  消除噪音比例: {len(merge_map) / len(scientific_graph.nodes) * 100:.1f}%")
    print(f"  化学物性卡片数: {len(chemical_cards)}")
    
    # 统计有化学卡片的节点
    cards_count = sum(1 for n in aligned_graph.nodes() if aligned_graph.nodes[n].get("has_chemical_card") == "true")
    print(f"  有化学卡片的节点数: {cards_count}")
    
    print("\n" + "=" * 80)
    print("✅ 语义对齐完成！")
    print("=" * 80)
    print()
    print("💡 结果说明:")
    print(f"  - 输出图谱: {output_path}")
    if args.skip_alignment:
        print("  - 这是过滤后的科学实体图谱（未进行语义对齐）")
        print("  - 每个节点都有 canonical_id（使用节点ID本身）")
    else:
        if chemical_cards:
            print(f"  - 化学物性卡片: {cards_output_path}")
        print("  - 每个节点现在都有 canonical_id（唯一标识符）")
        print("  - 无论原文如何，同一化学实体都指向同一个 canonical_id")
    print()
    print("💡 下一步:")
    if args.skip_alignment:
        print("  1. 检查科学实体图谱")
        print("  2. 后续可以手动对齐或等API恢复后再运行对齐")
    else:
        print("  1. 检查对齐后的图谱")
        if chemical_cards:
            print("  2. 查看化学物性卡片")
        print("  3. 导入Neo4j进行可视化")


if __name__ == "__main__":
    main()

