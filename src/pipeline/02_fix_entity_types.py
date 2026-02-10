#!/usr/bin/env python3
"""
实体类型修正脚本 - 基于字典的"笨办法" + 约定俗成法

采用催化领域的约定：
- Catalyst: 特指金属活性位点 (Ni, Co, Ni/Al2O3)
- Support: 特指载体 (Al2O3, SiO2)
- Chemical: 特指参与反应的气体/液体分子 (CH4, CO2, H2, CO)
- Condition: 反应条件 (温度、压力、常数)
- Phenomenon: 现象和过程
- Metric: 指标和测量值

直接使用字典映射，不做复杂判断
"""

import argparse
import json
import networkx as nx
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Tuple, List

# ============ 类型修正字典 ============
# 格式: {canonical_id: 正确的类型}

# 1. 反应物和产物 -> Chemical（参与反应的化学物质，区别于催化材料）
REACTANTS_PRODUCTS_TO_CHEMICAL = {
    # 基本化学物质
    "CH4", "H2", "CO2", "CO", "H2O", "O2", "N2", "C", "H", "O", "N",
    # 其他碳氢化合物
    "C2H4", "C2H6", "C3H8", "CH3OH", "C2H5OH",
    # 别名
    "Water",  # H2O的别名
    "Methane",  # CH4的别名
    "Hydrogen",  # H2的别名
    "Carbon Dioxide",  # CO2的别名
    "Carbon Monoxide",  # CO的别名
    # 碳相关
    "Carbon", "Graphite", "Filamentous Carbon", "Coke",
    # 其他气体
    "He", "Helium",
    "UHP He Gas",  # 超纯氦气
}

# 2. 载体和助剂 -> Support
SUPPORTS_DICT = {
    "Al2O3", "γ-Al2O3", "Gamma-Alumina", "Alumina",
    "SiO2", "Silica",
    "TiO2", "Titania",
    "ZrO2", "Zirconia",
    "MgO", "Magnesia",
    "CeO2", "CeO", "Ceria",
    "CNT", "MWCNT", "Carbon Nanotubes",
    "Turbostratic Carbon",
    "Y2O3", "Yttria",
    "CoMgAl2O4",
    "YOx",
}

# 3. 催化剂 -> Catalyst
CATALYSTS_DICT = {
    "Ni", "Nickel", "Ni-based catalysts", "Free State Nickel Catalysts",
    "Ni/Al2O3", "Ni/γ-Al2O3", "Ni/C", "Ni/hcp",
    "Ru", "Ruthenium", "Ru(D)/Ni/Al2O3",
    "Pt", "Platinum",
    "Pd", "Palladium",
    "Co", "Cobalt",
    "Fe", "Iron",
    "Cu", "Copper",
    "Zn", "Zinc",
    "Ni-Ru Catalysts",
    "Ni Catalysts",
    "Nickel-Supported Systems",
}

# 4. 常数和物理量 -> Condition
CONSTANTS_TO_CONDITION = {
    "Avogadro's Number", "Avogadro Number", "NA",
    "R", "Gas Constant", "Universal Gas Constant",
    "e", "Euler's Number",
    "π", "Pi",
    # 物理量（如果被误分类到Metric）
    "Temperature",  # 温度
    "Pressure",  # 压力
    "Total Pressure",  # 总压力
}

# 5. 非科学实体 -> 保持原样（不修改，但可以标记）
NON_SCIENTIFIC_ENTITIES = {
    "Author Information", "References", "Document Organization",
    "Metadata Content Analysis", "Key Resources", "Lead Contact",
    "Level 1 Header", "Stage 1", "Constraints",
    "Metadata",  # 元数据
}

# 6. Metric中混入的杂质 -> 需要修正
# 这些不应该在Metric中
METRIC_IMPURITIES_TO_FIX = {
    # 化学物质（应该改为Catalyst）
    "CH4", "Water", "He", "UHP He Gas",
    # 常数（应该改为Condition）
    "e", "Avogadro's Number", "Universal Gas Constant",
    # 非科学实体（保持原样，但标记）
    "References", "Metadata",
}

# ============ 完整的修正字典 ============
# 直接映射：canonical_id -> 正确的类型
TYPE_CORRECTION_DICT = {}

# 填充字典（按优先级）
# 1. 反应物和产物 -> Chemical（约定俗成：区别于催化材料）
for entity in REACTANTS_PRODUCTS_TO_CHEMICAL:
    TYPE_CORRECTION_DICT[entity] = "Chemical"

# 2. 载体和助剂 -> Support
for entity in SUPPORTS_DICT:
    TYPE_CORRECTION_DICT[entity] = "Support"

# 3. 催化剂 -> Catalyst
for entity in CATALYSTS_DICT:
    TYPE_CORRECTION_DICT[entity] = "Catalyst"

# 4. 常数和物理量 -> Condition
for entity in CONSTANTS_TO_CONDITION:
    TYPE_CORRECTION_DICT[entity] = "Condition"

# 5. Metric中的杂质修正
# 这些实体如果当前是Metric，需要修正
METRIC_IMPURITIES_CORRECTIONS = {
    "CH4": "Chemical",  # 反应物 -> Chemical
    "Water": "Chemical",  # 产物 -> Chemical
    "He": "Chemical",  # 气体 -> Chemical
    "UHP He Gas": "Chemical",  # 气体 -> Chemical
    "e": "Condition",
    "Avogadro's Number": "Condition",
    "Universal Gas Constant": "Condition",
}


# ============ 类型映射规则（基于原始类型）============
# 将原始类型映射到正确的科学实体类型
TYPE_MAPPING_RULES = {
    # naturalobject (自然物质) -> 根据内容判断是 Catalyst, Chemical 或 Reactant
    "naturalobject": {
        "default": "Chemical",  # 默认映射为 Chemical（反应物/产物）
        # 如果包含金属元素，映射为 Catalyst
        "catalyst_keywords": ["Ni", "Co", "Ru", "Pt", "Pd", "Fe", "Cu", "Zn", "Ir", "Rh", "metal", "catalyst"],
        # 如果包含载体材料，映射为 Support
        "support_keywords": ["Al2O3", "SiO2", "TiO2", "ZrO2", "MgO", "CeO2", "support", "carrier"],
    },
    # artifact (人造物) -> 通常是 Support 或 Catalyst
    "artifact": {
        "default": "Support",  # 默认映射为 Support（载体）
        "catalyst_keywords": ["catalyst", "Ni", "Co", "Ru", "Pt", "Pd", "metal"],
    },
    # equation (方程式) -> 保留为 Mechanism 或映射为 Phenomenon
    "equation": {
        "default": "Phenomenon",  # 映射为 Phenomenon（反应过程）
    },
    # equipment (设备) -> 映射为 Condition（反应条件）
    "equipment": {
        "default": "Condition",
    },
    # method (方法) -> 如果是反应方法，映射为 Phenomenon
    "method": {
        "default": "Phenomenon",
        "reaction_keywords": ["reforming", "reaction", "catalysis", "process"],
    },
    # material (材料) -> 根据内容判断
    "material": {
        "default": "Support",
        "catalyst_keywords": ["catalyst", "Ni", "Co", "Ru", "Pt", "Pd", "metal"],
    },
}


def map_entity_types(canonical_id: str, description: str, original_type: str) -> list:
    """
    多标签推断：根据原始类型和内容确定多个标签（并行判断，累加标签）
    
    返回：标签列表，如 ['Chemical', 'Catalyst', 'Support']
    """
    labels = set()
    text_to_check = f"{canonical_id} {description}".lower()
    original_type_lower = original_type.lower()
    
    # 1. 基础标签：只要是物质，先打上 Chemical 标签
    if original_type_lower in ['naturalobject', 'artifact', 'material', 'chemical', 'chemicalelement', 'compound', 'chemicalcompound']:
        labels.add('Chemical')
    
    # 2. 角色标签（并行判断，不要用 elif）
    
    # 判断是否为反应物/小分子（优先判断，避免被误判为其他类型）
    reactant_keywords = ['ch4', 'methane', 'co2', 'carbon dioxide', 'h2', 'hydrogen', 'co', 'carbon monoxide', 
                        'h2o', 'water', 'gas', 'reactant', 'natural gas', 'o2', 'oxygen', 'n2', 'nitrogen']
    if any(k in text_to_check for k in reactant_keywords):
        labels.add('Reactant')
    
    # 判断是否为产物/积碳（优先判断，避免被误判为 Support）
    product_keywords = ['coke', 'carbon', 'graphite', 'filamentous', 'product', 'deposit', 'layer', 'amorphous', 
                       'carbon layer', 'carbon deposit', 'coking', 'deactivation']
    if any(k in text_to_check for k in product_keywords):
        labels.add('Product')
        # 如果是积碳相关，也标记为 Phenomenon（积碳现象）
        if any(k in text_to_check for k in ['coke', 'coking', 'carbon deposit', 'carbon layer', 'deactivation']):
            labels.add('Phenomenon')
    
    # 判断是否为催化剂（包含金属元素或催化剂关键词）
    catalyst_keywords = ['ni', 'co', 'ru', 'pt', 'pd', 'fe', 'cu', 'zn', 'ir', 'rh', 'catalyst', 'metal', 
                        'nickel', 'cobalt', 'ruthenium', 'platinum', 'palladium', 'iridium']
    if any(k in text_to_check for k in catalyst_keywords):
        labels.add('Catalyst')
    
    # 判断是否为载体（包含载体材料关键词）
    support_keywords = ['al2o3', 'alumina', 'mgo', 'magnesia', 'sio2', 'silica', 'tio2', 'titania', 
                       'zro2', 'zirconia', 'ceo2', 'ceria', 'support', 'carrier', 'mordenite', 'zeolite']
    if any(k in text_to_check for k in support_keywords):
        labels.add('Support')
    
    # 判断是否为反应条件
    condition_keywords = ['temperature', 'pressure', 'reactor', 'equipment', 'flow', 'rate', 'condition']
    if original_type_lower == 'equipment' or any(k in text_to_check for k in condition_keywords):
        labels.add('Condition')
    
    # 判断是否为现象/过程
    phenomenon_keywords = ['reaction', 'process', 'reforming', 'catalysis', 'deactivation', 'activation', 'phenomenon']
    if original_type_lower in ['equation', 'method', 'process', 'reaction'] or any(k in text_to_check for k in phenomenon_keywords):
        labels.add('Phenomenon')
    
    # 判断是否为指标/测量值
    metric_keywords = ['conversion', 'selectivity', 'yield', 'efficiency', 'rate', 'metric', 'measurement']
    if original_type_lower == 'metric' or any(k in text_to_check for k in metric_keywords):
        labels.add('Metric')
    
    # 3. 特殊处理：naturalobject 中的反应物（如 Natural Gas, Carbon）
    if original_type_lower == 'naturalobject':
        # 如果包含气体或常见反应物关键词，确保标记为 Reactant
        gas_reactant_keywords = ['gas', 'methane', 'ch4', 'natural gas', 'carbon', 'hydrogen', 'co2', 'h2', 'co']
        if any(k in text_to_check for k in gas_reactant_keywords):
            labels.add('Reactant')
            # 如果只有 Chemical 和 Reactant，不要添加 Support
            if 'Support' in labels and len(labels) == 3:  # Chemical + Reactant + Support
                labels.discard('Support')  # 移除误判的 Support
    
    # 4. 特殊处理：artifact 中的积碳（如 Amorphous Carbon Layers）
    if original_type_lower == 'artifact':
        # 如果包含积碳相关关键词，确保标记为 Product/Phenomenon，而不是 Support
        carbon_deposit_keywords = ['carbon layer', 'carbon deposit', 'amorphous carbon', 'coke', 'coking', 
                                  'deposit', 'layer', 'deactivation']
        if any(k in text_to_check for k in carbon_deposit_keywords):
            labels.add('Product')
            labels.add('Phenomenon')
            # 移除误判的 Support（如果是积碳，不应该只是载体）
            if 'Support' in labels and 'Catalyst' not in labels:
                labels.discard('Support')
    
    # 5. 兜底处理：如果什么都没命中，且是 artifact，默认给 Support
    if len(labels) == 1 and 'Chemical' in labels and original_type_lower == 'artifact':
        # 但如果是积碳相关，不要给 Support
        if not any(k in text_to_check for k in ['carbon', 'coke', 'deposit', 'layer']):
            labels.add('Support')
    
    # 6. 如果还是只有一个 Chemical 标签，且是 naturalobject，检查是否是反应物
    if len(labels) == 1 and 'Chemical' in labels and original_type_lower == 'naturalobject':
        # 检查是否是常见反应物
        common_reactants = ['ch4', 'co2', 'h2', 'co', 'h2o', 'o2', 'n2', 'methane', 'hydrogen', 'carbon', 'gas']
        if any(r in text_to_check for r in common_reactants):
            labels.add('Reactant')
    
    # 7. 如果没有任何标签，保持原始类型（但转换为首字母大写）
    if not labels:
        if original_type:
            # 将原始类型转换为标准格式
            type_mapping = {
                'naturalobject': 'Chemical',
                'artifact': 'Support',
                'equation': 'Phenomenon',
                'equipment': 'Condition',
                'method': 'Phenomenon',
                'material': 'Support',
            }
            mapped = type_mapping.get(original_type_lower, original_type.capitalize())
            labels.add(mapped)
        else:
            labels.add('Unknown')
    
    return sorted(list(labels))  # 返回排序后的标签列表


def fix_entity_types(graph: nx.Graph) -> Tuple[nx.Graph, Dict[str, Dict[str, str]]]:
    """
    修正实体类型（基于字典的直接匹配 + 类型映射规则）
    
    返回：
    - 修正后的图
    - 修正记录：{node_id: {"old_type": ..., "new_type": ..., "reason": ...}}
    """
    corrections = {}
    
    for node_id, node_data in graph.nodes(data=True):
        canonical_id = node_data.get("canonical_id", node_id)
        current_type = node_data.get("entity_type", "")
        description = node_data.get("description", "")
        
        if not current_type:
            continue
        
        # 非科学实体：保持原样
        if canonical_id in NON_SCIENTIFIC_ENTITIES:
            continue
        
        # 策略1: 直接查字典（明确映射）
        if canonical_id in TYPE_CORRECTION_DICT:
            correct_type = TYPE_CORRECTION_DICT[canonical_id]
            
            # 只有当类型不匹配时才修正
            if current_type != correct_type:
                corrections[node_id] = {
                    "canonical_id": canonical_id,
                    "old_type": current_type,
                    "new_type": correct_type,
                    "reason": "字典修正"
                }
                node_data["entity_type"] = correct_type
            continue
        
        # 策略2: 多标签推断（naturalobject, artifact, equation, equipment 等）
        # 使用多标签机制，一个节点可以有多个类型标签
        if current_type.lower() in ['naturalobject', 'artifact', 'equation', 'equipment', 'method', 'material', 
                                     'chemical', 'chemicalelement', 'compound', 'chemicalcompound', 'process', 'reaction']:
            labels = map_entity_types(canonical_id, description, current_type)
            
            # 将标签列表存储为 JSON 字符串（Neo4j 导入时会解析）
            labels_json = json.dumps(labels)
            old_labels = node_data.get("entity_labels", "[]")
            
            if labels_json != old_labels:
                corrections[node_id] = {
                    "canonical_id": canonical_id,
                    "old_type": current_type,
                    "new_type": ", ".join(labels),  # 用于显示
                    "new_labels": labels,  # 实际标签列表
                    "reason": f"多标签映射: {current_type} -> {', '.join(labels)}"
                }
                # 存储标签列表（JSON 格式）
                node_data["entity_labels"] = labels_json
                # 同时保留主类型（用于兼容性，取第一个标签）
                node_data["entity_type"] = labels[0] if labels else current_type
            continue
        
        # 策略3: Metric中的杂质修正（只修正Metric类型的）
        if current_type == "Metric" and canonical_id in METRIC_IMPURITIES_CORRECTIONS:
            correct_type = METRIC_IMPURITIES_CORRECTIONS[canonical_id]
            corrections[node_id] = {
                "canonical_id": canonical_id,
                "old_type": current_type,
                "new_type": correct_type,
                "reason": "Metric杂质修正"
            }
            node_data["entity_type"] = correct_type
            continue
        
        # 策略4: Condition中的化学物质修正
        if current_type == "Condition":
            # CeO2等载体材料
            if canonical_id in SUPPORTS_DICT:
                corrections[node_id] = {
                    "canonical_id": canonical_id,
                    "old_type": current_type,
                    "new_type": "Support",
                    "reason": "Condition中的载体修正"
                }
                node_data["entity_type"] = "Support"
                continue
            # 化学物质
            if canonical_id in REACTANTS_PRODUCTS_TO_CHEMICAL:
                corrections[node_id] = {
                    "canonical_id": canonical_id,
                    "old_type": current_type,
                    "new_type": "Chemical",
                    "reason": "Condition中的化学物质修正"
                }
                node_data["entity_type"] = "Chemical"
                continue
    
    return graph, corrections


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="实体类型修正脚本（基于字典）")
    parser.add_argument(
        "--input",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned.graphml",
        help="输入GraphML文件（默认: 语义对齐后的图谱）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned_fixed.graphml",
        help="输出GraphML文件（默认: 修正后的图谱）",
    )
    
    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    print("=" * 80)
    print("实体类型修正脚本（基于字典）")
    print("=" * 80)
    
    # 读取图谱
    print(f"\n读取图谱: {input_path}")
    graph = nx.read_graphml(input_path)
    print(f"节点数: {len(graph.nodes)}")
    print(f"边数: {len(graph.edges)}")
    
    # 统计修正前的类型分布
    print("\n修正前的类型分布:")
    type_dist_before = Counter(node_data.get("entity_type", "unknown") 
                              for _, node_data in graph.nodes(data=True))
    for etype, count in type_dist_before.most_common():
        print(f"  {etype}: {count}")
    
    # 执行修正
    print("\n执行类型修正...")
    print(f"字典大小: {len(TYPE_CORRECTION_DICT)} 个映射规则")
    graph_fixed, corrections = fix_entity_types(graph)
    
    # 统计修正后的类型分布
    print("\n修正后的类型分布:")
    type_dist_after = Counter(node_data.get("entity_type", "unknown") 
                              for _, node_data in graph_fixed.nodes(data=True))
    for etype, count in type_dist_after.most_common():
        print(f"  {etype}: {count}")
    
    # 打印修正记录
    print(f"\n修正了 {len(corrections)} 个节点的类型:")
    
    # 按类型分组统计
    corrections_by_type = defaultdict(list)
    for node_id, info in corrections.items():
        key = f"{info['old_type']} -> {info['new_type']}"
        corrections_by_type[key].append(info['canonical_id'])
    
    for change, entities in sorted(corrections_by_type.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"\n  {change}: {len(entities)} 个")
        print(f"    示例: {', '.join(entities[:15])}")
        if len(entities) > 15:
            print(f"    ... 还有 {len(entities) - 15} 个")
    
    # 保存修正后的图谱
    print(f"\n保存修正后的图谱: {output_path}")
    nx.write_graphml(graph_fixed, output_path)
    print("✅ 完成！")
    
    # 打印详细修正记录（前30个）
    print("\n详细修正记录（前30个）:")
    for i, (node_id, info) in enumerate(list(corrections.items())[:30], 1):
        print(f"  {i}. {info['canonical_id'][:50]}")
        print(f"     {info['old_type']} -> {info['new_type']}")


if __name__ == "__main__":
    main()
