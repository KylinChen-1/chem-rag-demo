#!/usr/bin/env python3
"""
跨文档知识挖掘脚本 - 发现跨文档的隐性知识路径

功能：
1. 从清洗后的图谱中挖掘跨文档的逻辑路径
2. 识别"逻辑反转"（INHIBITS -> PROMOTES）等高价值发现
3. 生成专家级 insight 报告

使用示例：
    python 06_cross_document_mining.py --input graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml
    python 06_cross_document_mining.py --input graph.graphml --output insights.csv
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict
import networkx as nx
import pandas as pd


# 桥梁黑名单（避免数学方程等超级节点产生海量垃圾路径）
BLACKLIST = {
    "Mathematical Equation",
    "Equation",
    "Figure",
    "Table",
    "Section",
    "Study",
    "Result",
    "Metadata",
    "Reference",
    "Method",
    "Analysis",
    "Data",
    "Dry Reforming Of Methane",
    "DRM Reaction",
    "Methane",
    "CH4",
    "CO2",
    "Catalyst",
}

# 逻辑关系类型（只关注强逻辑关系）
STRONG_LOGIC_TYPES = {"PROMOTES", "INHIBITS", "TRIGGERS"}


def extract_doc_id(file_path: str) -> str:
    """从 file_path 中提取文档ID（如 0003）"""
    if not file_path:
        return "Unknown"
    match = re.search(r'(\d{4})', file_path)
    if match:
        return match.group(1)
    return "Unknown"


def infer_path_insight(logic_in: str, logic_out: str):
    """
    针对 A --(logic_in)--> bridge --(logic_out)--> C 进行高阶逻辑推理
    返回 (Insight_Type, polarity)
    polarity: +1 表示整体正向，-1 表示整体负向，0 表示中性/未知
    """
    # 连环促进：正正得正
    if logic_in == "PROMOTES" and logic_out == "PROMOTES":
        return "Cumulative Promotion", 1

    # 诱发性促进：TRIGGERS -> PROMOTES
    if logic_in == "TRIGGERS" and logic_out == "PROMOTES":
        return "Triggered Promotion", 1

    # 间接抑制：正负得负
    if logic_in == "PROMOTES" and logic_out == "INHIBITS":
        return "Indirect Inhibition", -1

    # 保护机制（负负得正）：抑制了抑制因素
    if logic_in == "INHIBITS" and logic_out == "INHIBITS":
        return "Protective Mechanism", 1

    # 被抑制的增益：负正得负
    if logic_in == "INHIBITS" and logic_out == "PROMOTES":
        return "Suppressed Benefit", -1

    return "Chain Reaction", 0


def mine_cross_document_paths(
    graph: nx.DiGraph,
    min_bridge_degree: int = 2,
    require_strong_logic: bool = True
) -> List[Dict]:
    """
    挖掘跨文档的逻辑路径
    
    参数:
        graph: 清洗后的有向图（包含逻辑关系）
        min_bridge_degree: 桥梁节点的最小度数（入度+出度）
        require_strong_logic: 是否只保留强逻辑关系（PROMOTES/INHIBITS/TRIGGERS）
    
    返回: 跨文档路径列表
    """
    print("\n🔍 开始跨文档知识挖掘...")
    print(f"   图谱规模: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    print(f"   最小桥梁度数: {min_bridge_degree}")
    print(f"   只保留强逻辑关系: {require_strong_logic}")
    
    cross_doc_paths = []
    bridge_stats = defaultdict(int)
    
    # 预先准备黑名单（大小写不敏感）
    blacklist_lower = {b.lower() for b in BLACKLIST}

    # 遍历所有节点作为"桥梁"
    for bridge in graph.nodes():
        # 黑名单过滤：节点名直接命中或包含黑名单关键词则跳过
        bname = str(bridge)
        bname_lower = bname.lower()
        if bname_lower in blacklist_lower:
            continue
        if any(b.lower() in bname_lower for b in blacklist_lower):
            continue

        in_edges = list(graph.in_edges(bridge, data=True))
        out_edges = list(graph.out_edges(bridge, data=True))
        
        # 必须是真正的桥梁（有进有出）
        if len(in_edges) < 1 or len(out_edges) < 1:
            continue
        
        # 检查桥梁度数
        bridge_degree = len(in_edges) + len(out_edges)
        if bridge_degree < min_bridge_degree:
            continue
        
        bridge_stats[bridge] = bridge_degree
        
        # 获取桥梁节点的文档信息
        bridge_data = graph.nodes[bridge]
        bridge_doc = extract_doc_id(bridge_data.get("file_path", ""))
        
        # 遍历所有入边和出边，寻找跨文档路径
        for u, _, d_in in in_edges:
            for _, v, d_out in out_edges:
                # 跳过自环
                if u == v:
                    continue
                
                # 提取文档ID
                doc_in = extract_doc_id(d_in.get("file_path", ""))
                doc_out = extract_doc_id(d_out.get("file_path", ""))
                
                # 核心过滤：必须来自不同文档
                if doc_in == "Unknown" or doc_out == "Unknown":
                    continue
                
                if doc_in == doc_out:
                    continue  # 同一文档内的路径，跳过
                
                # 获取逻辑关系：优先 logic_type，其次 relation_type，默认 MENTIONS
                logic_in = d_in.get("logic_type") or d_in.get("relation_type", "MENTIONS")
                logic_out = d_out.get("logic_type") or d_out.get("relation_type", "MENTIONS")
                
                # 如果只保留强逻辑关系，检查逻辑类型
                if require_strong_logic:
                    if logic_in not in STRONG_LOGIC_TYPES or logic_out not in STRONG_LOGIC_TYPES:
                        continue
                
                # 跳过 MENTIONS 关系（无明确逻辑）
                if logic_in == "MENTIONS" or logic_out == "MENTIONS":
                    continue
                
                # 获取节点信息
                u_data = graph.nodes[u]
                v_data = graph.nodes[v]

                insight_type, polarity = infer_path_insight(logic_in, logic_out)
                
                # 优先使用原始三元组描述，而不是自动生成的泛泛描述
                # 优先级：original_description > reason > description
                desc_in = d_in.get("original_description") or d_in.get("reason") or d_in.get("description", "")
                desc_out = d_out.get("original_description") or d_out.get("reason") or d_out.get("description", "")
                
                # 用于 Evidence 的简短描述（优先用 reason，因为更简洁）
                reason_in = d_in.get("reason") or d_in.get("original_description") or d_in.get("description", "")
                reason_out = d_out.get("reason") or d_out.get("original_description") or d_out.get("description", "")

                # 构建路径信息
                path_info = {
                    "Start_Node": u,
                    "Start_Node_Type": u_data.get("entity_type", "Unknown"),
                    "Start_Doc": doc_in,
                    "Bridge_Node": bridge,
                    "Bridge_Node_Type": bridge_data.get("entity_type", "Unknown"),
                    "End_Node": v,
                    "End_Node_Type": v_data.get("entity_type", "Unknown"),
                    "End_Doc": doc_out,
                    "Logic_Chain": f"{logic_in} -> {logic_out}",
                    "Logic_In": logic_in,
                    "Logic_Out": logic_out,
                    "Insight_Type": insight_type,
                    "Polarity": "Positive (+)" if polarity > 0 else ("Negative (-)" if polarity < 0 else "Neutral"),
                    "Full_Path": f"{u} --[{logic_in}]--> {bridge} --[{logic_out}]--> {v}",
                    "Evidence": f"[{doc_in}] {reason_in[:200]} || [{doc_out}] {reason_out[:200]}",
                    "Start_Description": desc_in[:200] if desc_in else "",
                    "End_Description": desc_out[:200] if desc_out else "",
                }

                cross_doc_paths.append(path_info)
    
    print(f"\n✅ 挖掘完成！")
    print(f"   找到 {len(cross_doc_paths)} 条跨文档逻辑路径")
    print(f"   涉及 {len(bridge_stats)} 个桥梁节点")
    
    if bridge_stats:
        top_bridges = sorted(bridge_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\n   前5个重要桥梁节点:")
        for bridge, degree in top_bridges:
            print(f"     {bridge}: 度数 {degree}")
    
    return cross_doc_paths


def analyze_logic_reversals(paths: List[Dict]) -> List[Dict]:
    """
    分析逻辑反转（最有价值的发现）
    
    包含：
    - INHIBITS -> PROMOTES（反直觉增益）
    - PROMOTES -> INHIBITS（竞争/副作用）
    - INHIBITS -> INHIBITS（负负得正，保护机制）
    """
    reversals = []
    
    for path in paths:
        logic_in = path.get("Logic_In", "")
        logic_out = path.get("Logic_Out", "")
        
        # 识别逻辑反转
        if logic_in == "INHIBITS" and logic_out == "PROMOTES":
            path["Reversal_Type"] = "INHIBITS -> PROMOTES"
            path["Insight"] = "抑制因素间接促进了目标（反直觉机制）"
            reversals.append(path)
        elif logic_in == "PROMOTES" and logic_out == "INHIBITS":
            path["Reversal_Type"] = "PROMOTES -> INHIBITS"
            path["Insight"] = "促进因素间接抑制了目标（竞争机制）"
            reversals.append(path)
        elif logic_in == "INHIBITS" and logic_out == "INHIBITS":
            path["Reversal_Type"] = "INHIBITS -> INHIBITS"
            path["Insight"] = "负负得正：抑制了抑制因素（保护机制）"
            reversals.append(path)
    
    return reversals


def main():
    parser = argparse.ArgumentParser(
        description="跨文档知识挖掘 - 发现跨文档的隐性知识路径",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本使用
  python 06_cross_document_mining.py --input graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml

  # 指定输出文件
  python 06_cross_document_mining.py --input graph.graphml --output insights.csv

  # 降低桥梁度数要求（发现更多路径）
  python 06_cross_document_mining.py --input graph.graphml --min-bridge-degree 1
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml",
        help="输入 GraphML 文件（清洗后的图谱）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 CSV 文件（默认: {input}_insights.csv）",
    )
    parser.add_argument(
        "--min-bridge-degree",
        type=int,
        default=2,
        help="桥梁节点的最小度数（默认: 2）",
    )
    parser.add_argument(
        "--include-weak-logic",
        action="store_true",
        help="包含弱逻辑关系（CHARACTERIZED_BY等），默认只保留强逻辑关系",
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        return
    
    # 确定输出路径
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}_insights.csv"
    
    print("=" * 80)
    print("跨文档知识挖掘")
    print("=" * 80)
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print("=" * 80)
    
    # 加载图谱
    print(f"\n📖 加载图谱...")
    try:
        graph = nx.read_graphml(input_path)
        # 转换为有向图（如果还不是）
        if not isinstance(graph, nx.DiGraph):
            graph = graph.to_directed()
        print(f"✅ 成功加载: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return
    
    # 挖掘跨文档路径
    paths = mine_cross_document_paths(
        graph,
        min_bridge_degree=args.min_bridge_degree,
        require_strong_logic=not args.include_weak_logic
    )
    
    if not paths:
        print("\n⚠️  没有找到跨文档路径")
        print("   可能原因:")
        print("   1. 图谱中缺少跨文档的边")
        print("   2. 逻辑关系类型不足（尝试使用 --include-weak-logic）")
        print("   3. 桥梁度数要求太高（尝试降低 --min-bridge-degree）")
        return
    
    # 转换为 DataFrame
    df = pd.DataFrame(paths)
    
    # 去重（基于关键字段，避免同义词/重复）
    initial_count = len(df)
    df.drop_duplicates(
        subset=["Start_Node", "Bridge_Node", "End_Node", "Logic_In", "Logic_Out"],
        inplace=True
    )
    if initial_count != len(df):
        print(f"\n📊 去重: {initial_count} -> {len(df)} 条路径")
    
    # 分析逻辑反转
    reversals = analyze_logic_reversals(paths)
    if reversals:
        print(f"\n🎯 发现 {len(reversals)} 条逻辑反转/保护机制路径（高价值发现）")
        reversal_df = pd.DataFrame(reversals)
        reversal_output = output_path.parent / f"{output_path.stem}_reversals.csv"
        reversal_df.to_csv(reversal_output, index=False, encoding='utf-8-sig')
        print(f"   已保存到: {reversal_output}")
    
    # 保存完整结果
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ 结果已保存到: {output_path}")
    
    # 显示统计信息
    print(f"\n📊 统计信息:")
    print(f"   总路径数: {len(df)}")
    print(f"   涉及文档数: {df['Start_Doc'].nunique() + df['End_Doc'].nunique()}")
    print(f"   逻辑链分布:")
    logic_counts = df['Logic_Chain'].value_counts()
    for logic, count in logic_counts.head(10).items():
        print(f"     {logic}: {count}")
    
    # 显示前10条路径
    print(f"\n📋 前10条跨文档路径 (含推理类型):")
    display_cols = [
        'Start_Node',
        'Bridge_Node',
        'End_Node',
        'Logic_Chain',
        'Insight_Type',
        'Polarity',
        'Start_Doc',
        'End_Doc',
    ]
    print(df[display_cols].head(10).to_string(index=False))
    
    print("\n" + "=" * 80)
    print("✅ 挖掘完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()


