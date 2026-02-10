#!/usr/bin/env python3
"""
Step 07: 清理最终图谱，删除无用属性

默认操作：
- 删除节点和边上的 truncate 字段（通常为空）。

可选操作：
- --drop-weight: 删除边的 weight 字段（若不需要频次信息）。

用法示例：
    python 07_cleanup_graph.py \
        --input graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml \
        --output graph_chunk_entity_relation_semantic_aligned_fixed_logic_clean.graphml
"""

import argparse
from pathlib import Path
import networkx as nx


def cleanup_graph(G: nx.Graph, drop_weight: bool = False) -> nx.Graph:
    """删除无用属性，返回清理后的图。"""
    # 节点属性清理
    for _, data in G.nodes(data=True):
        data.pop("truncate", None)

    # 边属性清理
    for _, _, data in G.edges(data=True):
        data.pop("truncate", None)
        if drop_weight:
            data.pop("weight", None)

    return G


def main():
    parser = argparse.ArgumentParser(description="清理图谱无用属性")
    parser.add_argument(
        "--input",
        type=str,
        default="graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml",
        help="输入 GraphML 文件（清洗后的图谱）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="graph_chunk_entity_relation_semantic_aligned_fixed_logic_clean.graphml",
        help="输出 GraphML 文件（清理后的图谱）",
    )
    parser.add_argument(
        "--drop-weight",
        action="store_true",
        help="同时删除边的 weight 字段（若不需要频次信息）",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"❌ 输入文件不存在: {input_path}")
        return

    print(f"📥 读取图谱: {input_path}")
    G = nx.read_graphml(input_path)
    print(f"✅ 加载成功，节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}")

    G = cleanup_graph(G, drop_weight=args.drop_weight)

    nx.write_graphml(G, output_path)
    print(f"💾 已保存清理后的图谱: {output_path}")
    print("🎉 完成")


if __name__ == "__main__":
    main()

