#!/usr/bin/env python3
"""
更新 Neo4j 中关系的描述字段
使用图谱中的 original_description 或 reason 替换泛泛的描述
"""

import argparse
import yaml
from pathlib import Path
import networkx as nx
from neo4j import GraphDatabase
from tqdm import tqdm


def load_yaml_config(path: Path) -> dict:
    """加载YAML配置文件"""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def update_neo4j_descriptions(graphml_path: Path, config_path: Path, database: str):
    """更新 Neo4j 中所有关系的描述字段"""
    
    # 加载图谱
    print(f"📖 加载 GraphML 文件: {graphml_path}")
    graph = nx.read_graphml(graphml_path)
    print(f"✅ 成功加载: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    
    # 加载配置
    config = load_yaml_config(config_path)
    neo4j_config = config.get("neo4j", {})
    uri = neo4j_config.get("uri", "bolt://localhost:7687")
    user = neo4j_config.get("user", "neo4j")
    password = neo4j_config.get("password", "password")
    
    # 连接 Neo4j
    print(f"\n🔌 连接到 Neo4j: {uri}")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    
    try:
        # 构建边到描述的映射
        print("\n📝 构建描述映射...")
        edge_descriptions = {}
        
        for source, target, edge_data in graph.edges(data=True):
            # 获取源和目标节点的 entity_id
            source_node = graph.nodes.get(source, {})
            target_node = graph.nodes.get(target, {})
            source_entity_id = str(source_node.get("entity_id", source))
            target_entity_id = str(target_node.get("entity_id", target))
            
            # 获取关系类型
            relation_type = edge_data.get("relation_type", "RELATED_TO")
            relation_type = relation_type.upper().replace(" ", "_").replace("-", "_")
            
            # 优先使用 original_description 或 reason
            description = (
                edge_data.get("original_description") or 
                edge_data.get("reason") or 
                edge_data.get("description") or 
                ""
            )
            description = str(description).strip()
            
            if description:
                # 使用 (source_entity_id, target_entity_id, relation_type) 作为键
                key = (source_entity_id, target_entity_id, relation_type)
                edge_descriptions[key] = description
        
        print(f"✅ 找到 {len(edge_descriptions)} 条有描述的关系")
        
        # 更新 Neo4j 中的描述
        print(f"\n🔄 更新 Neo4j 中的描述字段...")
        updated_count = 0
        skipped_count = 0
        
        with driver.session(database=database) as session:
            # 分批更新（使用参数化查询避免单引号问题）
            batch_size = 500
            keys_list = list(edge_descriptions.items())
            
            for i in tqdm(range(0, len(keys_list), batch_size), desc="更新批次"):
                batch = keys_list[i:i+batch_size]
                
                # 使用参数化查询，逐个更新
                for (source_id, target_id, rel_type), desc in batch:
                    try:
                        # 使用参数化查询避免单引号问题
                        query = f"""
                            MATCH (a {{entity_id: $source_id}})-[r:{rel_type}]->(b {{entity_id: $target_id}})
                            SET r.description = $description
                        """
                        session.run(query, {
                            "source_id": source_id,
                            "target_id": target_id,
                            "description": desc
                        })
                        updated_count += 1
                    except Exception as e:
                        # 如果参数化查询失败，尝试转义方式
                        try:
                            desc_escaped = desc.replace("'", "\\'").replace("\\", "\\\\")
                            source_escaped = source_id.replace("'", "\\'").replace("\\", "\\\\")
                            target_escaped = target_id.replace("'", "\\'").replace("\\", "\\\\")
                            query = f"""
                                MATCH (a {{entity_id: '{source_escaped}'}})-[r:{rel_type}]->(b {{entity_id: '{target_escaped}'}})
                                SET r.description = '{desc_escaped}'
                            """
                            session.run(query)
                            updated_count += 1
                        except Exception as e2:
                            skipped_count += 1
                            if skipped_count <= 5:  # 只打印前5个错误
                                print(f"\n⚠️  更新失败: {source_id} -> {target_id} ({rel_type}): {e2}")
        
        print(f"\n✅ 更新完成！")
        print(f"   成功更新: {updated_count} 条关系")
        if skipped_count > 0:
            print(f"   跳过: {skipped_count} 条关系")
        
        # 验证更新结果
        print(f"\n📊 验证更新结果...")
        with driver.session(database=database) as session:
            # 统计有描述的关系数
            result = session.run("""
                MATCH ()-[r]->()
                WHERE r.description IS NOT NULL AND r.description <> ""
                RETURN count(r) as count
            """)
            count_with_desc = result.single()["count"]
            
            # 统计总关系数
            result = session.run("""
                MATCH ()-[r]->()
                RETURN count(r) as total
            """)
            total_rels = result.single()["total"]
            
            print(f"   总关系数: {total_rels}")
            print(f"   有描述的关系数: {count_with_desc}")
            print(f"   描述覆盖率: {count_with_desc/total_rels*100:.1f}%")
    
    finally:
        driver.close()
        print("\n✅ 完成！")


def main():
    parser = argparse.ArgumentParser(
        description="更新 Neo4j 中关系的描述字段",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--graphml",
        type=str,
        default="output/graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml",
        help="GraphML 文件路径",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--database",
        type=str,
        default="chem-graphrag",
        help="Neo4j 数据库名称",
    )
    
    args = parser.parse_args()
    
    graphml_path = Path(args.graphml)
    config_path = Path(args.config)
    
    if not graphml_path.exists():
        print(f"❌ GraphML 文件不存在: {graphml_path}")
        return
    
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        return
    
    update_neo4j_descriptions(graphml_path, config_path, args.database)


if __name__ == "__main__":
    main()

