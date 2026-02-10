
#!/usr/bin/env python3
"""
知识图谱导入到 Neo4j 脚本（支持科学逻辑图谱）

功能：
- 从 GraphML 文件读取知识图谱（支持消歧后版本或科学逻辑图谱）
- 导入到 Neo4j 数据库（包含中文翻译属性）
- 支持多种关系类型（PROMOTES, INHIBITS, TRIGGERS, CHARACTERIZED_BY等）
- 支持清空数据库或追加模式
- 创建索引以提高查询性能

支持两种图谱类型：
1. 消歧后的图谱（graph_chunk_entity_relation_resolved.graphml）
2. 科学逻辑图谱（chemical_logic_graph.graphml）- 默认
"""

import sys
import argparse
import json
import re
from pathlib import Path
from typing import Dict
from collections import defaultdict
import networkx as nx
import yaml
from neo4j import GraphDatabase
from tqdm import tqdm


def load_yaml_config(path: Path) -> dict:
    """加载YAML配置文件"""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_graphml(graphml_path: Path) -> nx.Graph:
    """加载GraphML文件为NetworkX图对象"""
    print(f"📖 加载 GraphML 文件: {graphml_path}")
    graph = nx.read_graphml(graphml_path)
    print(f"✅ 成功加载: {len(graph.nodes)} 个节点, {len(graph.edges)} 条边")
    return graph


def ensure_neo4j_database(uri: str, user: str, password: str, database: str) -> None:
    """确保 Neo4j 数据库存在，如果不存在则创建"""
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        # 使用系统数据库检查数据库是否存在
        with driver.session(database="system") as session:
            result = session.run(
                "SHOW DATABASES WHERE name = $name",
                name=database
            )
            exists = any(record["name"] == database for record in result)
            
            if not exists:
                print(f"📦 创建 Neo4j 数据库: {database}")
                session.run(f"CREATE DATABASE `{database}` IF NOT EXISTS")
                print(f"✅ 数据库 {database} 已创建")
            else:
                print(f"✅ 数据库 {database} 已存在")
        
        driver.close()
    except Exception as e:
        print(f"⚠️  检查/创建数据库时出错: {e}")
        print(f"   如果数据库已存在，可以忽略此错误")


def clean_neo4j_database(driver, database: str) -> None:
    """清空数据库中的所有数据"""
    with driver.session(database=database) as session:
        print("🧹 清空现有数据...")
        result = session.run("MATCH (n) DETACH DELETE n RETURN count(n) as deleted")
        deleted = result.single()["deleted"]
        print(f"✅ 已删除 {deleted} 个节点和所有关系")


def import_nodes(driver, graph: nx.Graph, database: str, resume: bool = False) -> None:
    """将节点从 NetworkX 图导入到 Neo4j（包含中文翻译）
    
    Args:
        driver: Neo4j driver
        graph: NetworkX 图
        database: 数据库名称
        resume: 是否断点续跑（跳过已存在的节点）
    """
        print(f"\n📦 导入 {len(graph.nodes)} 个节点...")
        
        # 批量导入节点（使用 UNWIND 提高性能）
    # 减小批量大小，避免连接超时（从 1000 降到 200）
    batch_size = 200
        nodes_list = []
        
    # 如果启用断点续跑，先查询已存在的节点（使用entity_id而不是id）
    existing_nodes = set()
    if resume:
        try:
            with driver.session(database=database) as session:
                result = session.run("MATCH (n) RETURN n.entity_id as entity_id")
                existing_nodes = {record["entity_id"] for record in result if record["entity_id"]}
            if existing_nodes:
                print(f"  📋 发现 {len(existing_nodes)} 个已存在的节点，将跳过")
        except Exception as e:
            print(f"  ⚠️  无法检查已存在节点: {e}，将重新导入所有节点")
    
        for node_id, node_data in graph.nodes(data=True):
        # 只导入 graphml 中存在的属性，不添加任何新属性
        # 使用 node_id（graphml 节点的 id）作为唯一标识符用于 MERGE 匹配
        props = {}
        
        # 遍历 graphml 中的所有属性，原样导入
        for key, value in node_data.items():
            if value is not None:  # 只导入非空值
                # 保持原始类型，字符串类型转换为字符串
                if isinstance(value, (str, int, float, bool)):
                    props[key] = value
            else:
                    props[key] = str(value)
        
        # 确保有 entity_id（用于 MERGE 匹配和断点续跑）
        # 如果没有 entity_id，使用 node_id 作为后备
        if "entity_id" not in props or not props["entity_id"]:
            props["entity_id"] = str(node_id)
        
        # 使用 node_id 作为 MERGE 的唯一标识符（避免重复创建节点）
        props["_merge_id"] = str(node_id)  # 临时字段，用于 MERGE，不会作为节点属性存储
            
            nodes_list.append(props)
        
    # 如果启用断点续跑，过滤掉已存在的节点（使用entity_id匹配）
    if resume and existing_nodes:
        original_count = len(nodes_list)
        nodes_list = [n for n in nodes_list if n["entity_id"] not in existing_nodes]
        skipped_count = original_count - len(nodes_list)
        if skipped_count > 0:
            print(f"  ⏭️  跳过 {skipped_count} 个已存在的节点")
    
    # 统计节点属性（只统计实际存在的属性）
    if nodes_list:
        sample_props = set(nodes_list[0].keys())
        print(f"   📋 节点属性: {', '.join(sorted([p for p in sample_props if p != '_merge_id']))}")
    
    if not nodes_list:
        print("  ✅ 所有节点已存在，无需导入")
        return
    
    # 分批导入（每个批次使用新的 session，避免连接超时）
        for i in tqdm(range(0, len(nodes_list), batch_size), desc="导入节点"):
            batch = nodes_list[i:i+batch_size]
            
        # 每个批次使用新的 session，避免长时间连接导致超时
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                with driver.session(database=database) as session:
                    # 导入节点属性：原样导入 graphml 中的所有属性
                    # MERGE 用于避免重复创建节点（Neo4j 标准语法）
                    
                    # 收集批次中所有节点的属性键（排除临时字段 _merge_id）
                    all_props = set()
                    for node in batch:
                        all_props.update(k for k in node.keys() if k != "_merge_id")
                    
                    # 动态构建 SET 语句，包含 graphml 中存在的所有属性
                    if all_props:
                        set_clauses = [f"n.{prop} = node.{prop}" for prop in sorted(all_props)]
                        set_clause = ",\n                        ".join(set_clauses)
                        simple_query = f"""
                    UNWIND $batch AS node
                    MERGE (n {{entity_id: node.entity_id}})
                    SET {set_clause}
                    """
                    else:
                        # 如果没有属性（不应该发生），只设置 entity_id
            simple_query = """
            UNWIND $batch AS node
                    MERGE (n {entity_id: node.entity_id})
                    SET n.entity_id = node.entity_id
                    """
            
            session.run(simple_query, batch=batch)
            
                    # 多标签支持：为每个节点添加标签（基于 entity_type）
            for node in batch:
                        entity_type = node.get("entity_type", "Unknown")
                        if entity_type and entity_type.lower() != "unknown":
                            # 清理标签名称（Neo4j 标签要求）
                            label_str = entity_type.replace(" ", "_").replace("-", "_").capitalize()
                    type_query = f"""
                            MATCH (n {{entity_id: $entity_id}})
                            SET n:{label_str}
                    """
                            session.run(type_query, entity_id=node["entity_id"])
                
                # 成功，跳出重试循环
                break
            except Exception as e:
                error_str = str(e)
                if "Connection" in error_str or "ServiceUnavailable" in error_str or "Connection reset" in error_str:
                    if attempt < max_retries - 1:
                        print(f"\n  ⚠️  批次 {i//batch_size + 1} 连接错误，{retry_delay}秒后重试 (尝试 {attempt + 1}/{max_retries})...")
                        import time
                        time.sleep(retry_delay)
                        # 重新验证连接
                        driver.verify_connectivity()
                        continue
                    else:
                        print(f"\n  ❌ 批次 {i//batch_size + 1} 重试 {max_retries} 次后仍失败")
                        raise
                else:
                    # 其他错误直接抛出
                    raise


def import_edges(driver, graph: nx.Graph, database: str, resume: bool = False) -> None:
    """将边从 NetworkX 图导入到 Neo4j（支持多种关系类型）
    
    Args:
        driver: Neo4j driver
        graph: NetworkX 图
        database: 数据库名称
        resume: 是否断点续跑（跳过已存在的关系）
    """
    """将边从 NetworkX 图导入到 Neo4j（支持多种关系类型）"""
        print(f"\n🔗 导入 {len(graph.edges)} 个关系...")
        
        # 统计关系类型
        relation_types = {}
        
        # 按关系类型分组
        edges_by_relation = defaultdict(list)
        
        # 定义有效的逻辑关系类型（只导入这些类型）
        VALID_LOGIC_RELATIONS = {
            "PROMOTES", "INHIBITS", "TRIGGERS", "CHARACTERIZED_BY", 
            "MENTIONS", "RELATED_TO"  # MENTIONS和RELATED_TO也保留，作为兜底
        }
        
        # 允许RELATED_TO作为默认关系类型
        DEFAULT_RELATION_TYPE = "RELATED_TO"
        
        skipped_count = 0
        for source, target, edge_data in graph.edges(data=True):
            # 获取关系类型（科学逻辑图谱有relation_type，其他图谱使用RELATED_TO）
            relation_type = edge_data.get("relation_type", None)
            
            # 如果没有relation_type，使用默认的RELATED_TO（保留所有关系）
            if not relation_type:
                relation_type = "RELATED_TO"
            
            # 标准化关系类型名称（Neo4j要求大写，无空格）
            relation_type = relation_type.upper().replace(" ", "_").replace("-", "_")
            
            # 如果关系类型无效，使用默认类型
            if relation_type == "UNKNOWN" or (relation_type not in VALID_LOGIC_RELATIONS and relation_type != "RELATED_TO"):
                relation_type = DEFAULT_RELATION_TYPE
            
            # 如果标准化后仍为空，跳过
            if not relation_type:
                skipped_count += 1
                continue
            
        # 获取节点的信息（同时用于描述和匹配）
                source_node = graph.nodes.get(source, {})
                target_node = graph.nodes.get(target, {})
        source_entity_id = str(source_node.get("entity_id", source))
        target_entity_id = str(target_node.get("entity_id", target))
        
        # 获取描述：优先使用原始三元组描述，而不是自动生成的泛泛描述
        # 优先级：original_description > reason > description
        description = (
            edge_data.get("original_description") or 
            edge_data.get("reason") or 
            edge_data.get("description") or 
            ""
        )
        description = str(description).strip()
        
        # 如果所有描述字段都为空，才生成一个基于source和target的描述（作为最后的fallback）
        if not description:
            # 使用canonical_id或entity_id生成描述
            source_name = str(source_node.get("canonical_id", source_entity_id))
            target_name = str(target_node.get("canonical_id", target_entity_id))
                source_type = str(source_node.get("entity_type", "entity"))
                target_type = str(target_node.get("entity_type", "entity"))
                
            # 生成唯一的关系描述（仅作为最后的fallback）
                description = f"{source_name} ({source_type}) is related to {target_name} ({target_type})"
            
            props = {
            "source": source_entity_id,  # 使用entity_id而不是node_id
            "target": target_entity_id,  # 使用entity_id而不是node_id
                "relation_type": relation_type,
                "weight": float(edge_data.get("weight", 1.0)),
                "description": description,  # 确保每个关系都有描述
            }
            
            # 可选属性
            if "keywords" in edge_data:
                props["keywords"] = str(edge_data.get("keywords", ""))
            if "source_id" in edge_data:
                props["source_id"] = str(edge_data.get("source_id", ""))
            if "file_path" in edge_data:
                props["file_path"] = str(edge_data.get("file_path", ""))
            if "created_at" in edge_data:
                props["created_at"] = edge_data.get("created_at", 0)
            if "truncate" in edge_data:
                props["truncate"] = str(edge_data.get("truncate", ""))
            if "relation_count" in edge_data:
                props["relation_count"] = edge_data.get("relation_count", 1)
            
            edges_by_relation[relation_type].append(props)
            relation_types[relation_type] = relation_types.get(relation_type, 0) + 1
        
        # 打印关系类型统计
        if skipped_count > 0:
            print(f"\n⚠️  跳过了 {skipped_count} 条没有有效关系类型的边")
        print(f"\n📊 关系类型分布:")
        for rel_type, count in sorted(relation_types.items(), key=lambda x: x[1], reverse=True):
            print(f"  {rel_type}: {count}")
        
    # 如果启用断点续跑，先查询已存在的关系
    existing_edges = set()
    if resume:
        try:
            with driver.session(database=database) as session:
                # 查询所有已存在的关系（source, target, relation_type，使用entity_id）
                result = session.run("""
                    MATCH (a)-[r]->(b)
                    RETURN a.entity_id as source, b.entity_id as target, type(r) as rel_type
                """)
                existing_edges = {
                    (record["source"], record["target"], record["rel_type"])
                    for record in result
                    if record["source"] and record["target"] and record["rel_type"]
                }
            if existing_edges:
                print(f"  📋 发现 {len(existing_edges)} 条已存在的关系，将跳过")
        except Exception as e:
            print(f"  ⚠️  无法检查已存在关系: {e}，将重新导入所有关系")
    
    # 按关系类型分批导入（减小批量大小，避免连接超时）
    batch_size = 200
        total_imported = 0
        
        for relation_type, edges_list in edges_by_relation.items():
        # 如果启用断点续跑，过滤掉已存在的关系
        if resume and existing_edges:
            original_count = len(edges_list)
            edges_list = [
                e for e in edges_list
                if (e["source"], e["target"], relation_type) not in existing_edges
            ]
            skipped_count = original_count - len(edges_list)
            if skipped_count > 0:
                print(f"  ⏭️  {relation_type} 跳过 {skipped_count} 条已存在的关系")
        
        if not edges_list:
            print(f"  ✅ {relation_type} 所有关系已存在，跳过")
            continue
        
            print(f"\n  导入 {relation_type} 关系 ({len(edges_list)} 条)...")
            
            for i in tqdm(range(0, len(edges_list), batch_size), desc=f"    {relation_type}"):
                batch = edges_list[i:i+batch_size]
                
            # 每个批次使用新的 session，避免长时间连接导致超时
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    with driver.session(database=database) as session:
                # 动态构建查询（使用CREATE而不是MERGE，确保每个关系都是唯一的）
                # 即使两个节点之间有相同类型的关系，也会创建多个关系实例，每个都有独立的描述
                # 不使用Entity标签，直接通过id匹配
                        
                        # 构建关系属性字典
                        rel_props = {
                            "weight": "rel.weight",
                            "description": "rel.description"
                        }
                
                # 可选属性
                if any("keywords" in rel for rel in batch):
                            rel_props["keywords"] = "rel.keywords"
                if any("source_id" in rel for rel in batch):
                            rel_props["source_id"] = "rel.source_id"
                if any("file_path" in rel for rel in batch):
                            rel_props["file_path"] = "rel.file_path"
                if any("created_at" in rel for rel in batch):
                            rel_props["created_at"] = "rel.created_at"
                if any("truncate" in rel for rel in batch):
                            rel_props["truncate"] = "rel.truncate"
                if any("relation_count" in rel for rel in batch):
                            rel_props["relation_count"] = "rel.relation_count"
                        
                        # 构建属性字符串
                        props_str = ", ".join([f"{k}: {v}" for k, v in rel_props.items()])
                        
                        query = f"""
                        UNWIND $batch AS rel
                        MATCH (a {{entity_id: rel.source}})
                        MATCH (b {{entity_id: rel.target}})
                        CREATE (a)-[r:{relation_type} {{{props_str}}}]->(b)
                        RETURN count(r) as count
                        """
                
                result = session.run(query, batch=batch)
                        count = result.single()["count"]
                        total_imported += count
                    
                    # 成功，跳出重试循环
                    break
                except Exception as e:
                    error_str = str(e)
                    if "Connection" in error_str or "ServiceUnavailable" in error_str or "Connection reset" in error_str:
                        if attempt < max_retries - 1:
                            print(f"\n  ⚠️  {relation_type} 批次 {i//batch_size + 1} 连接错误，{retry_delay}秒后重试 (尝试 {attempt + 1}/{max_retries})...")
                            import time
                            time.sleep(retry_delay)
                            # 重新验证连接
                            driver.verify_connectivity()
                            continue
                        else:
                            print(f"\n  ❌ {relation_type} 批次 {i//batch_size + 1} 重试 {max_retries} 次后仍失败")
                            raise
                    else:
                        # 其他错误直接抛出
                        raise
        
        print(f"\n✅ 总共导入了 {total_imported} 条关系")


def create_indexes(driver, database: str) -> None:
    """创建索引以提高查询性能"""
    with driver.session(database=database) as session:
        print("\n📇 创建索引...")
        
        # 基础索引（总是创建）
        base_indexes = [
            ("entity_type_index", "n.entity_type"),
            ("entity_id_index", "n.entity_id"),  # 使用entity_id而不是id属性
        ]
        
        # 可选索引（只在实际存在该属性的节点时才创建）
        optional_indexes = [
            ("canonical_id_index", "n.canonical_id"),  # 极简卡片canonical_id索引
            ("file_path_index", "n.file_path"),
            ("chinese_name_index", "n.chinese_name"),  # 中文翻译索引
        ]
        
        # 创建基础索引
        for index_name, property_name in base_indexes:
            try:
                query = f"CREATE INDEX {index_name} IF NOT EXISTS FOR (n) ON ({property_name})"
                session.run(query)
                print(f"  ✅ {index_name}")
            except Exception as e:
                print(f"  ⚠️  {index_name}: {e}")
        
        # 创建可选索引（先检查属性是否存在）
        for index_name, property_name in optional_indexes:
            try:
                # 检查是否有节点包含该属性
                check_result = session.run(f"""
                    MATCH (n)
                    WHERE {property_name} IS NOT NULL
                    RETURN count(n) as count
                    LIMIT 1
                """).single()
                
                if check_result and check_result["count"] > 0:
                    query = f"CREATE INDEX {index_name} IF NOT EXISTS FOR (n) ON ({property_name})"
                    session.run(query)
                    print(f"  ✅ {index_name}")
                else:
                    print(f"  ⏭️  {index_name}: 跳过（没有节点包含该属性）")
            except Exception as e:
                print(f"  ⚠️  {index_name}: {e}")


def get_statistics(driver, database: str) -> tuple:
    """获取数据库统计信息"""
    with driver.session(database=database) as session:
        node_count = session.run("MATCH (n) RETURN count(n) as count").single()["count"]
        rel_count = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()["count"]
        
        # 按类型统计节点（不使用Entity标签）
        type_stats = session.run("""
            MATCH (n)
            WHERE n.entity_type IS NOT NULL
            RETURN n.entity_type as type, count(n) as count
            ORDER BY count DESC
            LIMIT 10
        """).data()
        
        # 统计有中文翻译的节点数
        chinese_count = session.run("""
            MATCH (n)
            WHERE n.chinese_name IS NOT NULL AND n.chinese_name <> ""
            RETURN count(n) as count
        """).single()["count"]
        
        # 统计关系类型
        rel_type_stats = session.run("""
            MATCH ()-[r]->()
            RETURN type(r) as rel_type, count(r) as count
            ORDER BY count DESC
        """).data()
        
        return node_count, rel_count, type_stats, chinese_count, rel_type_stats


def main():
    parser = argparse.ArgumentParser(
        description="将消歧后的知识图谱导入到 Neo4j（包含中文翻译）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 导入消歧后的图谱（追加模式）
  python import_resolved_kg_to_neo4j.py

  # 导入前清空数据库
  python import_resolved_kg_to_neo4j.py --clean

  # 指定 GraphML 文件
  python import_resolved_kg_to_neo4j.py --graphml path/to/resolved.graphml

  # 指定配置文件
  python import_resolved_kg_to_neo4j.py --config path/to/config.yaml
        """
    )
    
    parser.add_argument("--graphml", type=str, 
                       default="output/graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml",
                       help="GraphML 文件路径（清洗后的图谱）")
    parser.add_argument("--config", type=str, 
                       default="config/config.yaml",
                       help="配置文件路径（包含 Neo4j 等配置）")
    parser.add_argument("--database", type=str,
                       default="chem-graphrag",
                       help="Neo4j 数据库名称")
    parser.add_argument("--append", action="store_true",
                       help="追加模式：不清空数据库（默认: 清空数据库）")
    parser.add_argument("--resume", action="store_true",
                       help="断点续跑：跳过已存在的节点和关系（用于失败后继续导入）")
    
    args = parser.parse_args()
    
    # 默认清空数据库，除非指定了--append
    args.clean = not args.append
    
    # 使用绝对路径
    config_path = Path(args.config)
    graphml_path = Path(args.graphml)
    
    print(f"\n📁 使用路径:")
    print(f"  配置文件: {config_path}")
    print(f"  GraphML文件: {graphml_path}")
    
    print("=" * 60)
    print("知识图谱导入到 Neo4j（支持科学逻辑图谱）")
    print("=" * 60)
    
    # 加载配置
    if not config_path.exists():
        print(f"❌ 错误: 找不到配置文件: {config_path}")
        sys.exit(1)
    
    config = load_yaml_config(config_path)
    
    # 检查 Neo4j 配置
    neo4j_config = None
    if "neo4j" in config:
        neo4j_config = config["neo4j"]
        uri = neo4j_config.get("uri", "")
        user = neo4j_config.get("user", "")
        password = neo4j_config.get("password", "")
        # 优先使用命令行参数指定的数据库名，否则使用配置文件中的
        database = args.database if args.database else neo4j_config.get("database", "")
        
        # 规范化数据库名：将空格替换为下划线，移除其他非法字符
        original_database = database
        database = database.replace(" ", "_").replace("\t", "_")
        # 移除其他非法字符（只保留字母、数字、点、下划线、横线）
        database = re.sub(r'[^a-zA-Z0-9._-]', '_', database)
        
        if original_database != database:
            print(f"⚠️  数据库名已规范化: '{original_database}' -> '{database}'")
            print(f"   原因: Neo4j 数据库名只能包含字母、数字、点、下划线和横线")
        
        if uri and user and password and database:
            print(f"\n🔗 Neo4j 配置:")
            print(f"  URI: {uri}")
            print(f"  数据库: {database}")
            print(f"  用户: {user}")
            # 创建数据库，如失败则提示并退出
            try:
                ensure_neo4j_database(uri, user, password, database)
            except Exception as e:
                print(f"❌ 创建数据库失败: {e}")
                print("   提示: 数据库名仅可包含字母、数字、点、横线 (例如 linze-resolved)")
                sys.exit(1)
        else:
            print("❌ Neo4j 配置不完整")
            sys.exit(1)
    else:
        print("❌ 未找到 Neo4j 配置")
        sys.exit(1)
    
    # 加载图
    if not graphml_path.exists():
        print(f"❌ 错误: 找不到 GraphML 文件: {graphml_path}")
        sys.exit(1)
    
    graph = load_graphml(graphml_path)
    
    # 检查是否有中文翻译（支持name_zh和chinese_name两种格式）
    nodes_with_chinese = sum(1 for n in graph.nodes() 
                            if graph.nodes[n].get("name_zh") or graph.nodes[n].get("chinese_name"))
    if nodes_with_chinese > 0:
        print(f"\n📝 检测到 {nodes_with_chinese} 个节点包含中文翻译（name_zh 或 chinese_name）")
    else:
        print("\n⚠️  未检测到中文翻译属性（name_zh 或 chinese_name）")
        print("   提示: 运行 generate_chinese_names.py 可以生成中文翻译")
    
    # 连接 Neo4j
    print(f"\n🔌 连接 Neo4j...")
    driver = None
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        print("✅ 连接成功!")
    except Exception as e:
        print(f"❌ 连接 Neo4j 失败: {e}")
        print("\n💡 提示:")
        print("  - 检查 Neo4j 服务是否运行")
        print("  - 检查 URI、用户名和密码是否正确")
        print("  - 如果是远程连接，检查防火墙设置")
        if driver:
            driver.close()
        sys.exit(1)
    
    try:
        # 清空数据库（默认清空）
        if args.clean:
            print("\n🧹 清空数据库模式（默认）")
            clean_neo4j_database(driver, database)
        else:
            print("\n⚠️  追加模式：不清空现有数据")
        
        # 导入数据
        import_nodes(driver, graph, database, resume=args.resume)
        import_edges(driver, graph, database, resume=args.resume)
        
        # 创建索引
        create_indexes(driver, database)
        
        # 获取统计信息
        print("\n" + "=" * 60)
        print("✅ 导入完成!")
        print("=" * 60)
        
        node_count, rel_count, type_stats, chinese_count, rel_type_stats = get_statistics(driver, database)
        print(f"\n📊 数据库统计:")
        print(f"  - 总节点数: {node_count}")
        print(f"  - 总关系数: {rel_count}")
        if chinese_count > 0:
            print(f"  - 包含中文翻译的节点数: {chinese_count}")
        
        if rel_type_stats:
            print(f"\n🔗 关系类型分布:")
            for stat in rel_type_stats:
                print(f"  - {stat['rel_type']}: {stat['count']}")
        
        if type_stats:
            print(f"\n📈 节点类型分布 (Top 10):")
            for stat in type_stats:
                print(f"  - {stat['type']}: {stat['count']}")
        
        print("\n" + "=" * 60)
        print("🎉 处理成功完成!")
        print("=" * 60)
        print("\n💡 下一步:")
        print("  1. 打开 Neo4j Browser: http://localhost:7474 (或你的 Neo4j 地址)")
        print(f"  2. 切换到数据库: USE {database}")
        print("  3. 运行查询: MATCH (n) RETURN n LIMIT 25")
        print("  4. 查看完整图谱: MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 50")
        print("  5. 查看PROMOTES关系: MATCH (n)-[r:PROMOTES]->(m) RETURN n, r, m LIMIT 25")
        print("  6. 查看INHIBITS关系: MATCH (n)-[r:INHIBITS]->(m) RETURN n, r, m LIMIT 25")
        print("  7. 查看TRIGGERS关系: MATCH (n)-[r:TRIGGERS]->(m) RETURN n, r, m LIMIT 25")
        if chinese_count > 0:
            print("  8. 查看有中文翻译的节点: MATCH (n) WHERE n.chinese_name IS NOT NULL RETURN n LIMIT 25")
            print("  9. 搜索中文名称: MATCH (n) WHERE n.chinese_name CONTAINS '二氧化碳' RETURN n")
        print("=" * 60)
    
    except Exception as e:
        print(f"\n❌ 导入过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    finally:
        driver.close()


if __name__ == "__main__":
    main()

