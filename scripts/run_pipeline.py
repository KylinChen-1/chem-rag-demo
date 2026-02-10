#!/usr/bin/env python3
"""
知识图谱清洗 Pipeline 统一管理脚本 (chem-rag-demo)

功能：
- 统一管理所有输入输出路径（基于项目根目录）
- 按顺序执行 01-05 的清洗步骤
- 支持选择性执行、断点续跑

使用示例：
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --steps 01,02,03
    python scripts/run_pipeline.py --from-step 03 --force
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional
import time
from datetime import datetime
import logging


# 项目根目录（即 Chem-RAGanything-demo / chem-rag-demo 仓库根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============ Pipeline 配置 ============
class PipelineConfig:
    """Pipeline 配置类 - 路径相对于项目根"""

    def __init__(self):
        self.workspace = PROJECT_ROOT

        # 输入：示例 GraphML（可被 --input 覆盖）
        self.input_graphml = self.workspace / "data" / "sample_graphml" / "sample.graphml"

        # 输出目录（中间文件与最终结果）
        self.output_dir = self.workspace / "output"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.step01_output = self.output_dir / "graph_chunk_entity_relation_semantic_aligned.graphml"
        self.step02_output = self.output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed.graphml"
        self.step03_output = self.output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed.graphml"
        self.step04_output = self.output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml"
        self.final_output = self.step04_output

        # 配置文件与 Pipeline 脚本
        self.config_file = self.workspace / "config" / "config.yaml"
        self.pipeline_dir = self.workspace / "src" / "pipeline"
        self.scripts = {
            "01": self.pipeline_dir / "01_semantic_alignment.py",
            "02": self.pipeline_dir / "02_fix_entity_types.py",
            "03": self.pipeline_dir / "03_generate_chinese_names.py",
            "04": self.pipeline_dir / "04_produce_knowledge.py",
            "05": self.pipeline_dir / "05_import_resolved_kg_to_neo4j.py",
        }

        self.neo4j_database = "chem-graphrag"
        self.step_descriptions = {
            "01": "语义对齐 - 合并相同实体，生成 canonical_id",
            "02": "修正实体类型 - 基于字典映射修正实体类型",
            "03": "生成中文名称 - 为实体生成中文翻译",
            "04": "提取逻辑关系 - 将 MENTIONS 转换为科学逻辑关系",
            "05": "导入 Neo4j - 将清洗后的图谱导入到数据库",
        }


# ============ Pipeline 执行器 ============
class PipelineRunner:
    """Pipeline 执行器"""

    def __init__(self, config: PipelineConfig, force: bool = False):
        self.config = config
        self.start_time = None
        self.step_times = {}
        self.force = force

    def print_header(self):
        print("=" * 80)
        print("Chem-GraphRAG Pipeline — 知识图谱清洗")
        print("=" * 80)
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"输入文件: {self.config.input_graphml}")
        print(f"最终输出: {self.config.final_output}")
        print(f"Neo4j 数据库: {self.config.neo4j_database}")
        print("=" * 80)
        print()

    def print_step_header(self, step: str, description: str):
        print("\n" + "=" * 80)
        print(f"步骤 {step}: {description}")
        print("=" * 80)
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

    def print_step_footer(self, step: str, success: bool, elapsed: float):
        status = "✅ 成功" if success else "❌ 失败"
        print(f"\n{status} - 耗时: {elapsed:.2f} 秒")
        self.step_times[step] = elapsed
        print("=" * 80)

    def check_input_file(self, file_path: Path, step: str) -> bool:
        if not file_path.exists():
            print(f"❌ 错误: 步骤 {step} 的输入文件不存在: {file_path}")
            return False
        return True

    def _run_command(self, cmd: List[str], step: str) -> bool:
        step_start = time.time()
        description = self.config.step_descriptions[step]
        self.print_step_header(step, description)
        logging.info(f"执行命令: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.config.workspace),
                check=False,
                capture_output=False,
            )
            elapsed = time.time() - step_start
            success = result.returncode == 0
            if success:
                logging.info(f"步骤 {step} 执行成功，耗时 {elapsed:.2f} 秒")
            else:
                logging.error(f"步骤 {step} 执行失败（退出码: {result.returncode}）")
            self.print_step_footer(step, success, elapsed)
            return success
        except KeyboardInterrupt:
            elapsed = time.time() - step_start
            print(f"\n⚠️  步骤 {step} 被用户中断")
            self.print_step_footer(step, False, elapsed)
            raise
        except Exception as e:
            elapsed = time.time() - step_start
            print(f"❌ 执行步骤 {step} 时出错: {e}")
            self.print_step_footer(step, False, elapsed)
            return False

    def run_step_01(self) -> bool:
        step = "01"
        if not self.force and self.config.step01_output.exists():
            print(f"⏭️  步骤 {step} 已存在，跳过（使用 --force 强制重新运行）")
            return True
        if not self.check_input_file(self.config.input_graphml, step):
            return False
        cmd = [
            sys.executable,
            str(self.config.scripts[step]),
            "--input", str(self.config.input_graphml),
            "--output", str(self.config.step01_output),
            "--config", str(self.config.config_file),
            "--max-workers", "15",
        ]
        return self._run_command(cmd, step)

    def run_step_02(self) -> bool:
        step = "02"
        if not self.force and self.config.step02_output.exists():
            print(f"⏭️  步骤 {step} 已存在，跳过")
            return True
        if not self.check_input_file(self.config.step01_output, step):
            return False
        cmd = [
            sys.executable,
            str(self.config.scripts[step]),
            "--input", str(self.config.step01_output),
            "--output", str(self.config.step02_output),
        ]
        return self._run_command(cmd, step)

    def run_step_03(self) -> bool:
        step = "03"
        if not self.check_input_file(self.config.step02_output, step):
            return False
        cmd = [
            sys.executable,
            str(self.config.scripts[step]),
            "--input", str(self.config.step02_output),
            "--output", str(self.config.step03_output),
            "--config", str(self.config.config_file),
            "--no-force",
            "--max-workers", "12",
        ]
        return self._run_command(cmd, step)

    def run_step_04(self) -> bool:
        step = "04"
        if not self.force and self.config.step04_output.exists():
            print(f"⏭️  步骤 {step} 已存在，跳过")
            return True
        if not self.check_input_file(self.config.step03_output, step):
            return False
        cmd = [
            sys.executable,
            str(self.config.scripts[step]),
            "--input", str(self.config.step03_output),
            "--output", str(self.config.step04_output),
            "--config", str(self.config.config_file),
            "--max-workers", "12",
            "--batch-size", "50",
        ]
        return self._run_command(cmd, step)

    def run_step_05(self) -> bool:
        step = "05"
        if not self.check_input_file(self.config.final_output, step):
            return False
        cmd = [
            sys.executable,
            str(self.config.scripts[step]),
            "--graphml", str(self.config.final_output),
            "--config", str(self.config.config_file),
            "--database", self.config.neo4j_database,
            "--resume",
        ]
        return self._run_command(cmd, step)

    def run_pipeline(self, steps: Optional[List[str]] = None, from_step: Optional[str] = None, skip_steps: Optional[List[str]] = None) -> bool:
        self.start_time = time.time()
        self.print_header()
        all_steps = ["01", "02", "03", "04", "05"]
        if steps:
            steps_to_run = [s for s in steps if s in all_steps]
        elif from_step:
            start_idx = all_steps.index(from_step) if from_step in all_steps else 0
            steps_to_run = all_steps[start_idx:]
        else:
            steps_to_run = all_steps
        if skip_steps:
            steps_to_run = [s for s in steps_to_run if s not in skip_steps]
        if not steps_to_run:
            print("❌ 没有要执行的步骤")
            return False
        print(f"📋 将执行: {', '.join(steps_to_run)}\n")
        step_runners = {
            "01": self.run_step_01,
            "02": self.run_step_02,
            "03": self.run_step_03,
            "04": self.run_step_04,
            "05": self.run_step_05,
        }
        for step in steps_to_run:
            if step not in step_runners:
                continue
            if not step_runners[step]():
                print(f"\n❌ 步骤 {step} 执行失败，Pipeline 终止")
                return False
        self.print_summary()
        return True

    def print_summary(self):
        total_time = time.time() - self.start_time if self.start_time else 0
        print("\n" + "=" * 80)
        print("Pipeline 执行完成")
        print("=" * 80)
        print(f"总耗时: {total_time:.2f} 秒")
        print(f"✅ 最终输出: {self.config.final_output}")
        print(f"📊 Neo4j 数据库: {self.config.neo4j_database}")
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Chem-GraphRAG 知识图谱清洗 Pipeline")
    parser.add_argument("--steps", type=str, help="只执行指定步骤，逗号分隔，如: 01,02,03")
    parser.add_argument("--from-step", type=str, choices=["01", "02", "03", "04", "05"], help="从指定步骤开始")
    parser.add_argument("--skip-steps", type=str, help="跳过的步骤，逗号分隔")
    parser.add_argument("--input", type=str, help="覆盖默认输入 GraphML 路径")
    parser.add_argument("--output-dir", type=str, help="覆盖默认输出目录")
    parser.add_argument("--database", type=str, help="Neo4j 数据库名")
    parser.add_argument("--force", action="store_true", help="强制重新运行已存在步骤")
    parser.add_argument("--log", type=str, help="日志文件路径")
    args = parser.parse_args()

    log_path = Path(args.log) if args.log else (PROJECT_ROOT / "output" / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    config = PipelineConfig()
    if args.input:
        config.input_graphml = Path(args.input)
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        config.step01_output = output_dir / "graph_chunk_entity_relation_semantic_aligned.graphml"
        config.step02_output = output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed.graphml"
        config.step03_output = output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed.graphml"
        config.step04_output = output_dir / "graph_chunk_entity_relation_semantic_aligned_fixed_logic.graphml"
        config.final_output = config.step04_output
    if args.database:
        config.neo4j_database = args.database

    steps = [s.strip() for s in args.steps.split(",")] if args.steps else None
    skip_steps = [s.strip() for s in args.skip_steps.split(",")] if args.skip_steps else None

    runner = PipelineRunner(config, force=args.force)
    success = runner.run_pipeline(steps=steps, from_step=args.from_step, skip_steps=skip_steps)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
