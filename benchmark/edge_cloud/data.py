# -*- coding: utf-8 -*-
"""云边实验数据生成器（修订版）。Python >= 3.9，依赖 numpy、PyYAML；MySQL 另需 pymysql。

兼容原接口：DataGenerator(dataset).get_instance(task_n, server_m)。返回 float64 的
(task_n, 6) 数组，列顺序固定为 cpu, io, bandwidth, ram, timestamp, duration。
task_n 是总任务数；server_m 只校验，不改变任务流。默认种子读取 DATA_SEED，未设置为 2026。
同一生成器连续调用产生可复现的不同窗口；不同服务器配置应回放同一保存实例。

数据库：沿用 database.yaml 的 mysql/sqlite 段。优先使用配置中明确的 backend；
否则有 mysql 段则使用 MySQL，否则 SQLite。连接/查询失败不更换来源、不生成假数据。
默认在本文件旁找 database.yaml，再找当前工作目录；显式 config_path 优先。
SQLite 相对路径相对于配置文件目录，文件必须已经存在。

字段：默认按名称匹配 id,cpu,io,bandwidth,ram,timestamp,duration（大小写不敏感）。
允许 memory->ram、arrival_time->timestamp、execution_time->duration 这三个别名；
其他名称必须显式映射。例如 columns={"timestamp": "submit_time", "ram": "mem"}。
也可在 database.yaml 中增加：
    data_generation:
      columns:
        google_cluster_trace:
          timestamp: submit_time
          ram: mem
绝不再按 SELECT * 的列位置猜测含义。时间列必须是数值类型。

单位：默认保留原始尺度，不进行每批 min-max、不截断资源需求。resource_scale 是
四种资源各自的固定除数；timestamp_scale/duration_scale 是各自时间单位的乘数。
二者转换后必须与环境的 delay、max_time 使用相同时间单位。默认 time_unit='unspecified'，
不声称原始单位就是毫秒。分母应来自物理参考容量或训练集，不能用测试批次拟合。

数据库实例是按(timestamp,id)排序的随机连续窗口，无放回、无补齐。记录不足直接报错。
row_range=(start,stop) 可限定排序后行区间 [start,stop)，用于显式划分数据；调用者应
结合时间/用户/任务组设计隔离，行区间本身不保证同一实体不会跨集合。
源表需保持不变；正式实验应保存实例并回放，避免数据库变化影响重复实验。

快速验证（不需要数据库）：
    python data.py --dataset synthetic --task-n 100 --output smoke.npz
检查真实表结构（需要原 database.yaml）：
    python data.py --dataset google_cluster_trace --inspect
只读检查三个数据集，生成可分享的汇总报告（不含数据库账号/口令）：
    python data.py --audit --datasets all --output data_audit.json
审计会扫描全表，检查原始值；不自动推断单位、归一化或修改数据库。
按时间划分 70%/15%/15%，批量生成用于第二步验收的固定实例：
    python data.py --prepare --datasets all --task-ns 500 1000 --num-instances 3 --out-dir instances_step2
生成目录内的 manifest.json 是验收清单；train/validation/test 下为 NPZ 实例。
同一时间戳不会跨集合，实际比例可能偏离目标。不同集合源 ID 不重叠；同一集合内的
不同实例可有部分记录重叠，不可宣称这些窗口完全独立。每组同规模实例起点不同。
--num-instances 3 仅为生成流程验收，不代表论文重复次数或训练规模已经确定。
--prepare 不会覆盖非空目录。失败也会写 manifest.json，可提交该清单排查。
生成固定实例：
    python data.py --dataset google_cluster_trace --task-n 500 --seed 2026 --output tasks.npz
回放：
    tasks, metadata = DataGenerator.load_instance("tasks.npz", expected_task_n=500)
注意：原 main.py 尚未自动保存元数据/回放实例，正式实验入口在后续步骤接入。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import warnings

import numpy as np


FIELDS = ("cpu", "io", "bandwidth", "ram", "timestamp", "duration")
timestamp_idx = 4
FORMAT_VERSION = 1
BENCHMARK_DATASETS = ("google_cluster_trace", "alibaba_cluster_trace", "eua_dataset")


class DataGenerationError(ValueError):
    """数据、字段或配置不符合实验约定。"""


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise DataGenerationError(f"{name} 必须是整数。")
    if value < minimum:
        raise DataGenerationError(f"{name} 必须 >= {minimum}。")
    return int(value)


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise DataGenerationError(f"不支持的表名或列名：{value!r}；请使用字母、数字和下划线。")
    return "`" + value + "`"


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise DataGenerationError(f"{name} 必须是有限正数。")
    return value


def _digest(tasks):
    return hashlib.sha256(np.asarray(tasks, dtype="<f8").tobytes(order="C")).hexdigest()


class DataGenerator:
    def __init__(self, dataset, seed=None, *, config_path=None, backend=None,
                 columns=None, resource_scale=(1, 1, 1, 1),
                 timestamp_scale=1.0, duration_scale=1.0,
                 time_unit="unspecified", row_range=None,
                 synthetic_cpu_max=1.0):
        _identifier(dataset)
        self.dataset = dataset
        self.seed = _integer(int(os.environ.get("DATA_SEED", "2026")) if seed is None
                             else seed, "seed")
        self.rng = np.random.default_rng(self.seed)
        self.config_path = config_path
        if backend not in (None, "mysql", "sqlite"):
            raise DataGenerationError("backend 必须为 mysql 或 sqlite。")
        self.backend = backend
        self.columns = dict(columns or {})
        self.resource_scale = np.asarray(resource_scale, dtype=np.float64)
        if (self.resource_scale.shape != (4,) or not np.all(np.isfinite(self.resource_scale))
                or np.any(self.resource_scale <= 0)):
            raise DataGenerationError("resource_scale 必须包含四个有限正数。")
        self.timestamp_scale = _positive(timestamp_scale, "timestamp_scale")
        self.duration_scale = _positive(duration_scale, "duration_scale")
        self.time_unit = str(time_unit)
        self.row_range = None
        if row_range is not None:
            if len(row_range) != 2:
                raise DataGenerationError("row_range 应为 (start, stop)。")
            start, stop = (_integer(x, "row_range") for x in row_range)
            if start >= stop:
                raise DataGenerationError("row_range 必须满足 start < stop。")
            self.row_range = (start, stop)
        if dataset == "synthetic" and row_range is not None:
            raise DataGenerationError("合成数据不使用 row_range；请为不同集合设置独立种子。")
        self.synthetic_cpu_max = _positive(synthetic_cpu_max, "synthetic_cpu_max")
        if self.synthetic_cpu_max < 0.2:
            raise DataGenerationError("synthetic_cpu_max 必须 >= 0.2。")
        self.db = None
        self.cursor = None
        self._resolved_columns = None
        self._instance_index = 0
        self._warned_resources = False
        self.last_metadata = None
        self._last_tasks = None

    @staticmethod
    def _read_config(config_path=None):
        import yaml
        if config_path is None:
            candidates = [Path(__file__).resolve().with_name("database.yaml"),
                          Path.cwd() / "database.yaml"]
            path = next((p for p in candidates if p.is_file()), candidates[0])
        else:
            path = Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到数据库配置：{path}。请传入 config_path。")
        with path.open("r", encoding="utf-8-sig") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise DataGenerationError("database.yaml 必须为配置字典。")
        return cfg, path

    @staticmethod
    def _open_database(cfg, path, backend):
        if backend == "mysql":
            import pymysql
            m = cfg.get("mysql")
            if not isinstance(m, dict):
                raise DataGenerationError("缺少 mysql 配置段。")
            # 不打印用户名、口令或配置全文；错误不会触发来源切换。
            return pymysql.connect(host=m["host"], port=int(m.get("port", 3306)),
                                   user=m["user"], password=m["password"],
                                   database=m["database"], charset="utf8mb4",
                                   connect_timeout=10, cursorclass=pymysql.cursors.Cursor)
        s = cfg.get("sqlite")
        if not isinstance(s, dict) or not s.get("database_file"):
            raise DataGenerationError("缺少 sqlite.database_file 配置。")
        db_path = Path(s["database_file"]).expanduser()
        if not db_path.is_absolute():
            db_path = path.parent / db_path
        db_path = db_path.resolve()
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite 文件不存在：{db_path}；不会创建空数据库。")
        return sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)

    @staticmethod
    def connect(dataset, config_path=None, backend=None):
        """兼容旧静态方法；普通使用建议通过 with DataGenerator(...) 管理连接。"""
        if dataset == "synthetic":
            return None
        _identifier(dataset)
        cfg, path = DataGenerator._read_config(config_path)
        selected = backend or cfg.get("backend") or ("mysql" if "mysql" in cfg else "sqlite")
        if selected not in ("mysql", "sqlite"):
            raise DataGenerationError("backend 必须为 mysql 或 sqlite。")
        return DataGenerator._open_database(cfg, path, selected)

    def _ensure_connection(self):
        if self.db is not None:
            return
        cfg, path = self._read_config(self.config_path)
        self.backend = self.backend or cfg.get("backend") or ("mysql" if "mysql" in cfg else "sqlite")
        if self.backend not in ("mysql", "sqlite"):
            raise DataGenerationError("backend 必须为 mysql 或 sqlite。")
        mappings = cfg.get("data_generation", {}).get("columns", {}).get(self.dataset, {})
        self.columns = {**mappings, **self.columns}
        self.db = self._open_database(cfg, path, self.backend)
        self.cursor = self.db.cursor()

    def inspect_columns(self):
        """仅返回实际列名，帮助核对字段；不读取数据库口令或整表。"""
        if self.dataset == "synthetic":
            return list(FIELDS)
        self._ensure_connection()
        self.cursor.execute(f"SELECT * FROM {_identifier(self.dataset)} LIMIT 0")
        return [item[0] for item in self.cursor.description]

    def _resolve_columns(self):
        if self._resolved_columns is not None:
            return self._resolved_columns
        names = self.inspect_columns()
        lookup = {name.lower(): name for name in names}
        if len(lookup) != len(names):
            raise DataGenerationError("存在大小写冲突的列名，请核对表结构。")
        aliases = {"ram": "memory", "timestamp": "arrival_time", "duration": "execution_time"}
        unknown = set(self.columns) - {"id", *FIELDS}
        if unknown:
            raise DataGenerationError(f"字段映射包含未知标准字段：{sorted(unknown)}")
        resolved = {}
        for field in ("id", *FIELDS):
            target = self.columns.get(field)
            if target is None:
                target = field if field in lookup else aliases.get(field, field)
            if not isinstance(target, str) or target.lower() not in lookup:
                raise DataGenerationError(
                    f"无法定位字段 {field!r}；实际列名：{names}。"
                    "请用 columns 或 database.yaml 的 data_generation.columns 显式映射。")
            resolved[field] = lookup[target.lower()]
            _identifier(resolved[field])
        if len(set(resolved.values())) != len(resolved):
            raise DataGenerationError("不同标准字段不能映射到同一数据库列。")
        self._resolved_columns = resolved
        return resolved

    def audit(self, chunk_size=10000):
        """只读、分块扫描整张表。统计原始尺度，不消耗采样 RNG 或生成实验实例。

        范围/均值仅针对可转换为有限数值的单元格；异常单独计数。
        数值大小无法证明物理单位或归一化正确，报告始终保留单位待核实状态。
        原始负时间戳单独计数，不自动判无效（相对时间可平移）。
        """
        _integer(chunk_size, "chunk_size", 1)
        if self.dataset == "synthetic":
            raise DataGenerationError("audit 用于数据库整表；合成数据请使用普通生成命令。")
        cols = self._resolve_columns()
        table = _identifier(self.dataset)
        id_col = _identifier(cols["id"])
        self.cursor.execute(f"SELECT COUNT(*), COUNT({id_col}), COUNT(DISTINCT {id_col}) FROM {table}")
        total, nonnull_ids, distinct_ids = map(int, self.cursor.fetchone())
        if self.backend == "mysql":
            self.cursor.execute(f"SHOW COLUMNS FROM {table}")
            sql_types = {str(row[0]): str(row[1]) for row in self.cursor.fetchall()}
        else:
            self.cursor.execute(f"PRAGMA table_info({table})")
            sql_types = {str(row[1]): str(row[2]) for row in self.cursor.fetchall()}
        report = {
            "dataset": self.dataset, "backend": self.backend, "scope": "whole_table_raw_values",
            "total_rows": total, "distinct_ids": distinct_ids,
            "null_id_rows": total - nonnull_ids,
            "duplicate_id_extra_rows": nonnull_ids - distinct_ids,
            "columns": cols,
            "sql_types": {key: sql_types.get(value, "unknown") for key, value in cols.items()},
            "fields": {key: {"finite_count": 0, "null_count": 0, "non_numeric_count": 0,
                              "non_finite_count": 0, "negative_count": 0, "zero_count": 0,
                              "above_one_count": 0, "min": None, "max": None, "mean": None}
                       for key in FIELDS},
            "rows_with_invalid_task_values": 0, "scanned_rows": 0,
            "arrival_order_violations": 0, "equal_timestamp_adjacent_pairs": 0,
            "first_five_rows": [], "units_verified": False,
            "conversion_settings": {"resource_divisors": self.resource_scale.tolist(),
                                    "timestamp_multiplier": self.timestamp_scale,
                                    "duration_multiplier": self.duration_scale,
                                    "declared_time_unit": self.time_unit},
            "notes": ["统计基于数据库原始值，未应用缩放。",
                      "同名字段、数值小于 1 均不能证明单位一致或已正确归一化。",
                      "负原始时间戳仅单独报告；排序后生成实例时将平移到零。",
                      "首五条为数值排序查询结果；文本时间列可能排序错误，需核对字段类型。",
                      "本报告不提供分位数，也不能替代字段来源与入库过程核查。"]}
        names = ", ".join(_identifier(cols[key]) for key in ("id", *FIELDS))
        query = (f"SELECT {names} FROM {table} ORDER BY "
                 f"{_identifier(cols['timestamp'])} ASC, {id_col} ASC")
        # MySQL 默认 Cursor 会缓冲全表，审计单独用流式游标控制内存。
        if self.backend == "mysql":
            import pymysql
            scan_cursor = self.db.cursor(pymysql.cursors.SSCursor)
        else:
            scan_cursor = self.db.cursor()
        previous_time = None
        try:
            scan_cursor.execute(query)
            while True:
                rows = scan_cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for row in rows:
                    invalid = False
                    sample = {"id": None if row[0] is None else str(row[0])}
                    for i, key in enumerate(FIELDS, start=1):
                        raw = row[i]
                        stats = report["fields"][key]
                        sample[key] = None
                        if raw is None:
                            stats["null_count"] += 1
                            invalid = True
                            continue
                        try:
                            value = float(raw)
                        except (TypeError, ValueError, OverflowError):
                            stats["non_numeric_count"] += 1
                            invalid = True
                            continue
                        if not np.isfinite(value):
                            stats["non_finite_count"] += 1
                            invalid = True
                            continue
                        sample[key] = value
                        stats["finite_count"] += 1
                        n = stats["finite_count"]
                        stats["min"] = value if stats["min"] is None else min(stats["min"], value)
                        stats["max"] = value if stats["max"] is None else max(stats["max"], value)
                        # 加权增量均值避免直接累加大量数值造成溢出。
                        stats["mean"] = value if n == 1 else stats["mean"] * ((n-1)/n) + value/n
                        stats["negative_count"] += int(value < 0)
                        stats["zero_count"] += int(value == 0)
                        stats["above_one_count"] += int(value > 1)
                        if (key in FIELDS[:4] and value < 0) or (key == "duration" and value <= 0):
                            invalid = True
                        if key == "timestamp":
                            if previous_time is not None:
                                report["arrival_order_violations"] += int(value < previous_time)
                                report["equal_timestamp_adjacent_pairs"] += int(value == previous_time)
                            previous_time = value
                    report["scanned_rows"] += 1
                    report["rows_with_invalid_task_values"] += int(invalid)
                    if len(report["first_five_rows"]) < 5:
                        report["first_five_rows"].append(sample)
        finally:
            scan_cursor.close()
        report["row_count_changed_during_audit"] = report["scanned_rows"] != total
        report["available_task_sizes_by_count_only"] = [n for n in (500, 1000, 2000, 5000, 10000) if n <= total]
        report["raw_timestamp_span"] = (
            report["fields"]["timestamp"]["max"] - report["fields"]["timestamp"]["min"]
            if report["fields"]["timestamp"]["finite_count"] else None)
        report["status"] = "invalid_data" if (
            total == 0 or report["rows_with_invalid_task_values"] or report["null_id_rows"]
            or report["duplicate_id_extra_rows"] or report["arrival_order_violations"]
            or report["row_count_changed_during_audit"]) else "numeric_checks_passed_units_unverified"
        return report

    @staticmethod
    def _validate(tasks, expected_n):
        if tasks.shape != (expected_n, 6):
            raise DataGenerationError(f"任务形状错误：期望 {(expected_n, 6)}，实际 {tasks.shape}。")
        if not np.all(np.isfinite(tasks)):
            raise DataGenerationError("任务包含 NULL、NaN、无穷值或无法转换的值。")
        if np.any(tasks[:, :4] < 0) or np.any(tasks[:, 5] <= 0):
            raise DataGenerationError("资源需求必须非负，duration 必须严格大于 0。")
        if np.any(tasks[:, 4] < 0) or np.any(np.diff(tasks[:, 4]) < 0):
            raise DataGenerationError("相对到达时间必须非负且非递减。")

    def _generate_synthetic(self, task_n):
        tasks = np.zeros((task_n, 6), dtype=np.float64)
        index = np.arange(task_n)
        gaps = np.where(index < task_n * 0.3, 5.0,
                        np.where(index < task_n * 0.6, 0.5, 2.0))
        tasks[:, 4] = np.cumsum(self.rng.exponential(gaps))
        tasks[:, 0] = self.rng.uniform(0.2, self.synthetic_cpu_max, task_n)
        tasks[:, 1:4] = self.rng.uniform(0.1, 1.0, (task_n, 3))
        tasks[:, 5] = self.rng.uniform(5.0, 20.0, task_n)
        return tasks

    def _database_tasks(self, task_n):
        cols = self._resolve_columns()
        table = _identifier(self.dataset)
        self.cursor.execute(f"SELECT COUNT(*) FROM {table}")
        total = int(self.cursor.fetchone()[0])
        start, stop = self.row_range or (0, total)
        if stop > total:
            raise DataGenerationError(f"row_range 超出表记录数 {total}。")
        if stop - start < task_n:
            raise DataGenerationError(
                f"{self.dataset} 可用区间仅 {stop-start} 条，要求 {task_n} 条；"
                "不会重复采样、补齐或切换为合成数据。")
        offset = int(self.rng.integers(start, stop - task_n + 1))
        selected = ", ".join(_identifier(cols[key]) for key in ("id", *FIELDS))
        marker = "%s" if self.backend == "mysql" else "?"
        self.cursor.execute(
            f"SELECT {selected} FROM {table} "
            f"ORDER BY {_identifier(cols['timestamp'])} ASC, {_identifier(cols['id'])} ASC "
            f"LIMIT {marker} OFFSET {marker}", (task_n, offset))
        rows = self.cursor.fetchall()
        if len(rows) != task_n:
            raise DataGenerationError("查询数量变化，请冻结数据库后重新生成实例。")
        source_ids = [str(row[0]) for row in rows]
        if any(row[0] is None for row in rows) or len(set(source_ids)) != len(source_ids):
            raise DataGenerationError("采样记录的 ID 缺失或重复；请使用唯一标识列。")
        try:
            tasks = np.asarray([row[1:] for row in rows], dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise DataGenerationError("任务六个字段必须能转换为数值，请检查字段与单位。") from exc
        # 拒绝文本列造成的字典序排序，避免抽取错误的时间窗口。
        if np.any(np.diff(tasks[:, 4]) < 0):
            raise DataGenerationError("数据库时间排序与数值顺序不一致；timestamp 应为数值列。")
        return tasks, {"table_rows": total, "row_range": [start, stop],
                       "window_offset": offset, "source_ids": source_ids,
                       "columns": cols}

    def get_instance(self, task_n=500, server_m=5):
        task_n = _integer(task_n, "task_n")
        _integer(server_m, "server_m", 1)
        # 失败后不允许把上一个成功实例误当成本次结果保存。
        self.last_metadata = None
        self._last_tasks = None
        details = {}
        if task_n == 0:
            tasks = np.empty((0, 6), dtype=np.float64)
        elif self.dataset == "synthetic":
            tasks = self._generate_synthetic(task_n)
            details = {"source_ids": list(range(task_n)),
                       "synthetic": {"phase_fractions": [0.3, 0.3, 0.4],
                                     "mean_arrival_gaps": [5.0, 0.5, 2.0],
                                     "cpu_range": [0.2, self.synthetic_cpu_max],
                                     "other_resource_range": [0.1, 1.0],
                                     "duration_range": [5.0, 20.0]}}
        else:
            tasks, details = self._database_tasks(task_n)
        return self._record_instance(tasks, details)

    def _record_instance(self, tasks, details):
        """从已读取的原始记录建立实例，供单次读取及批量生成共用。"""
        tasks = np.array(tasks, dtype=np.float64, copy=True)
        task_n = len(tasks)
        if not np.all(np.isfinite(tasks)):
            raise DataGenerationError("原始任务包含 NULL、NaN 或无穷值。")
        origin = float(tasks[0, 4]) if task_n else 0.0
        tasks[:, 4] = (tasks[:, 4] - origin) * self.timestamp_scale
        tasks[:, 5] *= self.duration_scale
        tasks[:, :4] /= self.resource_scale
        self._validate(tasks, task_n)
        oversized = int(np.sum(np.any(tasks[:, :4] > 1.0, axis=1)))
        if oversized and not self._warned_resources:
            warnings.warn(
                f"{oversized} 个任务至少一项资源需求 > 1；若环境容量为全 1，"
                "这些任务无法独占边缘执行。请核对单位/参考容量；数据不会自动截断。",
                RuntimeWarning, stacklevel=2)
            self._warned_resources = True
        self.last_metadata = {
            "format_version": FORMAT_VERSION, "dataset": self.dataset,
            "source_type": "synthetic" if self.dataset == "synthetic" else "database",
            "backend": None if self.dataset == "synthetic" else self.backend,
            "seed": self.seed, "instance_index": self._instance_index,
            "task_n": task_n, "fields": list(FIELDS), "time_unit": self.time_unit,
            "timestamp_origin": origin, "timestamp_scale": self.timestamp_scale,
            "duration_scale": self.duration_scale, "resource_scale": self.resource_scale.tolist(),
            "tasks_exceeding_unit_capacity": oversized, "sha256": _digest(tasks), **details}
        self._instance_index += 1
        self._last_tasks = tasks.copy()
        return tasks

    def save_instance(self, path):
        """保存最近成功生成的实例及来源；同一文件用 load_instance 回放。"""
        if self._last_tasks is None or self.last_metadata is None:
            raise DataGenerationError("请先成功调用 get_instance。")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 使用文件对象，避免 numpy 自动改变用户指定的后缀。
        with path.open("wb") as f:
            np.savez_compressed(f, tasks=self._last_tasks,
                                metadata=json.dumps(self.last_metadata, ensure_ascii=False))
        return path

    @staticmethod
    def load_instance(path, expected_task_n=None):
        with np.load(path, allow_pickle=False) as saved:
            tasks = np.array(saved["tasks"], dtype=np.float64, copy=True)
            metadata = json.loads(str(saved["metadata"].item()))
        if metadata.get("format_version") != FORMAT_VERSION or metadata.get("fields") != list(FIELDS):
            raise DataGenerationError("实例版本或字段顺序不匹配。")
        n = _integer(metadata["task_n"], "缓存 task_n")
        if expected_task_n is not None and _integer(expected_task_n, "expected_task_n") != n:
            raise DataGenerationError("缓存任务数不符合要求。")
        DataGenerator._validate(tasks, n)
        if _digest(tasks) != metadata.get("sha256"):
            raise DataGenerationError("实例校验和不匹配，数据可能被改动。")
        return tasks, metadata

    def close(self):
        try:
            if self.cursor is not None:
                self.cursor.close()
        finally:
            if self.db is not None:
                self.db.close()
            self.cursor = self.db = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _snapshot(generator, chunk_size=10000):
    """一次有序 SELECT 读取每张表，避免每个窗口重复排序并固定本次抽样来源。"""
    cols = generator._resolve_columns()
    selected = ", ".join(_identifier(cols[key]) for key in ("id", *FIELDS))
    query = (f"SELECT {selected} FROM {_identifier(generator.dataset)} ORDER BY "
             f"{_identifier(cols['timestamp'])} ASC, {_identifier(cols['id'])} ASC")
    if generator.backend == "mysql":
        import pymysql
        cursor = generator.db.cursor(pymysql.cursors.SSCursor)
    else:
        cursor = generator.db.cursor()
    chunks, source_ids = [], []
    try:
        cursor.execute(query)
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            if any(row[0] is None for row in rows):
                raise DataGenerationError("源表存在空 ID。")
            source_ids.extend(str(row[0]) for row in rows)
            try:
                chunks.append(np.asarray([row[1:] for row in rows], dtype=np.float64))
            except (TypeError, ValueError) as exc:
                raise DataGenerationError("源表包含无法转换为数值的任务字段。") from exc
    finally:
        cursor.close()
    if not chunks:
        raise DataGenerationError("源表为空，不能划分数据集。")
    tasks = np.concatenate(chunks, axis=0)
    if len(set(source_ids)) != len(source_ids):
        raise DataGenerationError("源表 ID 不唯一，不能保证集合间无重复。")
    if (not np.all(np.isfinite(tasks)) or np.any(tasks[:, :4] < 0)
            or np.any(tasks[:, 5] <= 0) or np.any(np.diff(tasks[:, 4]) < 0)):
        raise DataGenerationError("源表存在异常值或时间排序错误，请先运行 --audit。")
    fingerprint = hashlib.sha256(np.asarray(tasks, dtype="<f8").tobytes())
    for source_id in source_ids:
        fingerprint.update(json.dumps(source_id, ensure_ascii=False).encode("utf-8") + b"\n")
    return tasks, source_ids, fingerprint.hexdigest(), cols


def _temporal_splits(timestamps, ratios):
    ratios = np.asarray(ratios, dtype=np.float64)
    if (ratios.shape != (3,) or not np.all(np.isfinite(ratios))
            or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1.0, rtol=0, atol=1e-9)):
        raise DataGenerationError("split_ratios 必须为三个正数，且总和为 1。")
    n = len(timestamps)
    if n < 3:
        raise DataGenerationError("至少需要三个不同到达时间的记录组才能划分三个集合。")
    boundaries = [0]
    for fraction in np.cumsum(ratios)[:2]:
        target = min(int(n * fraction), n - 1)
        # 将落在同一时刻任务组内部的切点移到该组开头。
        boundaries.append(int(np.searchsorted(timestamps, timestamps[target], side="left")))
    boundaries.append(n)
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise DataGenerationError("时间戳过度集中导致空集合；请调整划分比例或数据范围。")
    result = {}
    for name, start, stop, ratio in zip(("train", "validation", "test"), boundaries, boundaries[1:], ratios):
        result[name] = {"row_range": [start, stop], "rows": stop - start,
                        "target_ratio": float(ratio), "actual_ratio": (stop-start)/n,
                        "raw_time_min": float(timestamps[start]),
                        "raw_time_max": float(timestamps[stop-1])}
    if not (result["train"]["raw_time_max"] < result["validation"]["raw_time_min"]
            and result["validation"]["raw_time_max"] < result["test"]["raw_time_min"]):
        raise DataGenerationError("集合的时间范围发生交叉。")
    return result


def _write_json(path, value):
    """清单原子写入，避免中途中断产生半个 JSON。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def prepare_instances(datasets, out_dir, *, task_ns=(500, 1000), num_instances=3,
                      seed=2026, split_ratios=(0.70, 0.15, 0.15), config_path=None, backend=None):
    """生成固定任务文件；读取后立即回放校验，并写入 manifest.json。

    一个数据集在本次运行中只读一次源表。源表指纹记录完整输入，输出不包含连接凭据。
    划分只基于时间和唯一 ID；没有任务组/用户标识时，不声称完成实体级泄漏检查。
    """
    seed = _integer(seed, "seed")
    num_instances = _integer(num_instances, "num_instances", 1)
    task_ns = sorted(set(_integer(n, "task_n", 1) for n in task_ns))
    datasets = list(dict.fromkeys(datasets))
    if not task_ns or not datasets:
        raise DataGenerationError("数据集和任务规模不能为空。")
    for dataset in datasets:
        _identifier(dataset)
        if dataset == "synthetic":
            raise DataGenerationError("--prepare 使用真实数据库表；合成数据仍用普通生成模式。")
    # 提前校验比例，错误参数不应开始数据库操作或产生半成品。
    ratios = np.asarray(split_ratios, dtype=np.float64)
    if (ratios.shape != (3,) or not np.all(np.isfinite(ratios)) or np.any(ratios <= 0)
            or not np.isclose(ratios.sum(), 1.0, rtol=0, atol=1e-9)):
        raise DataGenerationError("split_ratios 必须为三个正数，且总和为 1。")
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise DataGenerationError("输出目录非空。请使用新的 --out-dir，避免覆盖已有实验实例。")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {
        "manifest_version": 1, "status": "in_progress", "seed": seed,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "task_ns": task_ns, "num_instances_per_size_per_split": num_instances,
        "split_names": ["train", "validation", "test"], "split_ratios": ratios.tolist(),
        "expected_file_count": len(datasets) * 3 * len(task_ns) * num_instances,
        "completed_file_count": 0, "datasets": [], "files": [],
        "units_verified": False, "time_unit": "unspecified", "group_leakage_checked": False,
        "within_split_partial_overlap_allowed": True,
        "notes": ["资源值与持续时间保留原始尺度，每个实例仅将到达时间平移到零。",
                  "同一时间戳不跨集合；同一源 ID 不跨集合。",
                  "同一集合内不同窗口允许部分重叠；不能把窗口数直接当作完全独立样本数。",
                  "源数据的单位、字段来源和实体级泄漏尚需核实，不因数值检查通过而自动确认。",
                  "各算法、消融版本和服务器规模应回放同一文件。训练/验证/测试只使用对应目录。",
                  "本命令验证数据生成；现有 main.py 和训练程序的文件读取接口须在后续步骤接入。"]}
    _write_json(manifest_path, manifest)
    try:
        for dataset in datasets:
            print(f"[{dataset}] 读取并固定本次源数据...", flush=True)
            with DataGenerator(dataset, seed=seed, config_path=config_path, backend=backend) as generator:
                raw, ids, source_hash, columns = _snapshot(generator)
                splits = _temporal_splits(raw[:, 4], ratios)
                entry = {"dataset": dataset, "source_type": "database", "backend": generator.backend,
                         "source_rows": len(raw), "source_sha256": source_hash, "columns": columns,
                         "splits": splits, "unique_source_ids": True,
                         "split_source_ids_disjoint": True, "split_time_ranges_disjoint": True}
                # 在写本数据集任何实例之前检查所有集合是否足够大。
                for split, info in splits.items():
                    if info["rows"] < max(task_ns) + num_instances - 1:
                        raise DataGenerationError(
                            f"{dataset}/{split} 只有 {info['rows']} 条，无法提供任务数 {max(task_ns)} "
                            f"的 {num_instances} 个不同起点窗口；请减少任务数/实例数或调整划分比例。")
                manifest["datasets"].append(entry)
                seen_by_split = {name: set() for name in splits}
                for split, info in splits.items():
                    start, stop = info["row_range"]
                    for n in task_ns:
                        # 稳定字符串摘要派生种子，不依赖 Python 随机化 hash 或数据集执行顺序。
                        tag = f"{seed}|{dataset}|{split}|{n}".encode("utf-8")
                        window_seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], "big")
                        rng = np.random.default_rng(window_seed)
                        offsets = rng.choice(stop-start-n+1, size=num_instances, replace=False) + start
                        for run_index, offset in enumerate(offsets):
                            offset = int(offset)
                            source_ids = ids[offset:offset+n]
                            seen_by_split[split].update(source_ids)
                            instance_id = f"{dataset}/{split}/N{n}_R{run_index:03d}"
                            tasks = generator._record_instance(raw[offset:offset+n], {
                                "table_rows": len(raw), "row_range": [start, stop],
                                "window_offset": offset, "source_ids": source_ids, "columns": columns,
                                "split": split, "instance_id": instance_id,
                                "run_index": run_index, "window_seed": window_seed,
                                "source_sha256": source_hash, "units_verified": False})
                            relative = instance_id + ".npz"
                            path = out_dir / relative
                            generator.save_instance(path)
                            # 真正重新打开交付字节，核对数值、ID、集合、原始时间起点和哈希。
                            replay, metadata = DataGenerator.load_instance(path, expected_task_n=n)
                            if (not np.array_equal(tasks, replay) or metadata["source_ids"] != source_ids
                                    or metadata["split"] != split or metadata["window_offset"] != offset
                                    or metadata["timestamp_origin"] != float(raw[offset, 4])):
                                raise DataGenerationError(f"{instance_id} 保存后回放校验失败。")
                            manifest["files"].append({
                                "path": relative, "dataset": dataset, "split": split, "task_n": n,
                                "run_index": run_index, "window_seed": window_seed,
                                "row_range": [offset, offset+n], "split_row_range": [start, stop],
                                "raw_time_min": float(raw[offset, 4]),
                                "raw_time_max": float(raw[offset+n-1, 4]),
                                "relative_time_span": float(replay[-1, 4]),
                                "duration_min": float(replay[:, 5].min()),
                                "duration_max": float(replay[:, 5].max()),
                                "data_sha256": metadata["sha256"],
                                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "task_count_verified": True, "replay_verified": True})
                            manifest["completed_file_count"] += 1
                        _write_json(manifest_path, manifest)
                        print(f"[{dataset}/{split}] N={n}: {num_instances} 个实例已生成并回放校验", flush=True)
                split_names = list(splits)
                if any(seen_by_split[a] & seen_by_split[b] for i,a in enumerate(split_names)
                       for b in split_names[i+1:]):
                    raise DataGenerationError("输出实例存在跨集合源 ID 重叠。")
                entry["exported_unique_source_ids_per_split"] = {k: len(v) for k,v in seen_by_split.items()}
                entry["exported_cross_split_id_overlap"] = 0
                entry["status"] = "verified"
                _write_json(manifest_path, manifest)
                del raw, ids
        manifest["status"] = "ok"
        manifest["verification"] = {
            "all_expected_files_created": manifest["completed_file_count"] == manifest["expected_file_count"],
            "all_files_replayed": all(f["replay_verified"] for f in manifest["files"]),
            "cross_split_source_id_overlap": 0,
            "same_timestamp_crosses_splits": False,
            "units_and_provenance_verified": False}
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc) if isinstance(exc, DataGenerationError) else (
            "生成失败。请检查数据库连接、依赖、磁盘空间和读写权限；本报告不包含连接凭据。")
        _write_json(manifest_path, manifest)
        print(f"生成未完成，请查看并提供 {manifest_path}", flush=True)
        raise
    _write_json(manifest_path, manifest)
    print(f"完成：{manifest['completed_file_count']} 个实例；验收清单：{manifest_path}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--task-n", type=int, default=100)
    parser.add_argument("--server-m", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--backend", choices=["mysql", "sqlite"])
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--audit", action="store_true", help="只读检查整表；--output 保存 JSON 报告")
    parser.add_argument("--datasets", nargs="+", help="审计或批量生成使用；all 表示三个论文数据集")
    parser.add_argument("--prepare", action="store_true", help="划分并批量生成固定实例及 manifest.json")
    parser.add_argument("--task-ns", nargs="+", type=int, default=[500, 1000])
    parser.add_argument("--num-instances", type=int, default=3)
    parser.add_argument("--split-ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    parser.add_argument("--out-dir", default="instances_step2")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.datasets and not (args.audit or args.prepare):
        parser.error("--datasets 只能与 --audit 或 --prepare 一起使用。")
    if args.prepare:
        if args.audit or args.inspect or args.output:
            parser.error("--prepare 不与 --audit/--inspect/--output 混用；输出目录使用 --out-dir。")
        datasets = args.datasets or list(BENCHMARK_DATASETS)
        if "all" in datasets:
            if datasets != ["all"]:
                parser.error("all 不与其他数据集名混用。")
            datasets = list(BENCHMARK_DATASETS)
        try:
            prepare_instances(datasets, args.out_dir, task_ns=args.task_ns,
                              num_instances=args.num_instances,
                              seed=args.seed if args.seed is not None else int(os.environ.get("DATA_SEED", "2026")),
                              split_ratios=args.split_ratios, config_path=args.config, backend=args.backend)
        except Exception as exc:
            # 不输出可能含数据库账号/主机的底层异常全文。
            print(str(exc) if isinstance(exc, DataGenerationError) else f"失败类型：{type(exc).__name__}")
            raise SystemExit(1) from None
        return
    if args.audit:
        if args.inspect:
            parser.error("--audit 与 --inspect 分别运行。")
        datasets = args.datasets or [args.dataset]
        if "all" in datasets:
            if datasets != ["all"]:
                parser.error("all 不与其他数据集名混用。")
            datasets = list(BENCHMARK_DATASETS)
        audits = []
        failed = False
        for dataset in dict.fromkeys(datasets):
            try:
                with DataGenerator(dataset, seed=args.seed, config_path=args.config,
                                   backend=args.backend) as generator:
                    audit = generator.audit()
                audits.append(audit)
                failed = failed or audit["status"] == "invalid_data"
                print(f"{dataset}: {audit['status']}, rows={audit['total_rows']}")
            except Exception as exc:
                failed = True
                # 驱动异常可能包含连接信息，不将异常全文写入可分享报告。
                message = str(exc) if isinstance(exc, DataGenerationError) else (
                    "连接或查询失败；请核对 database.yaml、表名、依赖及数据库服务。未切换数据来源。")
                audits.append({"dataset": dataset, "status": "error", "error_type": type(exc).__name__,
                               "message": message})
                print(f"{dataset}: error ({type(exc).__name__})")
        result = {"report_version": 1, "datasets": audits,
                  "unit_verification": "pending_source_documentation_or_import_code"}
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output, encoding="utf-8")
            print(f"审计报告已保存：{path}")
        else:
            print(output)
        if failed:
            raise SystemExit(1)
        return
    with DataGenerator(args.dataset, seed=args.seed, config_path=args.config,
                       backend=args.backend) as generator:
        if args.inspect:
            print(json.dumps({"dataset": args.dataset, "columns": generator.inspect_columns()},
                             ensure_ascii=False, indent=2))
            return
        tasks = generator.get_instance(args.task_n, args.server_m)
        if args.output:
            generator.save_instance(args.output)
        info = {k: v for k, v in generator.last_metadata.items() if k != "source_ids"}
        info["shape"] = list(tasks.shape)
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
