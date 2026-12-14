# 估重记录与华为云 RDS for PostgreSQL

估重服务通过 PostgreSQL 连接使用 RDS。订单、历史列表、实称数据和更正原因共用一份订单状态，`verify` 记录实称，`amend-verify` 保留原值和修订历史。旧任务、照片、单据、录音和请求去重记录一起迁移。Redis 缓存过期不会影响这些记录。

## 连接

先为应用准备独立的 UTF-8 数据库或专用 schema。使用有权在其中建表、读写表和使用序列的专用角色，避免和其他应用共用表。ECS 应能从内网访问该实例。安装 `psycopg[binary]` 3，集成测试使用 3.2.13。SQLite 路径无需安装此依赖。

以下变量二选一。均未设置时继续使用数据目录中的 `fruit.sqlite3`。

| 变量 | 约定 |
| --- | --- |
| `FRUIT_DATABASE_URL_FILE` | 推荐。指向以 UTF-8 保存、只有一行 PostgreSQL 连接 URI 的密钥文件。容器内路径可用 `/run/secrets/fruit_database_url`。 |
| `FRUIT_DATABASE_URL` | 由受保护的运行环境直接注入同一 URI。 |

示例仅展示格式。用户名和密码中的特殊字符需按 URI 规则编码。密钥文件放在代码和静态站点目录之外，容器以只读方式挂载，应用用户需要有读取权限。

~~~text
postgresql://APP_USER:ENCODED_PASSWORD@RDS_HOST:5432/fruit?sslmode=verify-full&sslrootcert=/run/secrets/rds-ca.pem
~~~

对非本地地址，未指定 `sslmode` 时使用 `verify-full`。使用与证书主机名相符的地址和实例对应的根证书。指定数据库后，连接或初始化失败会中止启动，运行时连接故障会返回 503。网络中断后用原 `request_id` 重试同一请求，避免重复写入。不要把连接 URI、订单或媒体放进日志、仓库和参赛附件。

## 从 SQLite 切换

旧数据不会随环境变量更改而自动转移。已有数据时，请在原服务停止写入后完成迁移，再启动指向 RDS 的服务。切换前保留可恢复的 SQLite 备份及原有数据卷。若启用了 WAL，可在原环境中使用 SQLite 的在线备份功能获取一致快照，直接复制单个主文件可能遗漏尚未合并的内容。

以下命令在已注入上述连接配置、可读取 SQLite 文件的环境中从应用目录执行。容器内的源文件通常为 `/data/fruit.sqlite3`。目标为全新数据库时，脚本会创建七张表。演练和正式迁移需要目标表独占锁，应在维护窗口执行。

~~~sh
python migrate_rds.py /data/fruit.sqlite3
python migrate_rds.py /data/fruit.sqlite3 --apply
python migrate_rds.py /data/fruit.sqlite3 --verify
~~~

1. 默认演练以只读方式打开 SQLite，检查完整性和外键。在 PostgreSQL 事务内按顺序复制并回读每张表，比较行数和带字段类型、长度的 SHA-256，最后回滚。非空目标仅比对已有数据。
2. `--apply` 在全部表验证成功后提交，保留原来的记录顺序和请求幂等键。已存在完全相同的数据时返回 `copied=false`。有任意差异即停止，原有目标数据不会被覆盖。若提交期间连接中断，先执行下一步确定结果。
3. `--verify` 在新连接上以只读方式重新核对。确认退出码为 0、输出 `verified=true` 和七张表的行数符合预期。此时可连接 RDS 启动服务，核对 `/api/health`、`/api/orders/summary`、旧订单详情、实称记录和图片，确认后再开放写入。

开放写入前需要回退时，停服务、移除数据库配置并改回原数据卷。RDS 开始接收新单之后，旧 SQLite 已落后，回退前应先停写并核对增量数据。两个后端不会自动同步。

## 隔离验证

从应用根目录执行以下测试。默认覆盖 SQLite 和配置检查。额外注入 `FRUIT_TEST_DATABASE_URL`，可在测试 PostgreSQL 上复用整套订单 HTTP 用例，并检查迁移、并发重试和事务回滚。测试账号需要在测试库中创建和删除独立 schema 的权限。每个用例只清理自己新建的随机 schema。请使用单独的测试库，勿传入线上地址。

~~~sh
python -m pytest -q tests/test_rds_storage.py tests/test_server_orders.py
~~~

本地 PostgreSQL 通过测试说明协议和数据读写可用。云上验收应另行记录实际实例、应用切换和核验结果。
