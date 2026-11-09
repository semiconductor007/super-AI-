# 截止前回退包部署

回退包为 [masked_table_platform_stage_v001.zip](runs/fallback_v001/masked_table_platform_stage_v001.zip)，258,187,360 字节，SHA256 `a1252479096151ce311530df71be174463c02ae0e9712b2112fe94db438039e3`。解包得到一个完整 `participant/`。乒乓球默认入口指向已验证的 MASKED_TABLE，篮球默认入口保持官方实现。与原独立运行包相比，仅乒乓球参赛者代码区的 `solution.py` 内容变更。209 个文件和 ZIP CRC 已验证，两任务完整性及入口导入均通过。

1. 把 ZIP 上传至平台队长实例的系统盘，在新的暂存目录核对 `sha256sum` 后解包。先备份旧工程，再将包内完整的 `participant/` 部署为系统盘上的 `/participant`。如 `/participant` 现为数据盘软链接，先确认平台镜像实际纳入的路径，保留旧路径供回退。
2. 在目标实例运行下面的默认入口联合自测。核对乒乓球 15 段 2,109 帧、篮球 2 段 1,500 帧都成功，输出格式无错误。此处无需通过 `SOLUTION` 环境变量切换入口。

```bash
cd /participant
check_dir=$(mktemp -d /tmp/masked-table-selftest.XXXXXX)
mkdir "$check_dir/input"
ln -s /participant/pingpang/public_data "$check_dir/input/pingpang"
ln -s /participant/basketball/public_data "$check_dir/input/basketball"
env -u SOLUTION ./run_all.sh "$check_dir/input" "$check_dir/output"
```

3. 自测成功后，按方式一在实例页上传大赛镜像。等赛事提交页出现新镜像，再选择它提交，核对评测状态。历史规则记录最后一次成功提交计排名，现场按当前页面为准。

原版 GPU 冷暖及篮球验收见[独立包记录](../20261108_main_release_readiness/实验记录.md)。本次只把同一入口设为默认并做本地核验，平台实例中的默认入口联合自测与正式提交仍待执行。
