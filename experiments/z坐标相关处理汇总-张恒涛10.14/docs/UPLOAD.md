# GitHub 上传说明

上传本包内容即可让队友浏览结论、查看代码和离线复算。原目录共有 1383 个文件、369420523 字节，约 369.4 MB；包含已解压目录与重复压缩包。

## 上传不成功的可能原因

GitHub 网页上传限制为单文件 25 MiB、每批最多 100 个文件。[GitHub 官方说明](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)（2026 年 10 月 14 日核查）。原目录中这两个压缩包超过单文件限制：

|原文件|字节|MiB|
|---|---:|---:|
|乒乓球_全部漏报误报归因_20261014.zip|48246106|46.01|
|乒乓球_z谷底漏报诊断与改进_20261014.zip|26320462|25.10|

原目录文件数也超过网页单批上限。未看到实际报错，无法据此排除网络、仓库权限或分支规则等其他原因。本包已控制为不超过 100 个文件，单文件均小于 25 MiB。

## 推荐网页上传方法

1. 解压 `github_handoff.zip`，打开其中的 `github_handoff` 文件夹。
2. 打开目标 GitHub 仓库，选择 **Add file → Upload files**。
3. 拖入文件夹内的 `README.md`、`docs`、`source`、`reproduce`、`records`、`reports`、`assets`、`tools` 和清单文件。使用文件夹内的内容，便于 README 出现在仓库入口。
4. 提交说明可写“整理 z 坐标与触台检测实验及团队交接资料”。确认上传列表后提交。
5. 上传完成后打开 README，检查“团队交接”链接；队友下载 ZIP 后，按复算说明验证。

如果仓库已有 README，将整个 `github_handoff` 文件夹放入仓库的一个新子目录，保留原仓库入口。隐藏的 `.gitignore` 可用 GitHub Desktop 一起提交；网页未显示该隐藏文件不会影响阅读和复算。

`github_handoff.zip` 本身也可以作为单个小文件上传并供队友下载，但 GitHub 不会自动把仓库中的 ZIP 展开为可浏览的代码，所以优先上传解压后的内容。

## 使用 GitHub Desktop

将这个文件夹内的内容复制到已克隆仓库的目标目录，在 GitHub Desktop 检查变更，填写提交说明后提交并推送。仅提交精简包，不要同时把外层全部原始实验和大压缩包拖进去。

本次已在本地整理文件，尚未向任何 GitHub 仓库推送。
