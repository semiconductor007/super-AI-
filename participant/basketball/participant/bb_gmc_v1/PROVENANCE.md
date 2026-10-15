# 来源与单项范围

ByteTrack/A跟踪文件复制自本仓库66c2371的bb_low_recovery_v1，只在卡尔曼预测之后、高分关联之前对候选及未确认轨迹施加相机相似变换；保留XYAH、阈值、低分续接、确认/出生和输出规则。ByteTrack上游d1bf0191adff59bc8fcfeaa0b33d3d1642552a99（MIT）及许可见../bb_bytetrack_v1/LICENSE。

GMC方法依据BoT-SORT论文https://arxiv.org/abs/2206.14651 与作者仓库NirAharon/BoT-SORT commit251985436d6712aaf682aaaf5f71edb4987224bd/tracker/gmc.py（MIT，LICENSE_BOT_SORT）。本地保存源文件/哈希，未执行上游安装脚本。此处为重写适配：RGB转灰度、4倍缩小、mask排除球员框、LK稀疏光流、RANSAC相似变换，质量/尺度/旋转/位移不合格时恒等变换。XYAH状态的aspect不缩放，高度与速度/协方差按相似变换更新。

该候选不是完整BoT-SORT：无XYWH滤波、无外观ReID、无门控；不使用GT或比赛名/帧号分支，不保证切镜/回放下可匹配身份。只验证镜头补偿对A的单项效果，旧A/官方文件保持。
