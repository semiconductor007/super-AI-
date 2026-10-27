# G1完整候选

显式入口：`participant.generalization_geometry_v001.solution:Solution`。当前为待真实验证的实验候选，未替换默认或提交版。

`participant/`包含162项完整运行资产，身份见实验根目录`runtime_manifest_g1.json`。Git仅保存可共享源码/小配置；克隆后需按该清单从原static完整交付恢复8项未变权重，不能仅凭Git源码直接推理。父版来源与SHA见`parent_manifest.json`，改动的三个父文件原件位于`parent_sources/`。

运行依赖全部位于各任务内层participant，实验code/只作准备、测试、部署和评价。篮球同名入口转接官方原实现。运行方式、数据边界、验证及部署包参阅上两级`实验记录.md`。
